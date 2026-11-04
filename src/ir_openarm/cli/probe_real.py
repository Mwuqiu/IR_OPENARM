#!/usr/bin/env python3
"""Local, one-case tracking probe. No VR required. Never escalates automatically."""
import argparse
from contextlib import ExitStack
from datetime import datetime
import json
import math
from pathlib import Path
import sys
import threading
import time
import mujoco
import numpy as np

from ..paths import config_dir, logs_dir, repo_root as _repo_root, sim_dir as _sim_dir
from ir_openarm.tracking_probe import SIDES, Clearance, measurements, packet, sample, set_q, stop_reason
from ir_openarm.probe_validation import load_case, check_evidence, check_start
from ir_openarm.probe_approach import plan_approach, plan_recovery, run_approach, run_recovery


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--case',required=True)
    parser.add_argument('--layer',choices=('joint','cartesian'),default='joint')
    parser.add_argument('--evidence',type=Path,action='append',default=[])
    parser.add_argument('--validate-only',action='store_true',help='纯离线验证，不导入串口或连接硬件')
    parser.add_argument('--no-mirror',action='store_true',help='关闭只读目标/反馈同步窗口')
    parser.add_argument('--approach-start',action='store_true',help='本地确认后，先平滑靠近计划起点并停稳，再执行测试')
    args=parser.parse_args()
    sim,case,plan_hash=load_case(args.plan,args.case,args.layer)
    check_evidence(case,args.layer,args.evidence,plan_hash)
    if args.validate_only:
        print(json.dumps({'validated':True,'case':case['id'],'layer':args.layer,'initial_q_rad':case['nodes_rad'][0],
                          'approach_requested':args.approach_start,'approach_path_validated':False},ensure_ascii=False))
        return 0
    # Hardware imports and bus discovery happen only after offline artifact gates.
    from serial.tools import list_ports
    from ..ports import resolve_dual_ports
    from ..drag_session import GravityDragSession
    from ir_openarm.bus import OpenArmBus
    from ir_openarm.identification import settings
    from ir_openarm.vr_hardware import DualHardwareVR
    from ir_openarm.tracking_probe import probe_baseline
    ports=resolve_dual_ports(json.loads((config_dir()/'dual_arm_ports.json').read_text()),list(list_ports.comports()))
    out=logs_dir()/'tracking_probe_real'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True,exist_ok=False)
    shutdown=threading.Event()
    rows=[]
    attempted=False
    result=dict(backend='hardware',case_id=case['id'],side=case['side'],layer=args.layer,plan_sha256=plan_hash,passed=False)
    from ir_openarm.commissioning.evidence import context
    result.update(acceptance_step='joint_trajectory' if args.layer=='joint' else 'cartesian_trajectory',context=context())
    with ExitStack() as stack, (out/'events.jsonl').open('x') as log, (out/'tracking.jsonl').open('x') as trace:
        def event(row):
            log.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n');log.flush()
        sessions={s:GravityDragSession(stack.enter_context(OpenArmBus(ports[s]['device'],timeout=.08,retries=2)),
                    settings(config_dir()/f'gravity_drag_{s}.json')) for s in SIDES}
        backend=DualHardwareVR(sessions,sim,probe_baseline(),event)
        backend.preflight()
        from ir_openarm.mirror_process import start_mirror
        clear=Clearance(sim)
        try:
            recovery=plan_recovery(sim,clear) if args.approach_start else None
            if recovery:
                # Pre-validate the approach from the predicted recovery
                # target: an infeasible path still aborts before enable.
                saved=sim.data.qpos.copy()
                set_q(sim,np.asarray(recovery['nodes_rad'][1]))
                try:plan_approach(sim,case,clear)
                finally:
                    sim.data.qpos[:]=saved;mujoco.mj_forward(sim.model,sim.data)
            approach=plan_approach(sim,case,clear) if args.approach_start and recovery is None else None
            if not args.approach_start:check_start(sim,case)
        except ValueError as exc:
            result.update(error=str(exc),enable_attempted=False,disabled_confirmed=backend.disable_confirmed)
            (out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
            event(dict(kind='end',**result))
            print(f'准备检查未通过，尚未使能：{exc}。日志：{out}',flush=True)
            return 2
        mirror=start_mirror(backend,None,out/'events.jsonl',stack,args.no_mirror)
        approach_trace=stack.enter_context((out/'approach.jsonl').open('x'))
        def record_approach(row):
            approach_trace.write(json.dumps(row,allow_nan=False)+'\n');approach_trace.flush()
        if recovery:
            moves='；'.join(f"{m['side']} J{m['joint']} {math.degrees(m['from_rad']):+.1f}°→{math.degrees(m['to_rad']):+.1f}°"
                            for m in recovery['moves'])
            event(dict(kind='recovery_preflight',plan=recovery))
            print(f'关节在软限位外：先用约{recovery["times_s"][-1]:.1f}秒慢速回到工作区间（{moves}），再规划靠近路径。',flush=True)
        if approach:
            event(dict(kind='approach_preflight',plan=approach))
            print(f'先用约{approach["times_s"][-1]:.1f}秒靠近计划起点（双臂），到位停稳后再开始测试。',flush=True)
        print(f'测试 {case["id"]} / {args.layer}，时长约{case["times_s"][-1]+case["settle_s"]:.1f}秒；日志 {out}',flush=True)
        print('已完成只读预检。确保双臂可承托、无负载、轨迹周围无人和障碍，急停可达。',flush=True)
        print('一次回车授权：3秒未使能倒计时，随后保持渐入，再自动执行这一条轨迹。其他文字取消。',flush=True)
        if input().strip():return 1
        def stop_input():
            try:input()
            except EOFError:pass
            finally:shutdown.set()
        threading.Thread(target=stop_input,daemon=True).start()
        print('运行中回车/Ctrl+C停止并失能。完成后保持在终点，承托后回车退出。',flush=True)
        try:
            for n in (3,2,1):
                print(f'{n}…仍未使能',flush=True)
                if shutdown.wait(1):return 1
            backend.read(0)
            if args.approach_start and recovery is None:
                approach=plan_approach(sim,case,clear)
                event(dict(kind='approach_pre_enable',plan=approach))
            elif args.approach_start:
                event(dict(kind='approach_deferred',reason='recovery pending'))
            else:check_start(sim,case)
            backend.authorize();attempted=True
            if not backend.enable(time.monotonic(),interrupt=shutdown.is_set):return 1
            period=1/backend.config['requested_hz']
            while time.monotonic()-backend.enable_time < backend.config['ramp_s']+1:
                now=time.monotonic();backend.cycle([],now,shutdown.is_set)
                if shutdown.is_set() or backend.fault:raise RuntimeError(backend.fault or 'local stop')
                shutdown.wait(max(0,period-(time.monotonic()-now)))
            if recovery is not None:
                run_recovery(backend,recovery,shutdown,mirror)
            if args.approach_start:
                # Re-plan from the actual enabled pose: a limp joint (J4 is
                # the usual case) can sag past the 1 mrad handoff tolerance
                # between the pre-enable plan and enable's capture.
                approach=plan_approach(sim,case,clear)
                event(dict(kind='approach_final',plan=approach))
                # Recapture: position hold has steady-state droop (~4 mrad on
                # right J4) versus the command captured at enable, which the
                # 1 mrad handoff check rejects. The approach must start from
                # where the arm actually is now.
                backend.reset_targets()
                # Planning above ran with the arm holding; like enable()'s own
                # serial transactions, restart the cycle-deadline clock before
                # streaming resumes instead of tripping on the planned pause.
                backend.last_tick=None
                reached=run_approach(backend,case,approach,clear,shutdown,record_approach,mirror)
                result['approach_reached']=reached
                if not reached:
                    result['error']='approach did not reach planned start; trajectory not executed'
                    while not shutdown.is_set():
                        now=time.monotonic();backend.cycle([],now,shutdown.is_set)
                        if backend.fault or not backend.enabled:raise RuntimeError(backend.fault or 'disabled')
                        shutdown.wait(max(0,period-(time.monotonic()-now)))
                    return 2
            check_start(sim,case)
            # Keep the planned start as the target across the handoff, rather
            # than recapturing a measured residual and creating a command step.
            if not args.approach_start:backend.reset_targets()
            event(dict(kind='trajectory_start',case_id=case['id'],layer=args.layer))
            sim.mode='probe' if args.layer=='joint' else 'vr'
            start=time.monotonic()
            sequence=0
            duration=case['times_s'][-1]+case['settle_s']+2*period
            def provide(b,now,dt):
                nonlocal sequence
                elapsed=now-start
                q,v=sample(case,max(0,elapsed-2*period))
                row=dict(time_s=elapsed,**measurements(sim,q,clear))
                reason=stop_reason(row)
                row['stop_reason']=reason
                rows.append(row)
                trace.write(json.dumps(row,allow_nan=False)+'\n');trace.flush()
                if reason:raise RuntimeError(reason)
                # Send only through backend's BOTH-arm validation/CAN path.
                if args.layer=='joint':
                    for i,s in enumerate(SIDES):
                        sim.arms[s]['command']=q[i].copy();sim.arms[s]['velocity']=v[i].copy()
                else:
                    sim.accept(packet(sim,q,np.array(case['nodes_rad'][0]),sequence,elapsed),now)
                sequence+=1
            while time.monotonic()-start <= duration:
                now=time.monotonic()
                backend.cycle([({'session':'probe-heartbeat','action':'status'},now)],now,shutdown.is_set,target_provider=provide)
                if mirror:mirror.check()
                if shutdown.is_set() or backend.fault or not backend.enabled:
                    raise RuntimeError(backend.fault or 'local stop')
                shutdown.wait(max(0,period-(time.monotonic()-now)))
            active=SIDES if case['side']=='both' else (case['side'],)
            errors=[r['arms'][s]['intent_error_mm'] for r in rows for s in active]
            per_arm_p95={s:float(np.percentile([r['arms'][s]['intent_error_mm'] for r in rows],95)) for s in active}
            steady=[r['arms'][s]['intent_error_mm'] for r in rows if r['time_s']>case['times_s'][-1]+1 for s in active]
            result.update(error_p95_mm=max(per_arm_p95.values()),per_arm_p95_mm=per_arm_p95,
                          steady_max_mm=max(steady) if steady else None,
                          passed=bool(max(per_arm_p95.values())<=20 and steady and max(steady)<=10))
            # A commanded trajectory is not proof of achieved amplitude.
            for s in active:
                actual=np.ptp([r['arms'][s]['actual_tcp_m'] for r in rows],axis=0)
                target=np.ptp([r['arms'][s]['reference_tcp_m'] for r in rows],axis=0)
                if np.any(actual[target>.02] < .8*target[target>.02]):result['passed']=False
            backend.action('hold',now=time.monotonic())
            print('轨迹结束，保持中；精度门槛通过='+str(result['passed'])+'。承托后回车退出。',flush=True)
            while not shutdown.is_set():
                now=time.monotonic();backend.cycle([],now,shutdown.is_set)
                if backend.fault:raise RuntimeError(backend.fault)
                shutdown.wait(max(0,period-(time.monotonic()-now)))
        except (Exception,KeyboardInterrupt) as exc:
            result.update(passed=False,error=f'{type(exc).__name__}: {exc}')
            print(result['error'],flush=True)
        finally:
            if attempted:backend.disable('local probe exit')
            result['disabled_confirmed']=backend.disable_confirmed
            result['fault']=backend.fault
            if not backend.disable_confirmed or backend.fault:result['passed']=False
            (out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
            event(dict(kind='end',**result))
    return 0 if result['passed'] else 2


def cli_main():
    from ..terminal_log import run_logged
    raise SystemExit(run_logged(main))


if __name__ == '__main__':
    cli_main()
