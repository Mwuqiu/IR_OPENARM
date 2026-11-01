#!/usr/bin/env python3
"""One locally authorized session measuring low-speed response of all 14 axes."""
import argparse
from contextlib import ExitStack
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
import numpy as np
from ..paths import config_dir, logs_dir, repo_root as _repo_root, sim_dir as _sim_dir
from ir_openarm.tracking_probe import SIDES,Clearance,measurements,sample,stop_reason,make_sim,profile
from ir_openarm.probe_approach import command_matches_approach
from ir_openarm.friction_probe import DEFAULT_VALIDATION,validate_artifact,build_plan,phase_at,baseline_ready


def hold_target(backend):
    backend.sim.mode='hold'
    for a in backend.sim.arms.values():a['velocity'][:]=0.


def run_diagnostic(backend,plan,clear,shutdown,record,mirror=None):
    """No gain/FF changes; keep the planned reference even after soft rejection."""
    if not command_matches_approach(backend,plan):
        hold_target(backend)
        backend.motion_inhibit=dict(reason='diagnostic_start_moved',message='使能期间姿态变化，需要退出重新规划。')
        backend.event('diagnostic_blocked',**backend.motion_inhibit);return False
    start=time.monotonic();stable_since=None;baseline_checked=False;blocked=False;last_phase=None
    baseline_end=next(p['end_s'] for p in plan['phases'] if p['name']=='baseline')
    prepare_end=plan['phases'][0]['end_s'];period=1/backend.config['requested_hz']
    backend.sim.mode='probe';backend.event('diagnostic_start',plan=plan)
    def provide(b,now,dt):
        nonlocal stable_since,baseline_checked,blocked,last_phase
        elapsed=now-start;phase=phase_at(plan,elapsed)
        key=(phase['name'],phase['joint'],phase['start_s'])
        if key!=last_phase:
            last_phase=key;b.event('diagnostic_phase',**phase)
            if phase['name']=='positive':print(f'测量 J{phase["joint"]}/7：左右一起正向、反向、返回。',flush=True)
        if prepare_end<=elapsed<baseline_end:
            if baseline_ready(b.sim,plan):
                if stable_since is None:stable_since=now
            else:stable_since=None
        if elapsed>=baseline_end and not baseline_checked:
            baseline_checked=True
            if stable_since is None or now-stable_since<.5 or not baseline_ready(b.sim,plan):
                blocked=True;hold_target(b)
                b.motion_inhibit=dict(reason='diagnostic_baseline_unstable',message='诊断基线偏差超过0.08rad或尚未停稳；不执行小幅往返。')
                b.event('diagnostic_blocked',**b.motion_inhibit)
                print(b.motion_inhibit['message']+' 继续保持，承托后回车退出。',flush=True)
        q,v=sample(plan,elapsed)
        if blocked:q=np.asarray(plan['center_rad']);v=np.zeros((2,7))
        row=dict(time_s=elapsed,phase=phase['name'],joint=phase['joint'],**measurements(b.sim,q,clear))
        reason=stop_reason(row);row['stop_reason']=reason;record(row)
        if reason:raise RuntimeError('diagnostic: '+reason)
        for n,s in enumerate(SIDES):b.sim.arms[s]['command']=q[n].copy();b.sim.arms[s]['velocity']=v[n].copy()
    while not shutdown.is_set():
        now=time.monotonic();backend.cycle([],now,shutdown.is_set,target_provider=provide)
        if mirror:mirror.check()
        if shutdown.is_set():break
        if backend.fault or not backend.enabled:raise RuntimeError(backend.fault or 'diagnostic disabled')
        if blocked:return False
        if now-start>=plan['times_s'][-1]+plan['settle_s']:
            hold_target(backend);backend.event('diagnostic_complete',duration_s=now-start);return True
        shutdown.wait(max(0,period-(time.monotonic()-now)))
    return False


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--validation',type=Path,default=DEFAULT_VALIDATION)
    p.add_argument('--validate-only',action='store_true',help='离线检查，不连接硬件')
    p.add_argument('--no-mirror',action='store_true')
    args=p.parse_args();validate_artifact(args.validation)
    if args.validate_only:
        print(json.dumps(dict(validated=True,diagnostic_only=True,hardware_connected=False,current_start_screened=False),ensure_ascii=False));return 0
    from serial.tools import list_ports
    from ..ports import resolve_dual_ports
    from ..drag_session import GravityDragSession
    from ir_openarm.bus import OpenArmBus
    from ir_openarm.identification import settings
    from ir_openarm.vr_hardware import DualHardwareVR
    from ir_openarm.commissioning.evidence import context
    from ir_openarm.mirror_process import start_mirror
    ports=resolve_dual_ports(json.loads((config_dir()/'dual_arm_ports.json').read_text()),list(list_ports.comports()))
    out=logs_dir()/'friction_probe_real'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True)
    print(f'诊断日志：{out}',flush=True)
    shutdown=threading.Event();sim=make_sim();attempted=False;backend=None
    result=dict(backend='hardware',diagnostic_only=True,passed=False,completed=False,context=context(),
                validation=str(args.validation),disabled_confirmed=False)
    try:
        with ExitStack() as stack,(out/'events.jsonl').open('x') as log,(out/'diagnostic.jsonl').open('x') as trace:
            def event(row):log.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n');log.flush()
            def record(row):trace.write(json.dumps(row,allow_nan=False)+'\n');trace.flush()
            sessions={s:GravityDragSession(stack.enter_context(OpenArmBus(ports[s]['device'],timeout=.08,retries=2)),settings(config_dir()/f'gravity_drag_{s}.json')) for s in SIDES}
            backend=DualHardwareVR(sessions,sim,profile(),event)
            try:
                backend.preflight();clear=Clearance(sim);plan=build_plan(sim,clear)
                (out/'planned_path.json').write_text(json.dumps(plan,indent=2)+'\n')
                mirror=start_mirror(backend,None,out/'events.jsonl',stack,args.no_mirror)
                print(f'整组诊断约{plan["times_s"][-1]+plan["settle_s"]:.0f}秒：双臂先平滑到准备目标，再自动测J1到J7；每组其余关节保持。',flush=True)
                print('J1–J6目标各±3°，J7各±1.5°；不改变PD/重力参数、不使能夹爪，不计为正式跟踪通过。',flush=True)
                print('双臂可承托、无负载，周围无人与障碍、急停可达。起始双肘需略弯且在工作区。',flush=True)
                print('一次回车授权；3秒未使能倒计时后渐入保持并执行整组诊断。其他文字取消。',flush=True)
                if input().strip():result['cancelled']=True;return 1
                def stop_input():
                    try:input()
                    except EOFError:pass
                    finally:shutdown.set()
                threading.Thread(target=stop_input,daemon=True).start()
                print('运行中回车/Ctrl+C停止并失能。完成后继续保持；承托后回车退出并自动生成14轴图。',flush=True)
                for n in (3,2,1):
                    print(f'{n}…仍未使能',flush=True)
                    if shutdown.wait(1):result['cancelled']=True;return 1
                # Re-screen after authorization while still disabled. Enable then
                # verifies its captured pose against this exact screened start.
                backend.read(0);plan=build_plan(sim,clear)
                (out/'planned_path.json').write_text(json.dumps(plan,indent=2)+'\n');event(dict(kind='diagnostic_preflight',plan=plan))
                backend.authorize();attempted=True
                if not backend.enable(time.monotonic(),interrupt=shutdown.is_set):return 1
                period=1/backend.config['requested_hz']
                while not shutdown.is_set() and time.monotonic()-backend.enable_time<backend.config['ramp_s']+1:
                    now=time.monotonic();backend.cycle([],now,shutdown.is_set)
                    if backend.fault:raise RuntimeError(backend.fault)
                    shutdown.wait(max(0,period-(time.monotonic()-now)))
                result['completed']=run_diagnostic(backend,plan,clear,shutdown,record,mirror)
                if result['completed']:print('整组采集完成，保持中。承托后回车退出；随后自动画图。',flush=True)
                elif backend.motion_inhibit:result['blocked']=backend.motion_inhibit
                while not shutdown.is_set() and backend.enabled:
                    now=time.monotonic();backend.cycle([],now,shutdown.is_set)
                    if backend.fault:raise RuntimeError(backend.fault)
                    if mirror:mirror.check()
                    shutdown.wait(max(0,period-(time.monotonic()-now)))
            except (Exception,KeyboardInterrupt) as exc:
                result['error']=f'{type(exc).__name__}: {exc}';print(result['error'],flush=True)
            finally:
                if attempted:backend.disable('local friction diagnostic exit')
                result['disabled_confirmed']=backend.disable_confirmed;result['fault']=backend.fault
                (out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');event(dict(kind='end',**result))
    finally:
        # Plotting runs only after control loop, confirmed cleanup and serial close.
        # Missing optional plotting dependencies never affect the hardware stop.
        if (out/'diagnostic.jsonl').exists() and (out/'diagnostic.jsonl').stat().st_size:
            print('控制会话已退出，正在离线生成14轴图……',flush=True)
            try:
                with (out/'plot.log').open('w') as plot_log:
                    r=subprocess.run(['uv','run','--offline','--with','matplotlib','--with','numpy','python',str(_sim_dir()/'analyze_friction_probe.py'),'--run',str(out)],cwd=_repo_root(),stdout=plot_log,stderr=subprocess.STDOUT,timeout=120)
                print(f'图表：{out/"plots"}' if r.returncode==0 else f'画图失败，原始日志已保留：{out/"plot.log"}',flush=True)
            except (OSError,subprocess.TimeoutExpired) as exc:print(f'画图未完成：{exc}；原始日志已保留。',flush=True)
        print(f'退出；双臂失能确认={result["disabled_confirmed"]}；日志：{out}',flush=True)
    return 0 if result['completed'] and result['disabled_confirmed'] and not result.get('fault') else 2

def cli_main():
    from ..terminal_log import run_logged
    raise SystemExit(run_logged(main))


if __name__ == '__main__':
    cli_main()
