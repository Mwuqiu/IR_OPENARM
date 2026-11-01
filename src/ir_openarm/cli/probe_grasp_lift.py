#!/usr/bin/env python3
"""Empty-arm, locally launched grasp-point lift. Ctrl+C/SIGTERM disable both arms.

Never enables ID8. SIGKILL cannot run cleanup and is not a motor stop.
"""
import argparse
from contextlib import ExitStack, contextmanager
from datetime import datetime
import json
import math
import os
from pathlib import Path
import signal
import sys
import threading
import time
from zoneinfo import ZoneInfo

import mujoco
import numpy as np

from ..paths import config_dir, logs_dir, repo_root as _repo_root, sim_dir as _sim_dir
from ir_openarm.payload_grasp_path import build
from ir_openarm.tracking_probe import make_sim, set_q, Clearance, SIDES


@contextmanager
def stop_signals(stop):
    previous = {}
    def handler(signum, frame):
        stop.set()
    for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
        previous[sig] = signal.signal(sig,handler)
    try:
        yield
    finally:
        for sig,old in previous.items():
            signal.signal(sig,old)


def prepare_plan(snapshot):
    rows = [json.loads(x) for x in Path(snapshot).read_text().splitlines()]
    frames = next(r['frames'] for r in rows if r['kind']=='preflight')
    q0 = np.array([[frames[a][str(i)]['q_rad'] for i in range(1,8)] for a in SIDES])
    sim = make_sim()
    before = q0.copy()
    # Only a small, explicitly screened inward recovery from a resting stop.
    # Do not send the measured out-of-margin angle as a probe trajectory node.
    for n,a in enumerate(SIDES):
        lo,hi = sim.arms[a]['limits'].T
        q0[n] = np.clip(q0[n],lo+.005,hi-.005)
    if np.max(np.abs(q0-before))>.06:
        raise ValueError('Current pose needs more than a small limit recovery; no enable')
    clearance = Clearance(sim)
    for u in np.linspace(0,1,121):
        set_q(sim,before+(q0-before)*u)
        if clearance.minimum()<.02:
            raise ValueError('Initial recovery clearance below 20 mm; no enable')
    result = build(snapshot,start_q_override=q0)
    s = result['summary']
    if not s['geometric_screen_passed'] or not s['speed_acceleration_screen_passed']:
        raise ValueError('Current-pose trajectory failed geometry or speed screen; no enable')
    commands = np.asarray(result['command_q_rad'])
    for n,a in enumerate(SIDES):
        lo,hi = sim.arms[a]['limits'].T
        if np.any(commands[:,n]<lo-1e-9) or np.any(commands[:,n]>hi+1e-9):
            raise ValueError('Trajectory outside working interval; no enable')
    result['initial_recovery'] = dict(before=before.tolist(),after=q0.tolist(),duration_s=8.)
    result['summary']['empty_arm_runner_ready'] = True
    return result


def sample_plan(plan,elapsed):
    ts = np.asarray(plan['times_s'])
    q = np.asarray(plan['command_q_rad'])
    i = min(len(ts)-2,max(0,int(np.searchsorted(ts,elapsed,side='right')-1)))
    if elapsed<=0:return q[0].copy(),np.zeros((2,7))
    if elapsed>=ts[-1]:return q[-1].copy(),np.zeros((2,7))
    dt = ts[i+1]-ts[i]
    return q[i]+(q[i+1]-q[i])*(elapsed-ts[i])/dt,(q[i+1]-q[i])/dt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--empty',action='store_true',help='确认双臂与夹爪均无负载；运行本命令授权本次空载轨迹')
    parser.add_argument('--validate-only',type=Path,metavar='SNAPSHOT',help='离线规划并验证，不打开硬件')
    args = parser.parse_args()
    out = logs_dir()/'grasp_lift_empty'/datetime.now(ZoneInfo('Asia/Taipei')).strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    if args.validate_only:
        plan = prepare_plan(args.validate_only)
        (out/'plan.json').write_text(json.dumps(plan,indent=2))
        print(json.dumps(plan['summary'],ensure_ascii=False,indent=2))
        print(f'仅离线验证，未连接硬件：{out}',flush=True)
        return 0
    if not args.empty:
        parser.error('真实运行必须明确传入 --empty；本入口只支持空载')
    from serial.tools import list_ports
    from ..ports import resolve_dual_ports
    from ..drag_session import GravityDragSession
    from ir_openarm.bus import OpenArmBus
    from ir_openarm.identification import settings
    from ir_openarm.vr_tracking_profile import load_tracking_profile,tracking_backend
    from ir_openarm.mirror_process import start_mirror
    base = json.loads((config_dir()/'vr_hardware.json').read_text())
    config,tuning = load_tracking_profile(base,config_dir()/'vr_tracking_tuned.json')
    config.update(target_speed_rad_s=.16,target_accel_rad_s2=.3)
    configs = {a:settings(config_dir()/f'gravity_drag_{a}.json') for a in SIDES}
    ports = resolve_dual_ports(json.loads((config_dir()/'dual_arm_ports.json').read_text()),list(list_ports.comports()))
    stop = threading.Event()
    attempted = False
    result = dict(completed=False,enable_attempted=False,disabled_confirmed=None)
    print(f'空载轨迹 PID={os.getpid()}；Ctrl+C、回车或 kill -TERM {os.getpid()} 停止并请求双臂失能。',flush=True)
    print(f'记录目录：{out}',flush=True)
    with stop_signals(stop),ExitStack() as stack:
        events = stack.enter_context((out/'events.jsonl').open('x'))
        trace = stack.enter_context((out/'tracking.jsonl').open('x'))
        def event(row):
            events.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n');events.flush()
        sessions = {a:GravityDragSession(stack.enter_context(OpenArmBus(ports[a]['device'],timeout=.08,retries=2,
                         status_poll_interval_s=tuning['status_poll_interval_s'])),configs[a]) for a in SIDES}
        sim = make_sim()
        for a in SIDES:
            sim.arms[a]['tcp_offset']=sim.model.site(f'task_{a}_grasp').pos.copy()
        backend = tracking_backend(sessions,sim,config,event,tuning)
        backend.preflight()
        for a in SIDES:
            r = sessions[a].bus.inspect(8)
            if not r.get('connected') or r.get('state_code')!=0:
                raise RuntimeError(f'{a}: ID8 must respond and be disabled; no enable')
        snapshot = out/'snapshot.jsonl'
        snapshot.write_text(json.dumps(dict(kind='meta',inspect_only=True,arm_config=configs))+'\n'+
                            json.dumps(dict(kind='preflight',frames=backend.frames))+'\n')
        print('已读取当前姿态，离线规划中；仍未使能。',flush=True)
        plan = prepare_plan(snapshot)
        (out/'plan.json').write_text(json.dumps(plan,indent=2))
        recovery = plan['initial_recovery']
        before = np.asarray(recovery['before']);after = np.asarray(recovery['after'])
        clear = Clearance(sim)
        mirror = start_mirror(backend,None,out/'events.jsonl',stack)
        def stop_input():
            try:input()
            except EOFError:return
            stop.set()
        if sys.stdin.isatty():threading.Thread(target=stop_input,daemon=True).start()
        period = 1/config['requested_hz']
        def cycle(provider=None):
            now = time.monotonic()
            backend.cycle([({'session':'empty-lift','action':'status'},now)],now,stop.is_set,target_provider=provider)
            if mirror:mirror.check()
            if stop.is_set() or backend.fault or not backend.enabled:
                raise RuntimeError(backend.fault or 'operator stop')
            if clear.minimum()<.02:
                raise RuntimeError('Actual model clearance below20mm')
            stop.wait(max(0.,period-(time.monotonic()-now)))
        try:
            print(f'规划通过：抬升30cm，前移20cm，约{plan["summary"]["duration_s"]:.0f}秒；完成后保持终点。',flush=True)
            for n in (3,2,1):
                print(f'{n}…尚未使能',flush=True)
                if stop.wait(1):return 1
            backend.read(0)
            current = np.array([[backend.frames[a][i]['q_rad'] for i in range(1,8)] for a in SIDES])
            if np.max(np.abs(current-before))>.01 or any(abs(r['dq_rad_s'])>.05 for f in backend.frames.values() for r in f.values()):
                raise RuntimeError('Pose moved during planning; no enable. Restart from current pose.')
            backend.authorize();attempted=True;result['enable_attempted']=True
            backend.enable(time.monotonic(),interrupt=stop.is_set)
            while time.monotonic()-backend.enable_time<config['ramp_s']+1:cycle()
            backend.transition = dict(before={a:sim.arms[a]['command'].copy() for a in SIDES},
                                      after={a:after[n].copy() for n,a in enumerate(SIDES)},
                                      start=time.monotonic(),duration=8.,name='empty_lift_start')
            sim.mode='moving_ready'
            while backend.transition is not None:cycle()
            if backend.motion_inhibit:raise RuntimeError('Initial recovery did not settle')
            actual = np.array([sim.data.qpos[sim.arms[a]['q']] for a in SIDES])
            if np.max(np.abs(actual-after))>.04:raise RuntimeError('Start tracking error too large')
            sim.mode='probe';start=time.monotonic();last_report=-1
            start_grasp=np.array([sim.tcp(a)[0] for a in SIDES])
            qcommands=np.asarray(plan['command_q_rad']);times=np.asarray(plan['times_s'])
            scratch=mujoco.MjData(sim.model);scratch.qpos[:]=sim.data.qpos
            def provide(b,now,dt):
                nonlocal last_report
                elapsed=now-start
                q,v=sample_plan({'command_q_rad':qcommands,'times_s':times},elapsed)
                if clear.minimum()<.02:raise RuntimeError('Actual model clearance below20mm')
                p=np.array([sim.tcp(a)[0] for a in SIDES])
                set_q(sim,q,scratch);target=np.array([sim.tcp(a,scratch)[0] for a in SIDES])
                distance_error=abs(float(np.linalg.norm(p[1]-p[0])-np.linalg.norm(target[1]-target[0])))
                trace.write(json.dumps(dict(time_s=elapsed,target_q_rad=q.tolist(),actual_q_rad=[sim.data.qpos[sim.arms[a]['q']].tolist() for a in SIDES],
                    actual_grasp_m=p.tolist(),target_grasp_m=target.tolist(),separation_tracking_error_m=distance_error,frames=b.frames))+'\n');trace.flush()
                if distance_error>.04:raise RuntimeError('Actual grasp spacing tracking error exceeded40mm')
                for n,a in enumerate(SIDES):sim.arms[a]['command']=q[n].copy();sim.arms[a]['velocity']=v[n].copy()
                if int(elapsed)//10!=last_report:
                    last_report=int(elapsed)//10;print(f'轨迹 {elapsed:.0f}/{times[-1]:.0f}s；间距跟踪偏差 {distance_error*1000:.1f}mm',flush=True)
            while time.monotonic()-start<times[-1]+3:cycle(provide)
            # Preserve final targets and compensation while the operator supports
            # the arms and requests disable. No automatic elevated-pose release.
            sim.mode='hold'
            for a in SIDES:sim.arms[a]['velocity'][:]=0.
            result['completed']=True
            final_grasp=np.array([sim.tcp(a)[0] for a in SIDES])
            result['measured_rise_m']=(final_grasp-start_grasp)[:,2].tolist()
            result['final_spacing_change_m']=float(np.linalg.norm(final_grasp[1]-final_grasp[0])-np.linalg.norm(start_grasp[1]-start_grasp[0]))
            result['tracking_passed']=bool(np.max(np.abs(np.array(result['measured_rise_m'])-.3))<=.025 and abs(result['final_spacing_change_m'])<=.02)
            event(dict(kind='trajectory_result',**result))
            print(f'空载轨迹走完，精度检查通过={result["tracking_passed"]}，实测抬升={result["measured_rise_m"]}米，终点保持中。承托双臂后按回车或Ctrl+C失能。',flush=True)
            while not stop.is_set():cycle()
        except (Exception,KeyboardInterrupt) as exc:
            result['stop_reason']=f'{type(exc).__name__}: {exc}'
            print(result['stop_reason'],flush=True)
        finally:
            if attempted:result['disabled_confirmed']=backend.disable('empty lift local exit')
            result['fault']=backend.fault
            (out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
            event(dict(kind='end',**result))
            print(f'退出：双臂失能确认={result["disabled_confirmed"]}；日志 {out}',flush=True)
    return 0 if result.get('tracking_passed') and result['disabled_confirmed'] and not result.get('fault') else 2


def cli_main():
    from ..terminal_log import run_logged
    raise SystemExit(run_logged(main))


if __name__ == '__main__':
    cli_main()
