"""Plan in a separate device-free process while the enabled parent keeps holding."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from ir_openarm.tracking_probe import ROOT,SIDES,make_sim,set_q,Clearance
from ir_openarm.probe_approach import plan_approach,run_approach,command_matches_approach

START_TOLERANCE_RAD=np.deg2rad(2.)


def build_enabled_approach(request):
    """Worker-only geometry checks; never imports or opens a hardware bus."""
    sim=make_sim();actual=np.asarray(request['actual_rad'],dtype=float)
    command=np.asarray(request['command_rad'],dtype=float);target=np.asarray(request['target_rad'],dtype=float)
    if any(q.shape!=(2,7) or not np.isfinite(q).all() for q in (actual,command,target)):
        raise ValueError('invalid enabled-start joint arrays')
    if np.max(abs(actual-command))>.08:raise ValueError('holding error exceeds 0.08rad; do not approach')
    for n,s in enumerate(SIDES):
        lo,hi=sim.arms[s]['limits'].T
        if np.any(actual[n]<lo) or np.any(actual[n]>hi):raise ValueError(f'{s}: measured start outside working interval')
    set_q(sim,actual);clear=Clearance(sim)
    if clear.minimum()<.02:raise ValueError('measured start clearance below 20mm')
    # Start at the currently SENT hold target, not measured residual: the first
    # outgoing target is exactly continuous even when holding is imperfect.
    set_q(sim,command);sim.release()
    plan=plan_approach(sim,dict(nodes_rad=[target.tolist()]),clear)
    plan['settle_s']=10.
    return plan


def approach_from_enabled_hold(backend,case,clear,shutdown,record,directory,mirror=None):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
    period=1/backend.config['requested_hz']
    def blocked(message):
        backend.sim.mode='hold'
        for a in backend.sim.arms.values():a['velocity'][:]=0.
        backend.motion_inhibit=dict(reason='enabled_start_not_ready',message=message)
        backend.event('approach_blocked',**backend.motion_inhibit)
        print(message+' 保持当前目标，不开始测试。',flush=True)
        return False
    def holding_cycle():
        now=time.monotonic();backend.cycle([],now,shutdown.is_set)
        if backend.fault or not backend.enabled:raise RuntimeError(backend.fault or 'disabled during start planning')
        if mirror:mirror.check()
        shutdown.wait(max(0,period-(time.monotonic()-now)))
    if backend.fault or not backend.enabled:raise RuntimeError(backend.fault or 'start planning requires enabled hold')
    if backend.motion_inhibit:return blocked('已有运动禁止状态，需要检查后重启')
    backend.sim.mode='hold'
    for a in backend.sim.arms.values():a['velocity'][:]=0.
    began=time.monotonic();stable=None
    while not shutdown.is_set():
        holding_cycle();now=time.monotonic()
        speed=max(float(np.max(abs(backend.sim.data.qvel[backend.sim.arms[s]['dof']]))) for s in SIDES)
        if speed<.03:
            if stable is None:stable=now
            if now-stable>=.5:break
        else:stable=None
        if now-began>10:return blocked('使能后10秒仍未停稳')
    if shutdown.is_set():return False
    request=dict(actual_rad=[backend.sim.data.qpos[backend.sim.arms[s]['q']].tolist() for s in SIDES],
                 command_rad=[backend.sim.arms[s]['command'].tolist() for s in SIDES],target_rad=case['nodes_rad'][0])
    source=directory/'request.json';output=directory/'plan.json'
    source.write_text(json.dumps(request,allow_nan=False)+'\n')
    backend.event('enabled_approach_planning',request=request,start_tolerance_rad=float(START_TOLERANCE_RAD))
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    began=time.monotonic()
    with (directory/'worker.log').open('w') as log:
        process=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),str(source),str(output)],
                                 cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env=env)
        try:
            while process.poll() is None:
                if shutdown.is_set():return False
                if time.monotonic()-began>60:return blocked('靠近路径规划超时')
                holding_cycle()
            if shutdown.is_set():return False
            if process.returncode!=0 or not output.exists():return blocked('靠近路径未通过检查，详见 '+str(directory/'worker.log'))
            plan=json.loads(output.read_text())
        finally:
            if process.poll() is None:
                process.terminate()
                try:process.wait(timeout=1.)
                except subprocess.TimeoutExpired:process.kill();process.wait(timeout=1.)
    if not command_matches_approach(backend,plan):return blocked('规划期间保持目标发生变化')
    print(f'使能后先用约{plan["times_s"][-1]:.1f}秒慢速靠近起点；每轴偏差≤2°、速度<0.03rad/s并持续停稳0.5秒后开始。',flush=True)
    return run_approach(backend,case,plan,clear,shutdown,record,mirror,start_tolerance_rad=float(START_TOLERANCE_RAD))


if __name__=='__main__':
    request=json.loads(Path(sys.argv[1]).read_text())
    Path(sys.argv[2]).write_text(json.dumps(build_enabled_approach(request),allow_nan=False,indent=2)+'\n')
