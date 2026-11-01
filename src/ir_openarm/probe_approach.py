"""Screen and execute a separate, bounded approach to a probe's exact start."""
import math
import time
import mujoco
import numpy as np
from .tracking_probe import SIDES, sample, set_q, measurements, stop_reason
from .probe_validation import check_start


def plan_approach(sim, case, clearance):
    before=np.array([sim.data.qpos[sim.arms[s]['q']] for s in SIDES])
    after=np.asarray(case['nodes_rad'][0],dtype=float)
    if before.shape!=(2,7) or after.shape!=(2,7) or not np.isfinite([before,after]).all():
        raise ValueError('approach: invalid joint positions')
    for n,s in enumerate(SIDES):
        lo,hi=sim.arms[s]['limits'].T
        if np.any(before[n]<lo) or np.any(before[n]>hi) or np.any(after[n]<lo) or np.any(after[n]>hi):
            raise ValueError(f'{s}: approach starts/ends outside working interval; no automatic approach')
        if np.max(np.abs(sim.data.qvel[sim.arms[s]['dof']]))>.03:
            raise ValueError(f'{s}: hold still before planning approach')
    delta=float(np.max(np.abs(after-before)))
    duration=max(12.,1.875*delta/.25,math.sqrt(5.774*delta/.5),(60*delta/4.)**(1/3))
    scratch=mujoco.MjData(sim.model);scratch.qpos[:]=sim.data.qpos
    # Bound Cartesian speed using a normalized-time quintic path, then screen
    # at >=120Hz at the final duration. Never change the saved test trajectory.
    prior=None;peak=0.
    for u in np.linspace(0,1,501):
        h=10*u**3-15*u**4+6*u**5
        set_q(sim,before+h*(after-before),scratch)
        tcp=np.array([sim.tcp(s,scratch)[0] for s in SIDES])
        if prior is not None:peak=max(peak,float(np.max(np.linalg.norm(tcp-prior,axis=1)))*500)
        prior=tcp
    duration=max(duration,peak/.08*1.02)
    plan=dict(nodes_rad=[before.tolist(),after.tolist()],times_s=[0.,duration],settle_s=5.)
    gap=.25
    for t in np.linspace(0,duration,math.ceil(duration*120)+1):
        set_q(sim,sample(plan,t)[0],scratch)
        gap=min(gap,clearance.minimum(scratch))
        if gap<.02:
            location='current pose' if t==0 else f'approach path at {t:.2f}s'
            raise ValueError(f'approach: {location}: model clearance {gap*1000:.2f}mm below 20mm; '
                             'check the supported starting pose and approach path before retrying')
    plan['min_clearance_m']=gap
    return plan


def command_matches_approach(backend, plan):
    """Enable captures a new pose; reject operator movement during enable."""
    before=np.asarray(plan['nodes_rad'][0])
    return all(np.max(np.abs(backend.sim.arms[s]['command']-before[n]))<=.001
               for n,s in enumerate(SIDES))


def run_approach(backend, case, plan, clearance, shutdown, record, mirror=None, *, start_tolerance_rad=.02):
    """Already locally authorized and holding. Returns False on soft failure.

    Feedback/torque/speed/control deadlines retain the backend's hard stops.
    Normal approach/settling samples never enter the trajectory trace.
    """
    def blocked(reason):
        backend.sim.mode='hold'
        for a in backend.sim.arms.values():a['velocity'][:]=0.
        backend.motion_inhibit={'reason':'probe_start_not_reached','message':reason,'action':'probe_start'}
        backend.event('approach_blocked',**backend.motion_inhibit)
        print(reason+' 继续保持；承托后回车退出，不执行测试轨迹。',flush=True)
        return False
    if not command_matches_approach(backend,plan):
        return blocked('使能期间姿态发生变化，需要重新规划起点靠近路径。')
    backend.sim.mode='probe'
    start=time.monotonic();settled_since=None
    period=1/backend.config['requested_hz'];duration=plan['times_s'][-1]
    backend.event('approach_start',plan=plan)
    def provide(b,now,dt):
        elapsed=now-start;q,v=sample(plan,elapsed)
        row=dict(time_s=elapsed,**measurements(b.sim,q,clearance))
        reason=stop_reason(row);row['stop_reason']=reason;record(row)
        if reason:raise RuntimeError('approach: '+reason)
        for n,s in enumerate(SIDES):
            b.sim.arms[s]['command']=q[n].copy();b.sim.arms[s]['velocity']=v[n].copy()
    while not shutdown.is_set():
        now=time.monotonic()
        backend.cycle([],now,shutdown.is_set,target_provider=provide)
        if mirror:mirror.check()
        if backend.fault or not backend.enabled:raise RuntimeError(backend.fault or 'approach disabled')
        if now-start>=duration:
            try:check_start(backend.sim,case,tolerance_rad=start_tolerance_rad)
            except ValueError:settled_since=None
            else:
                if settled_since is None:settled_since=now
                if now-settled_since>=.5:
                    backend.sim.mode='hold'
                    backend.event('approach_complete',duration_s=now-start)
                    return True
            if now-start>duration+plan['settle_s']:
                return blocked('轨迹起点尚未到位或未停稳。')
        shutdown.wait(max(0,period-(time.monotonic()-now)))
    raise RuntimeError('operator stopped approach')
