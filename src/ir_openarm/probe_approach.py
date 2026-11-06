"""Screen and execute a separate, bounded approach to a probe's exact start."""
import math
import time
import mujoco
import numpy as np
from .identification import IDS
from .tracking_probe import SIDES, sample, set_q, measurements, stop_reason
from .probe_validation import check_start

RECOVERY_MAX_RAD = .35          # 超出此脱离不是“失能重力下垂”的签名，须人工检查
RECOVERY_INSET_RAD = .02        # 回区目标停在限位内侧这么远
RECOVERY_SPEED_RAD_S = .08      # 区间外行程的慢速上限
RECOVERY_ACCEL_RAD_S2 = .3


def _inset(lo, hi):
    return np.minimum(RECOVERY_INSET_RAD, (hi-lo)/4)


def plan_recovery(sim, clearance):
    """Bounded return into the working interval, or None when already inside.

    Only monotone inward travel of out-of-range joints is ever planned, at
    RECOVERY_SPEED_RAD_S. Excursions beyond RECOVERY_MAX_RAD, a moving arm,
    or a colliding current pose stay manual: those are not the routine
    "disabled arm sagged out of its soft limits" signature this automates.
    """
    before=np.array([sim.data.qpos[sim.arms[s]['q']] for s in SIDES])
    if before.shape!=(2,7) or not np.isfinite(before).all():
        raise ValueError('recovery: invalid joint positions')
    target=before.copy();moves=[]
    for n,s in enumerate(SIDES):
        lo,hi=sim.arms[s]['limits'].T
        if np.max(np.abs(sim.data.qvel[sim.arms[s]['dof']]))>.03:
            raise ValueError(f'{s}: hold still before planning recovery')
        excursion=np.maximum(lo-before[n],before[n]-hi)
        if np.any(excursion>RECOVERY_MAX_RAD):
            j=int(np.argmax(excursion))
            raise ValueError(f'{s} J{j+1}: {math.degrees(excursion[j]):.1f}° outside the working interval '
                             f'(> {math.degrees(RECOVERY_MAX_RAD):.0f}°); move it back by hand first')
        clamped=np.clip(before[n],lo+_inset(lo,hi),hi-_inset(lo,hi))
        for j in range(7):
            if clamped[j]!=before[n][j]:
                moves.append(dict(side=s,joint=j+1,from_rad=float(before[n][j]),to_rad=float(clamped[j])))
        target[n]=clamped
    if not moves:
        return None
    delta=float(np.max(np.abs(target-before)))
    duration=max(4.,1.875*delta/RECOVERY_SPEED_RAD_S,
                 math.sqrt(5.774*delta/RECOVERY_ACCEL_RAD_S2),(60*delta/2.)**(1/3))
    plan=dict(nodes_rad=[before.tolist(),target.tolist()],times_s=[0.,duration],settle_s=4.,moves=moves)
    scratch=mujoco.MjData(sim.model);scratch.qpos[:]=sim.data.qpos
    gap=.25
    for t in np.linspace(0,duration,math.ceil(duration*120)+1):
        set_q(sim,sample(plan,t)[0],scratch)
        gap=min(gap,clearance.minimum(scratch))
        if gap<.02:
            location='current pose' if t==0 else f'recovery path at {t:.2f}s'
            raise ValueError(f'recovery: {location}: model clearance {gap*1000:.2f}mm below 20mm; '
                             'move the arm into free space by hand first')
    plan['min_clearance_m']=gap
    return plan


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


def start_recovery(backend):
    """Arm a bounded return into the working interval from live feedback.

    Uses the same transition envelope as ready/zero (commands may never
    travel further out than the start pose). Non-blocking: the caller keeps
    cycling the backend, and a 'hold' action cancels it like any transition.
    Returns the list of (side, joint) moved, or [] when already inside.
    Raises ValueError when an excursion is too large to be a routine sag.
    """
    before={s:np.array([backend.frames[s][i]['q_rad'] for i in IDS]) for s in SIDES}
    after={};moves=[]
    for s in SIDES:
        lo,hi=backend.sim.arms[s]['limits'].T
        excursion=np.maximum(lo-before[s],before[s]-hi)
        if np.any(excursion>RECOVERY_MAX_RAD):
            j=int(np.argmax(excursion))
            raise ValueError(f'{s} J{j+1} 在工作区间外 {math.degrees(excursion[j]):.1f}°'
                             f'（> {math.degrees(RECOVERY_MAX_RAD):.0f}°），请先失能后用手扶回')
        clamped=np.clip(before[s],lo+_inset(lo,hi),hi-_inset(lo,hi))
        after[s]=clamped
        for j in range(7):
            if clamped[j]!=before[s][j]:moves.append((s,j+1))
    if not moves:
        backend.event('recovery_skipped',reason='already inside working interval')
        return []
    delta=float(max(np.max(np.abs(after[s]-before[s])) for s in SIDES))
    duration=max(4.,1.875*delta/RECOVERY_SPEED_RAD_S,
                 math.sqrt(5.774*delta/RECOVERY_ACCEL_RAD_S2),(60*delta/2.)**(1/3))
    now=time.monotonic()
    backend.reset_targets()
    backend.transition={'before':before,'after':after,'start':now,'duration':duration,'name':'recover'}
    backend.sim.mode='moving_recover'
    backend.position_ramp=now
    backend.event('recovery_start',moves=moves,duration_s=duration)
    return moves


def run_recovery(backend, plan, shutdown, mirror=None):
    """Blocking wrapper around start_recovery for the scripted probe flow.

    Targets are recomputed from live feedback after enable: the pre-enable
    plan is for the operator prompt, not for controlling the motion.
    """
    start=time.monotonic()
    try:moves=start_recovery(backend)
    except ValueError as exc:raise RuntimeError(str(exc)) from exc
    if not moves:
        return
    period=1/backend.config['requested_hz']
    while backend.transition is not None:
        now=time.monotonic()
        backend.cycle([],now,shutdown.is_set)
        if mirror:mirror.check()
        if shutdown.is_set() or backend.fault or not backend.enabled:
            raise RuntimeError(backend.fault or 'operator stopped recovery')
        shutdown.wait(max(0,period-(time.monotonic()-now)))
    if backend.motion_inhibit:
        raise RuntimeError('recovery did not settle: '+backend.motion_inhibit['message'])
    # Recapture so the follow-up approach plan and command start from the
    # same measured pose; the 1° transition settle tolerance is too coarse
    # for run_approach's 1 mrad handoff check.
    backend.reset_targets()
    backend.event('recovery_complete',duration_s=time.monotonic()-start)
