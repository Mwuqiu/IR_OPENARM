#!/usr/bin/env python3
"""Device-free, bounded large-motion tracking probes and shared hardware plans."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import mujoco
import numpy as np
from .clearance_parts import BodyParts

from .paths import config_dir, sim_dir
from .vr_core import DualArmVR, rotation_vector

ROOT = config_dir().parent  # legacy alias: repo root in dev; prefer paths helpers below

STAGES = {
    'check': dict(scale=.35, joint_speed=.25, accel=.5, tcp_speed=.08),
    'normal': dict(scale=.65, joint_speed=.35, accel=.7, tcp_speed=.12),
    'wide': dict(scale=1., joint_speed=.45, accel=.8, tcp_speed=.16),
}
SIDES = ('left', 'right')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest() if Path(path).exists() else None


def profile():
    c = json.loads((config_dir()/'vr_hardware.json').read_text())
    c.update(target_speed_rad_s=.45, target_accel_rad_s2=.8,
             max_translation_m=.2, max_target_translation_speed_m_s=.18)
    return c


def probe_baseline():
    """Probe servo baseline: the 2026-10-28 empty-arm validated kp/kd/rate
    from the tuned tracking profile on top of the conservative profile().

    Kept separate from profile(): the friction-tune experiment envelope and
    several behavior tests anchor to the conservative base. The probe plan
    binds this baseline so simulated and physical runs share servo gains.
    """
    c = profile()
    tuned = json.loads((config_dir()/'vr_tracking_tuned.json').read_text())
    if tuned.get('schema') != 1 or tuned.get('name') != 'empty_arm_tracking_20261028':
        raise ValueError('unsupported tracking profile for probe baseline')
    c.update({k: tuned['hardware_overrides'][k] for k in ('kp', 'kd', 'requested_hz')})
    return c


def make_sim(config_profile=None):
    c = config_profile or profile()
    # Probe metrics, plans and recorded evidence are defined at the flange
    # (ee_base_link); pin it so the VR default control point (pinch centre)
    # does not silently change existing cases and evidence.
    flange = {s: {'position_m': [0, 0, 0], 'quaternion_xyzw': [0, 0, 0, 1], 'calibrated': False}
              for s in SIDES}
    sim = DualArmVR(sim_dir()/'vr_config.json', config_overrides={
        'tcp_frames': flange,
        'reference_mode': 'fixed', 'reference_basis': [[0, 0, -1], [-1, 0, 0], [0, 1, 0]],
        'kp': c['kp'], 'kd': c['kd'], 'control_hz': c['requested_hz'],
        'max_joint_speed_rad_s': c['target_speed_rad_s'],
        'max_joint_accel_rad_s2': c['target_accel_rad_s2'],
        'joint_velocity_feedforward': c.get('joint_velocity_feedforward',False),
        'max_translation_m': c['max_translation_m'],
        **{k: c[k] for k in ('command_lead_rad', 'max_target_position_error_m',
           'max_target_rotation_error_rad', 'max_target_rotation_speed_rad_s',
           'max_target_translation_speed_m_s')}})
    scales = {}
    for side, a in sim.arms.items():
        suffix = '' if side == 'left' else '_right'
        mp = config_dir()/f'joint_ranges{suffix}.json'
        measured = json.loads(mp.read_text())['joints'] if mp.exists() else {}
        cp = config_dir()/f'joint_calibration{suffix}.json'
        calibration = json.loads(cp.read_text()).get('joints', {}) if cp.exists() else {}
        cfg = json.loads((config_dir()/f'gravity_drag_{side}.json').read_text())
        for i in range(7):
            lo, hi = a['limits'][i]
            m, cal = measured.get(str(i+1), {}), calibration.get(str(i+1), {})
            a['limits'][i] = [max(lo, m.get('min_rad', lo), cal.get('lower_rad', lo)),
                              min(hi, m.get('max_rad', hi), cal.get('upper_rad', hi))]
        a['limits'] += np.array([1, -1])*math.radians(cfg['limit_margin_deg'])
        if np.any(np.diff(a['limits'], axis=1) <= .03):
            raise ValueError('working interval too narrow')
        margin = np.minimum(.05, np.diff(a['limits'], axis=1).ravel()*.2)
        center = np.clip(a['home'], a['limits'][:, 0]+margin, a['limits'][:, 1]-margin)
        a['home'] = center.copy()
        sim.data.qpos[a['q']] = center
        scales[side] = np.array(c.get('position_gravity_scales',{}).get(side,
            cfg.get('gravity_scales', [cfg['gravity_scale']]*7)))
        sim.model.actuator_ctrlrange[a['act']] = np.column_stack([-np.array(cfg['torque_limit_nm']), cfg['torque_limit_nm']])
    mujoco.mj_forward(sim.model, sim.data)
    sim.release()
    sim.probe_scales = scales
    return sim


class Clearance:
    """Convex distance screen with disconnected chassis parts kept separate.

    Skips same/adjacent assembly and finger siblings.

    Does not model cables, payload, humans or unmodelled lab obstacles.
    """
    def __init__(self, sim):
        m = sim.model
        geoms = [i for i in range(m.ngeom) if m.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH
                 and m.geom(i).name.endswith('_visual')]
        def near(a, b):
            if m.body_parentid[a] == m.body_parentid[b]:
                return True
            for _ in range(3):
                if a == b:
                    return True
                a = int(m.body_parentid[a])
            return False
        self.pairs = [(i, j) for n, i in enumerate(geoms) for j in geoms[n+1:]
                      if not near(int(m.geom_bodyid[i]), int(m.geom_bodyid[j]))
                      and not near(int(m.geom_bodyid[j]), int(m.geom_bodyid[i]))]
        self.sim = sim
        self.body_parts = BodyParts(m, self.pairs)
        self.unsplit_pairs = [(i,j) for i,j in self.pairs if self.body_parts.body not in (i,j)]
        self.indices = np.asarray(self.unsplit_pairs,dtype=int).reshape(-1,2)

    def minimum(self, data=None):
        s = self.sim
        d = data if data is not None else s.data
        best = self.body_parts.minimum(d,.25)
        if not self.unsplit_pairs:
            return best
        ii, jj = self.indices.T
        lower = np.linalg.norm(d.geom_xpos[ii]-d.geom_xpos[jj], axis=1)-s.model.geom_rbound[ii]-s.model.geom_rbound[jj]
        for k in np.argsort(lower):
            if lower[k] >= best:
                break
            i,j = self.unsplit_pairs[k]
            best = min(best, float(mujoco.mj_geomDistance(s.model,d,i,j,.25,None)))
        return best


def sample(case, t):
    nodes = np.asarray(case['nodes_rad'])
    times = np.asarray(case['times_s'])
    if t <= 0:
        return nodes[0].copy(), np.zeros((2, 7))
    if t >= times[-1]:
        return nodes[-1].copy(), np.zeros((2, 7))
    k = int(np.searchsorted(times, t, side='right')-1)
    duration = times[k+1]-times[k]
    u = (t-times[k])/duration
    h = 10*u**3-15*u**4+6*u**5
    dh = (30*u*u-60*u**3+30*u**4)/duration
    return nodes[k]+h*(nodes[k+1]-nodes[k]), dh*(nodes[k+1]-nodes[k])


def set_q(sim, q, data=None):
    d = data if data is not None else sim.data
    for n, side in enumerate(SIDES):
        d.qpos[sim.arms[side]['q']] = q[n]
    mujoco.mj_forward(sim.model, d)


def build_case(sim, stage, side, pattern):
    st = STAGES[stage]
    center = np.array([sim.arms[s]['home'] for s in SIDES])
    # Axes 1,2,4 provide gross workspace motion; narrow wrist limits are preserved.
    vectors = {'yaw': [1,0,0,0,0,0,0], 'lift': [0,1,0,0,0,0,0],
               'reach': [0,0,0,1,0,0,0], 'diagonal': [.7,.6,0,-.5,0,0,0]}
    direction = np.array(vectors[pattern])*st['scale']*.55
    nodes = [center.copy()]
    for sign in (1, -1, 1, 0):
        q = center.copy()
        for n, s in enumerate(SIDES):
            if side not in (s, 'both'):
                continue
            a = sim.arms[s]
            margin = np.minimum(.04, np.diff(a['limits'], axis=1).ravel()*.15)
            mirror = -1 if s == 'right' and pattern != 'reach' else 1
            q[n] = np.clip(center[n]+direction*sign*mirror,
                           a['limits'][:,0]+margin, a['limits'][:,1]-margin)
        nodes.append(q)
    times = [0.]
    scratch = mujoco.MjData(sim.model)
    scratch.qpos[:] = sim.data.qpos
    for before, after in zip(nodes, nodes[1:]):
        delta = float(np.max(np.abs(after-before)))
        # Quintic segment analytical velocity/acceleration/jerk bounds.
        duration = max(.8, 1.875*delta/st['joint_speed'],
                       math.sqrt(5.774*delta/st['accel']), (60*delta/4.)**(1/3))
        # Bound Cartesian speed along the curved FK path, not endpoint chord.
        prior = None
        max_dp = 0.
        for u in np.linspace(0, 1, 101):
            h = 10*u**3-15*u**4+6*u**5
            set_q(sim, before+h*(after-before), scratch)
            p = np.array([sim.tcp(s, scratch)[0] for s in SIDES])
            if prior is not None:
                max_dp = max(max_dp, float(np.max(np.linalg.norm(p-prior, axis=1)))*100)
            prior = p
        duration = max(duration, max_dp/st['tcp_speed']*1.02)
        times.append(times[-1]+duration)
    return dict(id=f'{stage}_{side}_{pattern}', stage=stage, side=side, pattern=pattern,
                times_s=times, nodes_rad=np.array(nodes).tolist(), settle_s=2.)


def preflight(sim, case, clearance):
    d = mujoco.MjData(sim.model)
    d.qpos[:] = sim.data.qpos
    points = {s: [] for s in SIDES}
    min_gap, max_speed, max_joint = 1., 0., 0.
    previous = None
    count = math.ceil(case['times_s'][-1]*120)
    dt = case['times_s'][-1]/count
    for t in np.linspace(0, case['times_s'][-1], count+1):
        q, v = sample(case, t)
        set_q(sim, q, d)
        min_gap = min(min_gap, clearance.minimum(d))
        p = np.array([sim.tcp(s, d)[0] for s in SIDES])
        for n,s in enumerate(SIDES):
            points[s].append(p[n])
        if previous is not None:
            max_speed = max(max_speed, float(np.max(np.linalg.norm(p-previous, axis=1)))/dt)
        max_joint = max(max_joint, float(np.max(np.abs(v))))
        previous = p
    spans = {s: (np.ptp(np.array(p), axis=0)*1000).tolist() for s,p in points.items()}
    excursion = max(float(np.max(np.linalg.norm(np.array(p)-p[0], axis=1))) for p in points.values())
    failures = []
    if min_gap < .02: failures.append('model clearance below 20mm')
    if excursion > .19: failures.append('TCP displacement exceeds 190mm from clutch origin')
    return dict(accepted=not failures, reasons=failures, clearance_m=min_gap,
                peak_tcp_speed_m_s=max_speed, peak_joint_speed_rad_s=max_joint,
                tcp_axis_span_mm=spans, max_excursion_m=excursion)


def packet(sim, q, start_q, sequence, t):
    d = mujoco.MjData(sim.model)
    d.qpos[:] = sim.data.qpos
    set_q(sim, start_q, d)
    origins = {s: sim.tcp(s, d) for s in SIDES}
    set_q(sim, q, d)
    controls = {}
    basis = sim.fixed_basis
    for s in SIDES:
        p,r = sim.tcp(s,d)
        p0,r0 = origins[s]
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, (basis.T@r@r0.T@basis).ravel())
        controls[s] = dict(position=(basis.T@(p-p0)).tolist(), quaternion=np.roll(quat,-1).tolist(),
                           grip=sequence>0, trigger=0., tracking_valid=True)
    return dict(session='tracking-probe', sequence=sequence, sample_time_s=t,
                reference_epoch=0, controllers=controls)


def plant_step(sim, steps):
    """Ideal torque servo using hardware PD, gravity scales and torque caps.

    Omits CAN latency, backlash and unidentified friction; not a digital twin.
    """
    saturated = False
    for _ in range(steps):
        sim.gravity.qpos[:] = sim.data.qpos
        sim.gravity.qvel[:] = 0
        mujoco.mj_forward(sim.model, sim.gravity)
        for side,a in sim.arms.items():
            torque = (np.array(sim.config['kp'])*(a['command']-sim.data.qpos[a['q']])
                      + np.array(sim.config['kd'])*(a['velocity']-sim.data.qvel[a['dof']])
                      + sim.probe_scales[side]*sim.gravity.qfrc_bias[a['dof']])
            low,high = sim.model.actuator_ctrlrange[a['act']].T
            saturated |= bool(np.any((torque<low)|(torque>high)))
            sim.data.ctrl[a['act']] = np.clip(torque,low,high)
        mujoco.mj_step(sim.model,sim.data)
    mujoco.mj_forward(sim.model,sim.data)
    return saturated


def measurements(sim, q, clearance):
    d = mujoco.MjData(sim.model)
    d.qpos[:] = sim.data.qpos
    set_q(sim,q,d)
    rows = {}
    for n,s in enumerate(SIDES):
        a = sim.arms[s]
        p,r = sim.tcp(s)
        target,tr = sim.tcp(s,d)
        rows[s] = dict(reference_tcp_m=target.tolist(), actual_tcp_m=p.tolist(),
            reference_q_rad=q[n].tolist(), command_q_rad=a['command'].tolist(),
            actual_q_rad=sim.data.qpos[a['q']].tolist(),
            intent_error_mm=float(np.linalg.norm(target-p)*1000),
            rotation_error_deg=float(np.linalg.norm(rotation_vector(tr@r.T))*180/math.pi),
            joint_error_rad=float(np.max(np.abs(a['command']-sim.data.qpos[a['q']]))))
    gap = clearance.minimum()
    speed = max(float(np.max(np.abs(sim.data.qvel[a['dof']]))) for a in sim.arms.values())
    margin = min(float(np.min(np.minimum(sim.data.qpos[a['q']]-a['limits'][:,0],
                                         a['limits'][:,1]-sim.data.qpos[a['q']]))) for a in sim.arms.values())
    return dict(arms=rows, clearance_m=gap, actual_joint_speed_rad_s=speed, joint_margin_rad=margin)


def stop_reason(row):
    scalars = [row['clearance_m'],row['actual_joint_speed_rad_s'],row['joint_margin_rad']]
    scalars += [a[k] for a in row['arms'].values() for k in ('intent_error_mm','rotation_error_deg','joint_error_rad')]
    if not np.isfinite(scalars).all():return 'non-finite feedback'
    if row['clearance_m'] < .015:return 'model clearance below 15mm'
    if row['joint_margin_rad'] < 0:return 'working joint limit crossed'
    if row['actual_joint_speed_rad_s'] > 1.2:return 'actual joint overspeed'
    if max(a['joint_error_rad'] for a in row['arms'].values()) > .15:return 'joint tracking error above 0.15rad'
    if max(a['intent_error_mm'] for a in row['arms'].values()) > 50:return 'TCP intent error above 50mm'
    if max(a['rotation_error_deg'] for a in row['arms'].values()) > 15:return 'orientation error above 15deg'
    return None


def run_case(case, layer, out, config_profile=None):
    sim = make_sim(config_profile)
    clear = Clearance(sim)
    q0 = np.array(case['nodes_rad'][0])
    set_q(sim,q0)
    sim.release()
    dt = 1/sim.config['control_hz']
    rows, reason, saturated = [], None, False
    remainder = 0.
    with out.open('x') as f:
        for n in range(math.ceil((case['times_s'][-1]+case['settle_s'])/dt)+1):
            t = n*dt
            # One release frame and one origin frame before motion.
            q,v = sample(case,max(0,t-2*dt))
            if layer == 'joint':
                for i,s in enumerate(SIDES):
                    sim.arms[s]['command'] = q[i].copy()
                    sim.arms[s]['velocity'] = v[i].copy()
            else:
                sim.accept(packet(sim,q,q0,n,t),t)
                sim.update(t,dt)
            remainder += dt
            steps = int((remainder+1e-10)/sim.model.opt.timestep)
            remainder -= steps*sim.model.opt.timestep
            saturated |= plant_step(sim,steps)
            row = dict(time_s=t, **measurements(sim,q,clear))
            row['tracking'] = sim.trace()
            f.write(json.dumps(row,allow_nan=False)+'\n')
            rows.append(row)
            reason = stop_reason(row)
            if reason:break
    active = SIDES if case['side']=='both' else (case['side'],)
    errors = [r['arms'][s]['intent_error_mm'] for r in rows for s in active]
    per_arm_p95 = {s: float(np.percentile([r['arms'][s]['intent_error_mm'] for r in rows],95)) for s in active}
    worst_p95 = max(per_arm_p95.values())
    steady = [r['arms'][s]['intent_error_mm'] for r in rows if r['time_s']>case['times_s'][-1]+1 for s in active]
    spans = {}
    for s in active:
        actual = np.array([r['arms'][s]['actual_tcp_m'] for r in rows])
        ref = np.array([r['arms'][s]['reference_tcp_m'] for r in rows])
        spans[s] = dict(actual_mm=(np.ptp(actual,axis=0)*1000).tolist(), reference_mm=(np.ptp(ref,axis=0)*1000).tolist())
    reasons = [reason] if reason else []
    if worst_p95>20:reasons.append('p95 TCP error above 20mm')
    if not steady or max(steady)>10:reasons.append('steady TCP error above 10mm or not reached')
    if saturated:reasons.append('torque saturation')
    for s in active:
        a,b=np.array(spans[s]['actual_mm']),np.array(spans[s]['reference_mm'])
        if np.any(a[b>20]<.8*b[b>20]):reasons.append('less than 80% requested excursion achieved')
    return dict(passed=not reasons, reasons=reasons, completed=reason is None,
                duration_s=rows[-1]['time_s'], error_p95_mm=worst_p95, per_arm_p95_mm=per_arm_p95,
                error_max_mm=max(errors), steady_max_mm=max(steady) if steady else None,
                torque_saturated=saturated, spans=spans,
                min_clearance_m=min(r['clearance_m'] for r in rows))


def evaluate_case(case, out):
    sim=make_sim(probe_baseline())
    case['preflight']=preflight(sim,case,Clearance(sim))
    result=dict(preflight=case['preflight'])
    if case['preflight']['accepted']:
        for layer in ('joint','cartesian'):
            result[layer]=run_case(case,layer,out/f"{case['id']}_{layer}.jsonl",probe_baseline())
    return case,result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=1,choices=range(1,5),help='independent simulation processes')
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    sim=make_sim(probe_baseline())
    plan=dict(schema=1, hardware_authorized=False, profile=probe_baseline(), stages=STAGES,
              initial_q_rad={s:a['home'].tolist() for s,a in sim.arms.items()},
              files={str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__),ROOT/'src/ir_openarm/vr_core.py',
                ROOT/'sim/openarm_v2_teleop.xml',ROOT/'sim/vr_config.json',
                ROOT/'config/joint_ranges.json',ROOT/'config/joint_ranges_right.json',
                ROOT/'config/gravity_drag_left.json',ROOT/'config/gravity_drag_right.json']}, cases=[])
    report=dict(simulation_only=True, hardware_accuracy_verified=False, cases={})
    # Offline exploration may evaluate higher tiers even after a lower-tier fail.
    # This is diagnosis, NEVER an automatic hardware escalation policy.
    cases=[build_case(sim,stage,side,pattern) for stage in STAGES for side in (*SIDES,'both')
           for pattern in ('yaw','lift','reach','diagonal')]
    def save(result):
        case,row=result
        plan['cases'].append(case)
        order={c['id']:i for i,c in enumerate(cases)}
        plan['cases'].sort(key=lambda c:order[c['id']])
        report['cases'][case['id']]=row
        print(case['id'],json.dumps({k:v.get('passed',v.get('accepted')) for k,v in row.items()}),flush=True)
        (args.out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
        (args.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    if args.workers==1:
        for case in cases:save(evaluate_case(case,args.out))
    else:
        from concurrent.futures import ProcessPoolExecutor,as_completed
        import multiprocessing
        with ProcessPoolExecutor(args.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
            futures=[pool.submit(evaluate_case,case,args.out) for case in cases]
            for future in as_completed(futures):save(future.result())
    print(args.out.resolve()/'report.json')


if __name__=='__main__':main()
