#!/usr/bin/env python3
"""Offline VR response screening. Never opens CAN, ADB or a network socket.

Recorded targets reconstruct relative controller motion, not raw XR packets.
The torque-servo model omits identified friction, CAN delay and backlash.
"""
import argparse
import copy
import json
import math
from pathlib import Path

import mujoco
import numpy as np

from ir_openarm.tracking_probe import make_sim, plant_step, set_q, packet, Clearance, SIDES

ROOT = Path(__file__).resolve().parents[1]


def read_run(path):
    samples = []
    with Path(path).open() as stream:
        for line in stream:
            row = json.loads(line)
            if row.get('kind') == 'meta':
                meta = row
            if row.get('kind') == 'sample':
                samples.append(row)
            if row.get('kind') == 'disable':
                break
    active = [i for i, r in enumerate(samples)
              if any(t['engaged'] for t in r.get('tracking', {}).values())]
    return meta, samples[active[0]:active[-1]+1]


def simulation(config, initial=None):
    s = make_sim()  # Measured joint intervals, per-axis torque caps, empty scene.
    s.config.update(kp=config['kp'], kd=config['kd'], control_hz=60,
        max_joint_speed_rad_s=config['target_speed_rad_s'],
        max_joint_accel_rad_s2=config['target_accel_rad_s2'],
        target_filter_tau_s=config.get('target_filter_tau_s', .06))
    for k in ('max_translation_m', 'max_target_translation_speed_m_s',
              'max_target_position_error_m', 'max_target_rotation_error_rad',
              'max_target_rotation_speed_rad_s', 'command_lead_rad'):
        s.config[k] = config[k]
    if 'joint_limit_braking_margin_rad' in config:
        s.config['joint_limit_braking_margin_rad'] = config['joint_limit_braking_margin_rad']
    if initial is not None:
        set_q(s, initial)
    s.release()
    return s


def replay_packet(row, origins, prior, sequence, t):
    controls = {}
    for side in SIDES:
        tr = row['tracking'][side]
        active = tr['engaged']
        if active and not prior[side]:
            origins[side] = tr['intent']
        p = np.zeros(3); r = np.eye(3)
        if active:
            origin = origins[side]
            p = np.array(tr['intent']['position_m']) - origin['position_m']
            r = np.array(tr['intent']['rotation']) @ np.array(origin['rotation']).T
        q = np.empty(4)
        # Convert the world delta back to the fixed Quest input basis.
        basis = np.array([[0,0,-1],[-1,0,0],[0,1,0]])
        mujoco.mju_mat2Quat(q, (basis.T @ r @ basis).ravel())
        controls[side] = dict(position=(basis.T @ p).tolist(),
            quaternion=np.roll(q, -1).tolist(), grip=active, tracking_valid=True)
        prior[side] = active
    return dict(session='offline-recorded-intent', sequence=sequence,
        sample_time_s=t, reference_epoch=0, controllers=controls)


def run(config, recorded=None, pattern='yaw', period=4., duration=12., delay_frames=0):
    initial = None if recorded is None else np.array([
        recorded[0]['tracking'][side]['actual_q_rad'] for side in SIDES])
    s = simulation(config, initial)
    q0 = np.array([s.data.qpos[s.arms[side]['q']] for side in SIDES])
    prime = packet(s, q0, q0, 0, -1/60)
    s.accept(prime, -1/60)
    origins = {}; prior = dict.fromkeys(SIDES, False)
    scratch = mujoco.MjData(s.model); scratch.qpos[:] = s.data.qpos
    clearance = Clearance(s)
    vectors = {'yaw': [1,0,0,0,0,0,0], 'lift': [0,1,0,0,0,0,0],
               'reach': [0,0,0,1,0,0,0], 'diagonal': [.7,.6,0,-.5,0,0,0]}
    times = (np.array([r['monotonic_s'] for r in recorded]) if recorded
             else np.arange(0, duration, 1/60))
    times -= times[0]
    rows = []; remainder = 0.; old_t = -1/60; last_v = np.zeros((2,7))
    was_engaged = dict.fromkeys(SIDES, False)
    queued = []
    for n, t in enumerate(times):
        dt = float(t-old_t); old_t = t
        if recorded:
            p = replay_packet(recorded[n], origins, prior, n+1, float(t))
        else:
            q = q0.copy()
            for i, side in enumerate(SIDES):
                sign = -1 if side == 'right' and pattern != 'reach' else 1
                q[i] += sign*.20*np.array(vectors[pattern])*math.sin(2*math.pi*t/period)
            # Begin at a stationary origin before the first nonzero request.
            set_q(s, q, scratch)
            p = packet(s, q, q0, n+1, float(t))
        s.accept(p, float(t)); s.update(float(t), dt)
        before = {}
        for side, a in s.arms.items():
            if a['engaged']:
                before[side] = dict(intent=a['intent_target'][0].copy(),
                    clipped=bool(np.linalg.norm(a['intent_target'][0]-a['raw_target'][0]) > .001),
                    ik_error=a['diagnostics']['ik_error_m'])
        v = np.array([s.arms[side]['velocity'].copy() for side in SIDES])
        accelerations = {side: float(np.max(np.abs(v[i]-last_v[i]))/min(dt,.05))
                        if was_engaged[side] else 0. for i, side in enumerate(SIDES)}
        was_engaged = {side: a['engaged'] for side,a in s.arms.items()}
        last_v = v
        remainder += dt
        steps = int((remainder+1e-10)/s.model.opt.timestep)
        remainder -= steps*s.model.opt.timestep
        targets = [(a['command'].copy(),a['velocity'].copy()) for a in s.arms.values()]
        queued.append(targets)
        if delay_frames:
            delayed = queued[max(0,len(queued)-1-delay_frames)]
            for a,(command,velocity) in zip(s.arms.values(),delayed):
                a['command'],a['velocity'] = command.copy(),velocity.copy()
        saturated = plant_step(s, steps)
        for a,(command,velocity) in zip(s.arms.values(),targets):
            a['command'],a['velocity'] = command,velocity
        gap = clearance.minimum() if n % 12 == 0 else None
        for side, data in before.items():
            a = s.arms[side]; actual = s.tcp(side)[0]
            rows.append(dict(t=float(t), side=side,
                intent=data['intent'].tolist(), actual=actual.tolist(),
                error_mm=1000*float(np.linalg.norm(data['intent']-actual)),
                clipped=data['clipped'], ik_error_mm=1000*data['ik_error'],
                command_error_rad=float(np.max(np.abs(a['command']-s.data.qpos[a['q']]))),
                actual_q_rad=s.data.qpos[a['q']].tolist(), command_q_rad=a['command'].tolist(),
                reference_q_rad=(q[SIDES.index(side)].tolist() if not recorded else None),
                joint_penetration_rad=float(max(0.,np.max(a['limits'][:,0]-s.data.qpos[a['q']]),
                    np.max(s.data.qpos[a['q']]-a['limits'][:,1]))),
                command_penetration_rad=float(max(0.,np.max(a['limits'][:,0]-a['command']),
                    np.max(a['command']-a['limits'][:,1]))),
                speed_rad_s=float(np.max(np.abs(s.data.qvel[a['dof']]))),
                command_speed_rad_s=float(np.max(np.abs(a['velocity']))),
                accel_rad_s2=accelerations[side], torque_saturated=bool(saturated),
                clearance_m=gap, joint_outside=bool(np.any(
                    (s.data.qpos[a['q']] < a['limits'][:,0]) |
                    (s.data.qpos[a['q']] > a['limits'][:,1])))))
    # Explicitly exercise release: no stale motion remains queued.
    p['sequence'] += 1; p['sample_time_s'] += 1/60
    for c in p['controllers'].values():c['grip'] = False
    s.accept(p, float(times[-1]+1/60))
    assert all(not a['engaged'] and np.max(np.abs(a['velocity'])) == 0
               for a in s.arms.values())
    errors = [r['error_mm'] for r in rows]
    stats = dict(error_p50_mm=float(np.median(errors)), error_p95_mm=float(np.percentile(errors,95)),
        max_command_error_rad=max(r['command_error_rad'] for r in rows),
        max_actual_speed_rad_s=max(r['speed_rad_s'] for r in rows),
        max_command_speed_rad_s=max(r['command_speed_rad_s'] for r in rows),
        max_command_accel_rad_s2=max(r['accel_rad_s2'] for r in rows),
        torque_saturated_steps=sum(r['torque_saturated'] for r in rows),
        joint_outside_steps=sum(r['joint_outside'] for r in rows),
        max_joint_penetration_rad=max(r['joint_penetration_rad'] for r in rows),
        max_command_penetration_rad=max(r['command_penetration_rad'] for r in rows),
        ik_error_p95_mm=float(np.percentile([r['ik_error_mm'] for r in rows],95)),
        clipped_percent=100*float(np.mean([r['clipped'] for r in rows])),
        min_clearance_mm=1000*min(r['clearance_m'] for r in rows if r['clearance_m'] is not None),
        release_passed=True)
    return stats, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--log', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--profiles', nargs='+', help='Restrict to named profiles')
    args = parser.parse_args(); args.out.mkdir(parents=True, exist_ok=True)
    meta, recorded = read_run(args.log)
    base = meta['config']
    profiles = {'baseline': copy.deepcopy(base)}
    for name, speed, accel, tau in [('response_25',.25,.6,.04),
            ('response_35',.35,.8,.03), ('response_45',.45,1.,.025),
            ('response_50',.5,1.,.025)]:
        c = copy.deepcopy(base)
        c.update(target_speed_rad_s=speed, target_accel_rad_s2=accel,
                 max_translation_m=.2, target_filter_tau_s=tau)
        if name == 'response_35':
            c['joint_limit_braking_margin_rad'] = .015
        profiles[name] = c
    result = dict(source=str(args.log.resolve()), hardware_commands=False,
        model_limits='Ideal empty-arm torque servo; no friction, CAN or external metrology.',
        profiles={})
    for name, c in profiles.items():
        if args.profiles and name not in args.profiles:
            continue
        summary = {'config':c, 'cases':{}}
        cases = [('recorded',dict(recorded=recorded))] + [
            (pattern,dict(pattern=pattern)) for pattern in ('yaw','lift','reach','diagonal')]
        if name in ('baseline','response_35'):
            cases += [('yaw_delay_2frames',dict(pattern='yaw',delay_frames=2)),
                      ('diagonal_delay_2frames',dict(pattern='diagonal',delay_frames=2))]
        for case, kwargs in cases:
            stats, rows = run(c, **kwargs)
            summary['cases'][case] = stats
            (args.out/f'{name}_{case}.json').write_text(json.dumps(rows,allow_nan=False))
            print(name, case, json.dumps(stats), flush=True)
        result['profiles'][name] = summary
        (args.out/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__ == '__main__':
    main()
