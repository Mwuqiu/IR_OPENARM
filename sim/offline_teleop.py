#!/usr/bin/env python3
"""Deterministic teleop recording/replay and tracking benchmark; no device IO.

Input JSONL: {"receive_s": elapsed seconds, "packet": canonical input or null}.
Source sample_time_s and sequence remain intact; receive_s is the replay clock.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import mujoco
import numpy as np
from ir_openarm.vr_core import DualArmVR, SIM_DIR, rotation_vector
from vr_dual import tick
from ir_openarm.simulation_factory import create_sim


class ReplayBridge:
    def __init__(self):
        self.frames = []
        self.telemetry = {}

    def drain(self):
        frames, self.frames = self.frames, []
        return frames

    def status(self, value):
        self.telemetry = value


def canonical(sequence, source_time, grip, displacement=None, quaternion=None, side='left'):
    basis = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]])
    offset = np.zeros(3) if displacement is None else basis.T @ np.asarray(displacement)
    controls = {}
    for hand in ('left', 'right'):
        controls[hand] = {'position': (np.array([0., 1.2, -.4]) + (offset if hand == side else 0)).tolist(),
            'quaternion': quaternion if quaternion is not None and hand == side else [0., 0., 0., 1.],
            'grip': grip if hand == side else False, 'trigger': 0., 'tracking_valid': True}
    return {'session': 'offline', 'sequence': sequence, 'sample_time_s': source_time,
        'reference_epoch': 0, 'controllers': controls,
        'head': {'position': [0., 1.6, 0.], 'quaternion': [0., 0., 0., 1.]}}


def scenario(kind, side, duration=5., hz=60):
    records = []
    for n in range(int(duration*hz)+1):
        t = n/hz
        u = float(np.clip((t-.5)/1.5, 0., 1.))
        smooth = 10*u**3-15*u**4+6*u**5
        displacement = np.zeros(3)
        quat = None
        if kind.startswith('translate_'):
            axis, sign = kind.split('_')[1:]
            displacement['xyz'.index(axis)] = .02*smooth*(1 if sign == 'plus' else -1)
        elif kind == 'circle':
            angle = 2*math.pi*float(np.clip((t-.5)/3., 0., 1.))
            displacement = [.015*math.sin(angle), .015*(1-math.cos(angle)), 0.]
        elif kind.startswith('rotate_'):
            axis = 'xyz'.index(kind[-1])
            vector = np.eye(3)[axis]*math.sin(math.radians(10)*smooth/2)
            quat = [*vector, math.cos(math.radians(10)*smooth/2)]
        else:
            raise ValueError('unknown scenario')
        records.append({'receive_s': t, 'packet': canonical(n, t, n >= 1, displacement, quat, side)})
    return records


def load_records(path):
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if records and records[0].get('kind') == 'meta':
        records = records[1:]
    previous = -math.inf
    for row in records:
        t = row.get('receive_s')
        if type(t) not in (float, int) or not math.isfinite(t) or t < 0 or t < previous:
            raise ValueError('receive_s must be finite, nonnegative and ordered')
        if row.get('packet') is not None and not isinstance(row['packet'], dict):
            raise ValueError('packet must be an object or null')
        previous = t
    if not records:
        raise ValueError('empty recording')
    return records


def replay(records, config, trace_path, duration=None, initial_state=None):
    sim = create_sim(config, config_overrides=initial_state['config'] if initial_state else None)
    if initial_state:
        for key, value in [('qpos', initial_state['initial_qpos']), ('qvel', initial_state['initial_qvel'])]:
            values = np.asarray(value, dtype=float)
            field = getattr(sim.data, key)
            if values.shape != field.shape or not np.isfinite(values).all():
                raise ValueError('invalid recorded initial state')
            field[:] = values
        sim.data.time = float(initial_state['initial_physics_s'])
        mujoco.mj_forward(sim.model, sim.data)
        sim.release()
        heading = initial_state.get('initial_heading')
        if sim.heading_calibration is not None and heading:
            basis = np.asarray(heading['basis'], dtype=float)
            if (basis.shape != (3, 3) or not np.isfinite(basis).all()
                    or not np.allclose(basis@basis.T, np.eye(3), atol=1e-6)
                    or not np.isclose(np.linalg.det(basis), 1.)):
                raise ValueError('invalid recorded heading')
            sim.heading_calibration.key = tuple(heading['key'])
            sim.heading_calibration.basis = basis.copy()
            sim.fixed_basis = basis.copy()
            sim.mode = initial_state.get('initial_mode', 'vr')
        if hasattr(sim, 'preview_targets'):
            sim.mode = initial_state.get('initial_mode', 'hold')
            sim.reset_targets()
            if heading:
                sim.hand_key = tuple(heading['key'])
            targets = initial_state.get('initial_preview_targets')
            if targets:
                sim.preview_targets = {s: tuple(np.asarray(v, dtype=float) for v in target) for s, target in targets.items()}
    bridge = ReplayBridge()
    duration = records[-1]['receive_s']+.5 if duration is None else duration
    hz = sim.config['control_hz']
    metrics = {s: {'ik_mm': [], 'filtered_mm': [], 'intent_mm': [], 'rotation_deg': [],
                   'steady_mm': [], 'steady_rotation_deg': [], 'joint_error_deg': []} for s in sim.arms}
    runtimes = []
    cursor = 0
    remainder = 0.
    with trace_path.open('w') as out:
        for n in range(int(duration*hz)+1):
            t = n/hz
            while cursor < len(records) and records[cursor]['receive_s'] <= t+1e-10:
                record = records[cursor]
                bridge.frames.append((record['packet'], record['receive_s']))
                cursor += 1
            started = time.perf_counter()
            tick(sim, bridge, t, 1/hz)
            remainder += 1/hz
            steps = int((remainder+1e-12)/sim.model.opt.timestep)
            sim.step(steps)
            remainder -= steps*sim.model.opt.timestep
            # mj_step may leave Cartesian fields at the preceding integration state.
            mujoco.mj_forward(sim.model, sim.data)
            runtimes.append((time.perf_counter()-started)*1000)
            trace = sim.trace()
            out.write(json.dumps({'receive_s': t, 'physics_s': sim.data.time, 'mode': sim.mode,
                                  'tracking': trace}, allow_nan=False)+'\n')
            for side, row in trace.items():
                if not row['engaged']:
                    continue
                actual = np.array(row['actual_tcp']['position_m'])
                actual_r = np.array(row['actual_tcp']['rotation'])
                filtered = row['filtered_target']
                error = float(np.linalg.norm(np.array(filtered['position_m'])-actual)*1000)
                angle = math.degrees(np.linalg.norm(rotation_vector(np.array(filtered['rotation'])@actual_r.T)))
                m = metrics[side]
                m['ik_mm'].append(row['diagnostics'].get('ik_error_m', 0)*1000)
                m['filtered_mm'].append(error)
                m['intent_mm'].append(float(np.linalg.norm(np.array(row['intent']['position_m'])-actual)*1000))
                m['rotation_deg'].append(angle)
                m['joint_error_deg'].append(float(np.max(np.abs(np.array(row['command_q_rad'])-row['actual_q_rad']))*180/math.pi))
                if t >= duration-1:
                    m['steady_mm'].append(error)
                    m['steady_rotation_deg'].append(angle)
    def summary(values):
        return None if not values else {'p50': float(np.percentile(values, 50)),
            'p95': float(np.percentile(values, 95)), 'max': float(max(values)), 'count': len(values)}
    return {'arms': {s: {k: summary(v) for k, v in m.items()} for s, m in metrics.items()},
            'preview': sim.status().get('preview'),
            'continuous': sim.status().get('continuous'),
            'compute_cycle_ms': summary(runtimes), 'dropped_input': sim.dropped_input,
            'mode_at_end': sim.mode, 'physics_s': sim.data.time}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=SIM_DIR/'vr_neck_config.json')
    parser.add_argument('--input', type=Path, help='canonical input JSONL; omit to run synthetic benchmark')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    report = {'simulation_only': True, 'external_tcp_accuracy_verified': False,
              'mujoco': mujoco.__version__, 'config': str(args.config.resolve()),
              'config_sha256': hashlib.sha256(args.config.read_bytes()).hexdigest(), 'cases': {}}
    if args.input:
        records = load_records(args.input)
        first = json.loads(args.input.read_text().splitlines()[0])
        initial = first if first.get('kind') == 'meta' else None
        report['input_sha256'] = hashlib.sha256(args.input.read_bytes()).hexdigest()
        if initial:
            report['effective_config'] = initial['config']
            report['effective_config_sha256'] = hashlib.sha256(
                json.dumps(initial['config'], sort_keys=True).encode()).hexdigest()
        report['cases']['replay'] = replay(records, args.config, args.out/'replay_trace.jsonl', initial_state=initial)
    else:
        for side in ('left', 'right'):
            for kind in [f'translate_{axis}_{sign}' for axis in 'xyz' for sign in ('plus', 'minus')]+['circle', 'rotate_x', 'rotate_y', 'rotate_z']:
                key = side+'_'+kind
                records = scenario(kind, side)
                (args.out/(key+'_input.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in records))
                report['cases'][key] = replay(records, args.config, args.out/(key+'_trace.jsonl'), 5.)
                print(key, json.dumps(report['cases'][key]['arms'][side]['steady_mm']), flush=True)
    (args.out/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(args.out.resolve()/'report.json')


if __name__ == '__main__':
    main()
