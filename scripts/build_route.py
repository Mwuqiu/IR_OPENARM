#!/usr/bin/env python3
"""由示教采集日志生成关节空间路径文件（初始姿态 -> 抓取姿态，前进方向）。

用法: build_route.py <vr_real采样日志> <name> --phase side:t0:t1 [--phase ...]
phase 按“退回（抓取->初始）”的时间顺序给出；本工具把它们整体倒放成前进方向
（顺序也倒过来：退回先左后右 -> 前进先右后左），保持你走过并验证过的状态序列。
每个 phase 内：去掉首尾静止、高斯平滑去手抖、按最大关节范数弧长 1° 等距重采样。
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parents[1]
STEP = math.radians(1.)
SIGMA = math.radians(2.)


def load(log):
    T, Q, G, LR = [], {'left': [], 'right': []}, {'left': [], 'right': []}, []
    for line in open(log):
        if '"kind": "sample"' not in line:
            continue
        r = json.loads(line)
        if not r.get('arms'):
            continue
        T.append(r['monotonic_s'])
        LR.append(r['lift']['angle_rad'] if r.get('lift') else float('nan'))
        for s in Q:
            Q[s].append([r['arms'][s][str(j)]['q_rad'] for j in range(1, 8)])
            G[s].append(r['arms'][s]['8']['angle_rad'] if '8' in r['arms'][s] else float('nan'))
    T = np.array(T)
    return T - T[0], {s: np.array(v) for s, v in Q.items()}, {s: np.array(v) for s, v in G.items()}, np.array(LR)


def grip_state(G, cal, side, i0, i1):
    """1 = open, 0 = closed, per sample, by the taught midpoint of that side's gripper."""
    op, cl = cal['arms'][side]['open_rad'], cal['arms'][side]['closed_rad']
    return (np.abs(G[side][i0:i1] - op) < np.abs(G[side][i0:i1] - cl)).astype(int)


def arclength(P):
    return np.concatenate([[0.], np.cumsum(np.abs(np.diff(P, axis=0)).max(axis=1))])


def resample(P):
    s = arclength(P)
    keep = np.concatenate([[True], np.diff(s) > 1e-6])
    P, s = P[keep], s[keep]
    grid = np.arange(0., s[-1], STEP)
    grid = np.append(grid, s[-1])
    return np.stack([np.interp(grid, s, P[:, j]) for j in range(7)], axis=1)


def smooth_path(P):
    P = resample(P)
    sig = SIGMA / STEP
    out = gaussian_filter1d(P, sig, axis=0, mode='nearest')
    out[0], out[-1] = P[0], P[-1]          # endpoints are the taught poses, exactly
    return resample(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('log'); ap.add_argument('name')
    ap.add_argument('--phase', action='append', required=True, help='side:t0:t1 (退回方向的时间窗, 秒)')
    ap.add_argument('--grippers', default=str(ROOT / 'config/vr_grippers_20261116.json'))
    ap.add_argument('--ranges-left', default=str(ROOT / 'config/joint_ranges.json'))
    ap.add_argument('--ranges-right', default=str(ROOT / 'config/joint_ranges_right.json'))
    a = ap.parse_args()
    T, Q, G, LR = load(a.log)
    cal = json.load(open(a.grippers))
    phases = []
    first_t = min(float(x.split(':')[1]) for x in a.phase)
    last_t = max(float(x.split(':')[2]) for x in a.phase)
    state_at = lambda t, side: int(grip_state(G, cal, side, np.searchsorted(T, t), np.searchsorted(T, t) + 1)[0])
    for spec in a.phase:
        side, t0, t1 = spec.split(':')
        t0, t1 = float(t0), float(t1)
        i0, i1 = np.searchsorted(T, t0), np.searchsorted(T, t1)
        gs = {sd: grip_state(G, cal, sd, i0, i1) for sd in ('left', 'right')}
        # split this arm's window where ITS gripper changes state (arm pauses there)
        change = [i for i in range(1, len(gs[side])) if gs[side][i] != gs[side][i - 1]]
        # debounce: ignore flips that revert within 0.5 s
        cuts = [i0] + [i0 + i for i in change if (gs[side][i:i + 30] == gs[side][i]).all()] + [i1]
        for k in range(len(cuts) - 1):
            a0, a1 = cuts[k], cuts[k + 1]
            if T[a1 - 1] - T[a0] < .3 and len(cuts) > 2:
                continue
            P = smooth_path(Q[side][a0:a1])
            grip = {sd: int(np.round(np.median(grip_state(G, cal, sd, a0, a1)))) for sd in ('left', 'right')}
            phases.append({'side': side, 'q_rad': P[::-1].tolist(), 'grip': grip,   # reversed: initial -> grasp
                           'source_window_s': [float(T[a0]), float(T[a1 - 1])]})
    phases.reverse()                                               # right first, then left; sub-phases reversed too
    start_grip = {sd: state_at(last_t + 2, sd) for sd in ('left', 'right')}   # state at the retreat's end = forward start
    end_grip = {sd: state_at(first_t - 1, sd) for sd in ('left', 'right')}    # state before the retreat = forward end
    # taught-range report
    problems = []
    for side, f in (('left', a.ranges_left), ('right', a.ranges_right)):
        rng = json.load(open(f))['joints']
        for ph in phases:
            if ph['side'] != side:
                continue
            P = np.array(ph['q_rad'])
            for j in range(7):
                lo, hi = rng[str(j + 1)]['min_rad'], rng[str(j + 1)]['max_rad']
                if P[:, j].min() < lo - 1e-3 or P[:, j].max() > hi + 1e-3:
                    problems.append(f'{side} J{j+1}: path {math.degrees(P[:,j].min()):.1f}..{math.degrees(P[:,j].max()):.1f} deg '
                                    f'vs taught {math.degrees(lo):.1f}..{math.degrees(hi):.1f}')
    w0 = np.searchsorted(T, min(float(x.split(':')[1]) for x in a.phase))
    w1 = np.searchsorted(T, max(float(x.split(':')[2]) for x in a.phase))
    lift_raw = float(np.nanmedian(LR[w0:w1])) if np.isfinite(LR[w0:w1]).any() else None
    lift_span = float(np.nanmax(LR[w0:w1]) - np.nanmin(LR[w0:w1])) if lift_raw is not None else None
    print('lift raw angle during the demonstration: %s (span %s rad)' % (lift_raw, lift_span))
    out = ROOT / 'config' / 'routes' / f'{a.name}.json'
    out.write_text(json.dumps({'schema': 1, 'name': a.name, 'direction': 'initial_to_grasp',
        'source_log': Path(a.log).name, 'step_rad': STEP, 'smoothing_sigma_rad': SIGMA,
        'note': '示教路径：前进方向=初始姿态->抓取姿态；各 phase 依次执行（另一臂保持）。升降高度须与示教时一致。',
        'lift_raw_angle_rad_at_teach': lift_raw, 'lift_tolerance_rad': 0.5,
        'start_grip': start_grip, 'end_grip': end_grip, 'grip_legend': '1=张开 0=闭合（夹爪示教端点中点判定）',
        'phases': phases}, indent=1))
    for ph in phases:
        P = np.array(ph['q_rad'])
        print(f"{ph['side']:5s} grip={ph['grip']} {len(P):4d} points, arclength {math.degrees(arclength(P)[-1]):6.1f} deg, "
              f"start {np.round(np.degrees(P[0]),1)} end {np.round(np.degrees(P[-1]),1)}")
    print('start_grip', start_grip, 'end_grip', end_grip)
    print('taught-range violations:', problems or 'none')
    print('wrote', out)


if __name__ == '__main__':
    sys.exit(main())
