#!/usr/bin/env python3
"""由“重力补偿下双臂依次示教”的采样日志生成同步路径（schema 2）。

示教方向即前进方向：初始姿态 -> 抓取姿态，一次只拖一只臂。本工具：
  * 找到重力补偿后首次双臂静止的时刻，之后每只臂自己的运动窗口 [首次动, 最后动]；
  * 每只臂：去掉静止段、去手抖（高斯平滑，端点精确）、按最大关节范数弧长 1° 等距重采样；
  * 夹爪事件：按该侧夹爪示教端点中点判定开/合，翻转（去抖 0.5 s）发生时手臂所处的路径位置
    记为弧长占比 u（夹爪是“走到那里才开/合”，不是一出发就开）。
执行时两臂按各自路径的弧长占比 u 同步前进，到事件 u 处两臂一起停下，等该夹爪到位再继续。

用法: build_sync_route.py <vr_real采样日志> <name> [--grippers JSON] [--from-mode gravity]
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_route import arclength, smooth_path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SIDES = ('left', 'right')
MOVE_DEG, QUIET_S = 1.0, 1.5


def load(log):
    rows = []
    for line in open(log):
        if '"kind": "sample"' not in line:
            continue
        r = json.loads(line)
        if r.get('arms'):
            rows.append(r)
    T = np.array([r['monotonic_s'] for r in rows])
    Q = {s: np.array([[r['arms'][s][str(j)]['q_rad'] for j in range(1, 8)] for r in rows]) for s in SIDES}
    G = {s: np.array([r['arms'][s]['8']['angle_rad'] for r in rows]) for s in SIDES}
    lift = np.array([r['lift']['angle_rad'] if r.get('lift') else np.nan for r in rows])
    return rows, T - T[0], Q, G, lift


def moving(Q, T, k):
    """Per-sample: max joint change over the previous 0.5 s (deg)."""
    out = np.zeros(len(T))
    for i in range(len(T)):
        j = np.searchsorted(T, T[i] - .5)
        out[i] = np.degrees(np.abs(Q[i] - Q[j]).max())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('log'); ap.add_argument('name')
    ap.add_argument('--grippers', default=str(ROOT / 'config/vr_grippers_20261118.json'))
    ap.add_argument('--from-mode', default='gravity')
    ap.add_argument('--out', default=None)
    ap.add_argument('--t0', type=float, default=None, help='示教开始时刻（日志秒），覆盖自动判定')
    a = ap.parse_args()
    rows, T, Q, G, LR = load(a.log)
    cal = json.load(open(a.grippers))
    modes = np.array([r['mode'] for r in rows])
    hit = np.where(modes == a.from_mode)[0]
    if not len(hit):
        sys.exit(f'日志里没有 {a.from_mode} 模式')
    # start of the LAST contiguous stretch in that mode
    g0 = int(hit[-1])
    while g0 > 0 and modes[g0 - 1] == a.from_mode:
        g0 -= 1
    if a.t0 is not None:
        g0 = int(np.searchsorted(T, a.t0))
    speed = {s: moving(Q[s], T, s) for s in SIDES}
    quiet = np.array([all(speed[s][i] < .3 for s in SIDES) for i in range(len(T))])
    # first moment (after gravity began) with both arms quiet for QUIET_S: the taught initial pose
    i_settle = None
    for i in range(g0, len(T)):
        if quiet[i] and T[i] - T[g0] > 0 and (T[i:i + 1][0] - QUIET_S >= T[g0]):
            j = np.searchsorted(T, T[i] - QUIET_S)
            if quiet[j:i + 1].all():
                i_settle = i; break
    if i_settle is None:
        sys.exit('没找到重力补偿后的静止初始姿态')
    win = {}
    for s in SIDES:
        mv = np.where(speed[s][i_settle:] > MOVE_DEG * .5)[0] + i_settle
        if not len(mv):
            sys.exit(f'{s} 臂没有示教运动')
        clusters, cur = [], [mv[0]]
        for i in mv[1:]:
            if T[i] - T[cur[-1]] > 8.:
                clusters.append(cur); cur = [i]
            else:
                cur.append(i)
        clusters.append(cur)
        best = max(clusters, key=lambda c: np.degrees(np.abs(np.diff(Q[s][c[0]:c[-1] + 1], axis=0)).max(axis=1).sum()))
        win[s] = (max(i_settle, best[0] - 15), min(len(T) - 1, best[-1] + 15))
    # the other arm must be (nearly) still during each arm's window
    for s in SIDES:
        o = [x for x in SIDES if x != s][0]
        i0, i1 = win[s]
        dev = np.degrees(np.abs(Q[o][i0:i1] - Q[o][i0]).max())
        print(f'{s} 窗口 {T[i0]:.1f}-{T[i1]:.1f}s，期间 {o} 臂最大偏移 {dev:.2f}°')
    paths, events, grips0, grips1 = {}, {}, {}, {}
    for s in SIDES:
        i0, i1 = win[s]
        P = smooth_path(Q[s][i0:i1 + 1])
        S = arclength(P)
        op, cl = cal['arms'][s]['open_rad'], cal['arms'][s]['closed_rad']
        state = (np.abs(G[s][i0:i1 + 1] - op) < np.abs(G[s][i0:i1 + 1] - cl)).astype(int)
        flips = [i for i in range(1, len(state)) if state[i] != state[i - 1] and (state[i:i + 30] == state[i]).all()]
        ev = []
        for i in flips:
            q_e = Q[s][i0 + i]
            k = int(np.argmin(np.abs(P - q_e).max(axis=1)))
            ev.append({'u': float(S[k] / S[-1]), 'goal': int(state[i]), 'taught_s': float(T[i0 + i])})
        paths[s] = P.tolist(); events[s] = ev
        grips0[s] = int(state[0]); grips1[s] = int(state[-1])
        print(f'{s}: {len(P)} 点, 弧长 {math.degrees(S[-1]):.1f}°, 夹爪 起始{"开" if state[0] else "合"} 事件 '
              f'{[(round(e["u"], 3), "开" if e["goal"] else "合") for e in ev]} 终态{"开" if state[-1] else "合"}')
        print('   起点', np.round(np.degrees(P[0]), 1).tolist(), '终点', np.round(np.degrees(P[-1]), 1).tolist())
    lift = float(np.nanmedian(LR[i_settle:max(w[1] for w in win.values())]))
    span = float(np.nanmax(LR[i_settle:max(w[1] for w in win.values())]) - np.nanmin(LR[i_settle:max(w[1] for w in win.values())]))
    print('升降 raw 角 %.3f rad (示教期间跨度 %.3f)' % (lift, span))
    out = Path(a.out) if a.out else ROOT / 'config' / 'routes' / f'{a.name}.json'
    out.write_text(json.dumps({
        'schema': 2, 'sync': True, 'name': a.name, 'direction': 'initial_to_grasp', 'source_log': Path(a.log).name,
        'note': '重力补偿下依次示教（先右后左）；两臂按弧长占比 u 同步前进，夹爪在示教时发生开合的位置处开合。',
        'lift_raw_angle_rad_at_teach': lift, 'lift_tolerance_rad': 0.5,
        'start_grip': grips0, 'end_grip': grips1, 'grip_legend': '1=张开 0=闭合',
        'paths': paths, 'events': events, 'end_mode': 'gravity'}, indent=1))
    print('wrote', out)


if __name__ == '__main__':
    main()
