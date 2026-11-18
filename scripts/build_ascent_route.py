#!/usr/bin/env python3
"""从本次往返示教日志生成「仅上升」同步路径，并把 J7 对齐到机械限位。

要求（用户 2026-11-18）：
  1) 只要上升段（初始 -> 抓取），丢弃下降段。
  2) J7 驱入机械限位承力，右臂参考左臂、同步到位（示教时右臂慢约 2 s）。

做法：取重力补偿段里 t_lo..t_hi 的上升窗口；每臂按最大关节范数弧长 1° 重采样、
高斯去手抖、端点精确。J7：示教末端已在限位附近，这里把每臂 J7 末值夹到该臂
joint_ranges 的限位（±留 0 余量，顶死），并把 J7 轨迹重参数化，使两臂 J7 以相同
的“到限位进度”推进（右臂不再慢一步）。夹爪事件按该侧示教中点判定、按弧长占比记录。
"""
import json, math, sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parents[1]
SIDES = ('left', 'right')
STEP = math.radians(1.); SIGMA = math.radians(2.)
LOG = sys.argv[1]
T_LO, T_HI = float(sys.argv[2]), float(sys.argv[3])     # ascent window, gravity-relative seconds
NAME = sys.argv[4] if len(sys.argv) > 4 else 'rack_side_up_20261118'

rng = {'left': json.load(open(ROOT/'config/joint_ranges.json'))['joints'],
       'right': json.load(open(ROOT/'config/joint_ranges_right.json'))['joints']}
cal = json.load(open(ROOT/'config/vr_grippers_20261118.json'))

S = [json.loads(l) for l in open(LOG) if '"kind": "sample"' in l]
Tm = np.array([r['monotonic_s'] for r in S])
g0 = next(i for i, r in enumerate(S) if r['mode'] == 'gravity')
T = Tm - Tm[g0]
i0 = int(np.searchsorted(T, T_LO)); i1 = int(np.searchsorted(T, T_HI))
Q = {s: np.array([[r['arms'][s][str(j)]['q_rad'] for j in range(1, 8)] for r in S[i0:i1]]) for s in SIDES}
G = {s: np.array([r['arms'][s]['8']['angle_rad'] for r in S[i0:i1]]) for s in SIDES}

def resample(P):
    d = np.abs(np.diff(P, axis=0)).max(axis=1); s = np.concatenate([[0.], np.cumsum(d)])
    keep = np.concatenate([[True], np.diff(s) > 1e-6]); P, s = P[keep], s[keep]
    grid = np.append(np.arange(0., s[-1], STEP), s[-1])
    return np.stack([np.interp(grid, s, P[:, j]) for j in range(7)], axis=1), grid

def smooth(P):
    P, _ = resample(P); out = gaussian_filter1d(P, SIGMA/STEP, axis=0, mode='nearest')
    out[0], out[-1] = P[0], P[-1]; out, s = resample(out); return out, s

paths = {}; svs = {}
for s in SIDES:
    P, sv = smooth(Q[s]); paths[s] = P; svs[s] = sv

# ---- J7 to the mechanical limit, synchronized ----
# limit per side (drive J7 fully in: the sign the demo approached)
J7LIM = {}
for s in SIDES:
    lo, hi = rng[s]['7']['min_rad'], rng[s]['7']['max_rad']
    J7LIM[s] = hi if abs(paths[s][-1, 6]-hi) < abs(paths[s][-1, 6]-lo) else lo
# progress at which each side's J7 reaches within 2 deg of its limit, as a fraction of arclength
reach_frac = {}
for s in SIDES:
    near = np.where(np.abs(paths[s][:, 6]-J7LIM[s]) < math.radians(2))[0]
    reach_frac[s] = (svs[s][near[0]]/svs[s][-1]) if len(near) else 1.0
# target: both reach the limit at the EARLIER of the two fractions (follow the faster arm = left)
f_sync = min(reach_frac.values())
for s in SIDES:
    u = svs[s]/svs[s][-1]
    # remap J7 so it hits the limit at f_sync instead of reach_frac[s], then clamp to the limit afterwards
    j7 = paths[s][:, 6].copy()
    start = j7[0]
    for k in range(len(u)):
        if u[k] <= f_sync:
            j7[k] = start + (J7LIM[s]-start)*(u[k]/f_sync)
        else:
            j7[k] = J7LIM[s]
    paths[s][:, 6] = j7

# ---- gripper events by arclength fraction ----
def grip_events(s, sv):
    op, cl = cal['arms'][s]['open_rad'], cal['arms'][s]['closed_rad']
    # resample gripper state onto the path grid
    dq = np.abs(np.diff(Q[s], axis=0)).max(axis=1); s0 = np.concatenate([[0.], np.cumsum(dq)])
    keep = np.concatenate([[True], np.diff(s0) > 1e-6]); s0 = s0[keep]; g = G[s][keep]
    gi = np.interp(sv, s0, g)
    state = (np.abs(gi-op) < np.abs(gi-cl)).astype(int)
    flips = [k for k in range(1, len(state)) if state[k] != state[k-1] and (state[k:k+20] == state[k]).all()]
    return int(state[0]), int(state[-1]), [{'u': float(sv[k]/sv[-1]), 'goal': int(state[k])} for k in flips]

ev = {}; g0_ = {}; g1_ = {}
for s in SIDES:
    g0_[s], g1_[s], ev[s] = grip_events(s, svs[s])

lift = float(np.nanmedian([r['lift']['angle_rad'] for r in S[i0:i1] if r.get('lift')]))
route = {'schema': 2, 'sync': True, 'name': NAME, 'direction': 'initial_to_grasp', 'source_log': Path(LOG).name,
         'note': '仅上升段（初始->抓取）；两臂同步前进，J7 驱入机械限位且右臂与左臂同步到位（靠硬限位承力、减少 J7 发热）。',
         'lift_raw_angle_rad_at_teach': lift, 'lift_tolerance_rad': 0.5,
         'start_grip': g0_, 'end_grip': g1_, 'grip_legend': '1=张开 0=闭合',
         'paths': {s: paths[s].tolist() for s in SIDES}, 'events': ev, 'end_mode': 'strong',
         'j7_limit_rad': {s: J7LIM[s] for s in SIDES}, 'j7_sync_frac': f_sync}
out = ROOT/'config/routes'/f'{NAME}.json'
out.write_text(json.dumps(route, indent=1, ensure_ascii=False))
for s in SIDES:
    print(f'{s}: {len(paths[s])} 点  弧长 {math.degrees(svs[s][-1]):.0f}°  J7 起 {math.degrees(paths[s][0,6]):.1f} -> 限位 {math.degrees(J7LIM[s]):.1f}  同步到位进度 {f_sync:.2f}')
    print('   J1 起 %.1f -> 末 %.1f  夹爪 起%s 末%s 事件%s'%(math.degrees(paths[s][0,0]),math.degrees(paths[s][-1,0]),'开'if g0_[s]else'合','开'if g1_[s]else'合',[(round(e['u'],2),'开'if e['goal']else'合')for e in ev[s]]))
print('wrote', out)
