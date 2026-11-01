#!/usr/bin/env python3
"""官方双臂模型上的左臂波浪运动 + 目标轨迹可视化（纯仿真，不碰真机）。

左臂跑 wave/circle 轨迹（重力补偿 + PD），右臂重力补偿悬停保持不动。
可视化：黄线=目标末端轨迹，绿球=当前目标点，红球=左臂实际末端（贴着=跟得好）。

必须用 mjpython：
  .venv-sim/bin/mjpython sim/viewer_dual.py --mode wave
"""
import argparse
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mujoco
import mujoco.viewer
import numpy as np

SIM_DIR = Path(__file__).resolve().parent
MODEL = SIM_DIR / 'openarm_v2_dual.xml'
SIDE = 'left'
ARM = tuple(range(1, 8))

# 有重力补偿后的温和增益
KP = {1: 60, 2: 70, 3: 55, 4: 45, 5: 12, 6: 12, 7: 12}
KD = {1: 3, 2: 3.5, 3: 2.5, 4: 2, 5: 0.7, 6: 0.6, 7: 0.5}
HOME = {1: 0.0, 2: 0.4, 3: 0.0, 4: 0.9, 5: 0.0, 6: 0.0, 7: 0.0}


def wave_terms(mode):
    if mode == 'wave':
        return [(2, math.radians(20), 0.0), (4, math.radians(20), 0.8),
                (6, math.radians(15), 1.6)]
    if mode == 'circle':
        return [(1, math.radians(15), 0.0), (2, math.radians(12), math.pi / 2),
                (4, math.radians(12), 0.0)]
    return []


def targets(mode, t):
    q = dict(HOME)
    w = 2 * math.pi / 6.0
    r = 0.5 * (1 - math.cos(math.pi * min(t, 2.0) / 2.0)) if t < 2.0 else 1.0
    for mid, amp, ph in wave_terms(mode):
        q[mid] = HOME[mid] + amp * r * math.sin(w * t)
    return q


def add_sphere(scn, pos, radius, rgba):
    if scn.ngeom >= scn.maxgeom:
        return
    mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                        [radius, 0, 0], list(pos), np.eye(3).flatten(), list(rgba))
    scn.ngeom += 1


def add_line(scn, a, b, width, rgba):
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, [0, 0, 0], [0, 0, 0],
                        np.eye(3).flatten(), list(rgba))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, width, list(a), list(b))
    scn.ngeom += 1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode', choices=['wave', 'circle', 'hold'], default='wave')
    args = ap.parse_args()

    m = mujoco.MjModel.from_xml_path(str(MODEL))
    d = mujoco.MjData(m)

    def jadr(i):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f'openarm_{SIDE}_joint{i}')
        return m.jnt_qposadr[jid], m.jnt_dofadr[jid]

    def act(i):
        return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f'openarm_{SIDE}_joint{i}_mot')

    left_q = {i: jadr(i)[0] for i in ARM}
    left_dof = {i: jadr(i)[1] for i in ARM}
    left_act = {i: act(i) for i in ARM}
    # 右臂所有关节（含夹爪）：保持 0 位
    other_joints = []
    for jn in range(m.njnt):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
        if name and f'openarm_{SIDE}_joint' not in name:
            aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, name + '_mot')
            if aid >= 0:
                other_joints.append((m.jnt_qposadr[jn], m.jnt_dofadr[jn], aid))
    ee = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f'openarm_{SIDE}_ee_base_link')

    # 各轴限位（左右臂镜像，范围方向不同），HOME 与目标都要落在其内
    rng = {}
    for i in ARM:
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f'openarm_{SIDE}_joint{i}')
        rng[i] = (float(m.jnt_range[jid][0]), float(m.jnt_range[jid][1]))

    def clamp(i, q):
        lo, hi = rng[i]
        margin = 0.05 * (hi - lo)
        return min(max(q, lo + margin), hi - margin)

    # HOME：取各轴限位中点偏内，保证在范围内
    home = {i: clamp(i, (rng[i][0] + rng[i][1]) / 2) for i in ARM}

    def traj(mode, t):
        q = dict(home)
        w = 2 * math.pi / 6.0
        r = 0.5 * (1 - math.cos(math.pi * min(t, 2.0) / 2.0)) if t < 2.0 else 1.0
        for mid, amp, ph in wave_terms(mode):
            q[mid] = clamp(mid, home[mid] + amp * r * math.sin(w * t))
        return q

    for i in ARM:
        d.qpos[left_q[i]] = home[i]
    mujoco.mj_forward(m, d)

    full_path = []
    if args.mode != 'hold':
        tmp = mujoco.MjData(m)
        for tt in [2.0 + k * 6.0 / 120 for k in range(121)]:
            for i in ARM:
                tmp.qpos[left_q[i]] = traj(args.mode, tt)[i]
            mujoco.mj_kinematics(m, tmp)
            full_path.append(tmp.xpos[ee].copy())

    dt = m.opt.timestep
    with mujoco.viewer.launch_passive(m, d) as viewer:
        viewer.cam.distance = 1.9
        viewer.cam.azimuth = 50
        viewer.cam.elevation = -12
        viewer.cam.lookat[:] = [0.0, 0.1, 0.6]
        print(f'双臂模型·左臂 {args.mode}。黄线=目标轨迹 绿球=目标点 红球=实际末端。关窗退出。')
        step = 0
        while viewer.is_running():
            loop = time.time()
            for _ in range(int(1 / 60 / dt)):
                t = step * dt
                mujoco.mj_forward(m, d)       # 更新 qfrc_bias
                bias = d.qfrc_bias
                tg = traj(args.mode, t)
                for i in ARM:
                    q = d.qpos[left_q[i]]
                    dq = d.qvel[left_dof[i]]
                    d.ctrl[left_act[i]] = KP[i] * (tg[i] - q) + KD[i] * (0 - dq) + bias[left_dof[i]]
                for qa, da, aid in other_joints:   # 右臂保持 0 + 重力补偿
                    d.ctrl[aid] = KP[4] * (0 - d.qpos[qa]) + KD[4] * (0 - d.qvel[da]) + bias[da]
                mujoco.mj_step(m, d)
                step += 1
            # 可视化
            scn = viewer.user_scn
            scn.ngeom = 0
            for a, b in zip(full_path[:-1], full_path[1:]):
                add_line(scn, a, b, 0.005, (1.0, 0.85, 0.1, 0.85))
            if full_path:
                # 当前目标点
                tmp = mujoco.MjData(m)
                for i in ARM:
                    tmp.qpos[left_q[i]] = traj(args.mode, step * dt)[i]
                mujoco.mj_kinematics(m, tmp)
                add_sphere(scn, tmp.xpos[ee], 0.032, (0.1, 0.9, 0.3, 0.5))
            add_sphere(scn, d.xpos[ee], 0.02, (0.9, 0.2, 0.2, 1.0))
            viewer.sync()
            time.sleep(max(0, 1 / 60 - (time.time() - loop)))


if __name__ == '__main__':
    main()
