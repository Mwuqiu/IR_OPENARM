#!/usr/bin/env python3
"""把仿真渲染成 3D 骨架动画 GIF（不依赖 OpenGL）。

从仿真逐帧取各连杆世界坐标（data.xpos），用 matplotlib 画 3D 连杆骨架并连成动画。
默认演示：带重力补偿的 MIT 跟踪，joint2/joint4 走正弦，其余关节靠重力补偿保持。
"""
import math
import os
import sys

os.environ.setdefault('MUJOCO_GL', 'disable')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import mujoco
import numpy as np

from sim.sim_bus import SimBus, ARM_IDS

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'openarm_sim.gif')
# 画骨架的 body 链（世界坐标连线）
CHAIN = ['base_link', 'link1', 'link2', 'link3', 'link4', 'link5', 'link6', 'link7']


def body_ids(model):
    return [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in CHAIN]


def run_and_record(fps=30, duration=4.0):
    bus = SimBus()
    m, d = bus.model, bus.data
    ids = body_ids(m)
    home = {i: 0.0 for i in ARM_IDS}
    home[2] = 0.5
    home[4] = 0.8
    bus.set_qpos(home)
    for i in ARM_IDS:
        bus.enable(i)

    kp = {1: 60, 2: 60, 3: 50, 4: 40, 5: 10, 6: 10, 7: 10}
    kd = {1: 3, 2: 3, 3: 2.5, 4: 2, 5: 0.7, 6: 0.6, 7: 0.5}
    dt = m.opt.timestep
    T, amp = 2.0, math.radians(35)
    steps = int(duration / dt)
    sub = max(1, int(1.0 / fps / dt))   # 每多少物理步取一帧

    frames = []
    ee_trail = []
    for s in range(steps):
        t = s * dt
        tau = bus.gravity_torque()
        for i in ARM_IDS:
            target = home[i] + (amp * math.sin(2 * math.pi * t / T) if i in (2, 4) else 0.0)
            bus.control_mit(i, kp[i], kd[i], target, tau=tau[i])
        bus.step()
        if s % sub == 0:
            pts = np.array([d.xpos[b].copy() for b in ids])
            frames.append(pts)
            ee_trail.append(pts[-1].copy())
    for i in ARM_IDS:
        bus.disable(i)
    return frames, np.array(ee_trail)


def make_gif(frames, trail, out=OUT, fps=30):
    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(111, projection='3d')
    allpts = np.concatenate(frames + [trail])
    lo, hi = allpts.min(0) - 0.05, allpts.max(0) + 0.05
    span = (hi - lo).max() / 2
    mid = (hi + lo) / 2

    def draw(k):
        ax.clear()
        pts = frames[k]
        ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], '-o', color='#2b6cb0', lw=3, ms=5)
        ax.scatter(*pts[0], color='k', s=60)             # 基座
        ax.scatter(*pts[-1], color='#e53e3e', s=50)      # 末端
        tr = trail[:k + 1]
        if len(tr) > 1:
            ax.plot(tr[:, 0], tr[:, 1], tr[:, 2], color='#e53e3e', lw=1, alpha=0.5)
        ax.set_xlim(mid[0] - span, mid[0] + span)
        ax.set_ylim(mid[1] - span, mid[1] + span)
        ax.set_zlim(mid[2] - span, mid[2] + span)
        ax.set_box_aspect((1, 1, 1))
        ax.set_title(f'OpenArm v2.0 arm  (gravity comp + MIT tracking)  frame {k+1}/{len(frames)}')
        ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('z')
        ax.view_init(elev=20, azim=-60 + k * 0.3)

    anim = FuncAnimation(fig, draw, frames=len(frames), interval=1000 / fps)
    anim.save(out, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return out


def main():
    print('运行仿真并记录轨迹…')
    frames, trail = run_and_record()
    print(f'记录 {len(frames)} 帧，渲染 GIF…')
    out = make_gif(frames, trail)
    size = os.path.getsize(out) / 1024
    print(f'已生成 {out}（{size:.0f} KB）')


if __name__ == '__main__':
    main()
