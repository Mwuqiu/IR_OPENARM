#!/usr/bin/env python3
"""打开 MuJoCo 交互窗口，实时查看单臂带重力补偿地跑轨迹。

macOS 必须用 mjpython 启动（原生窗口要求）：
    cd /Users/wuqiu/Documents/IR_OpenArm
    .venv-sim/bin/mjpython sim/viewer_demo.py

窗口里可用鼠标自由转视角/缩放，空格暂停，双击选中物体。
机械臂：joint2(肩)、joint4(肘) 走正弦，其余关节靠重力补偿保持；带拖尾显示末端轨迹。
按需改 --mode：wave(摆动) / circle(末端画圆, 简单笛卡尔正弦) / hold(仅重力补偿悬停)。
"""
import argparse
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mujoco
import mujoco.viewer

from sim.sim_bus import SimBus, ARM_IDS

# 大关节(肩/肘)扛整臂重量，kp 适度提高跟得上；过大会在 2ms 步长下震荡发散
KP = {1: 80, 2: 90, 3: 70, 4: 55, 5: 12, 6: 12, 7: 12}
KD = {1: 4, 2: 4.5, 3: 3.5, 4: 3, 5: 0.8, 6: 0.8, 7: 0.6}
# 自然工作姿态：肩微抬、肘弯约 70°，臂向前伸展（弧度）
HOME = {1: 0.4, 2: 0.6, 3: 0.0, 4: 1.2, 5: 0.0, 6: 0.0, 7: 0.0}


def _wave_terms(mode):
    """每个动作的关节正弦项：(motor_id, 幅度rad, 相位rad)。周期统一 6s。"""
    if mode == 'wave':
        return [(2, math.radians(20), 0.0), (4, math.radians(20), 0.8), (6, math.radians(15), 1.6)]
    if mode == 'circle':
        return [(1, math.radians(15), 0.0), (2, math.radians(12), math.pi / 2),
                (4, math.radians(12), 0.0)]
    return []


def targets(mode, t, with_derivatives=False):
    """返回目标关节角（可选同时返回 dq/ddq），供逆动力学前馈使用。

    运动幅度经 2s 平滑渐入（1-cos），避免 t=0 目标突跳造成启动冲击；
    正弦相位从 0 开始，使 t=0 时各关节目标恰为 HOME。
    """
    q = dict(HOME)
    dq = {i: 0.0 for i in ARM_IDS}
    ddq = {i: 0.0 for i in ARM_IDS}
    w = 2 * math.pi / 6.0
    # 渐入窗 r(t): 0→1，含其一阶导，保证 dq 连续
    tr = 2.0
    if t < tr:
        r = 0.5 * (1 - math.cos(math.pi * t / tr))
        rdot = 0.5 * math.pi / tr * math.sin(math.pi * t / tr)
    else:
        r, rdot = 1.0, 0.0
    for mid, amp, ph in _wave_terms(mode):
        s, c = math.sin(w * t), math.cos(w * t)   # 相位从 0 起，t=0 时 sin=0 → 在 HOME
        q[mid] = HOME[mid] + amp * r * s
        dq[mid] = amp * (rdot * s + r * w * c)
        ddq[mid] = amp * (-r * w * w * s + 2 * rdot * w * c)  # 近似（忽略 r 二阶项）
    if with_derivatives:
        return q, dq, ddq
    return q


def _add_sphere(scn, pos, radius, rgba):
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE,
                        [radius, 0, 0], list(pos), [1, 0, 0, 0, 1, 0, 0, 0, 1], list(rgba))
    scn.ngeom += 1


def _add_line(scn, a, b, width, rgba):
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE,
                        [0, 0, 0], [0, 0, 0], [1, 0, 0, 0, 1, 0, 0, 0, 1], list(rgba))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, width, list(a), list(b))
    scn.ngeom += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['wave', 'circle', 'hold'], default='wave')
    parser.add_argument('--gravity-comp', dest='gc', action='store_true', default=True)
    parser.add_argument('--no-gravity-comp', dest='gc', action='store_false',
                        help='关闭重力补偿，观察塌落对比')
    parser.add_argument('--side', choices=['left', 'right'], default='right',
                        help='用左/右臂模型')
    args = parser.parse_args()

    from pathlib import Path
    model_path = Path(__file__).resolve().parent / f'openarm_v2_{args.side}.xml'
    bus = SimBus(model_path=model_path)
    m, d = bus.model, bus.data
    bus.set_qpos(HOME)
    for i in ARM_IDS:
        bus.enable(i)

    grip_act = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, 'gripper_mot')

    dt = m.opt.timestep

    # 预计算一个稳态周期的完整目标末端轨迹（整条“要走的路”，一直显示）
    full_path = []
    if args.mode != 'hold':
        for tt in [2.0 + k * (6.0 / 120) for k in range(121)]:
            full_path.append(bus.ee_position(targets(args.mode, tt)))

    def draw_markers(scn, target_ee):
        """画：完整目标轨迹环(黄) + 当前目标点(绿,半透明) + 实际末端(红)。"""
        scn.ngeom = 0
        # 1) 完整目标轨迹：黄色线环，让你看清臂要追的整条路径
        for a, b in zip(full_path[:-1], full_path[1:]):
            _add_line(scn, a, b, 0.005, (1.0, 0.85, 0.1, 0.85))
        # 2) 当前目标点：半透明绿色大球（此刻要追的点，沿黄线移动）
        _add_sphere(scn, target_ee, 0.032, (0.1, 0.9, 0.3, 0.5))
        # 3) 实际末端：实心红色小球（臂真正到达处；贴着绿球=跟得好）
        _add_sphere(scn, bus.ee_position(), 0.02, (0.9, 0.2, 0.2, 1.0))

    with mujoco.viewer.launch_passive(m, d) as viewer:
        viewer.cam.distance = 2.0
        viewer.cam.azimuth = 50 if args.side == 'left' else 130
        viewer.cam.elevation = -15
        viewer.cam.lookat[:] = [0.1, 0.15 if args.side == 'left' else -0.15, 0.55]

        step = 0
        print(f'窗口已打开，mode={args.mode}，前馈={"逆动力学" if args.gc else "无"}。')
        print('绿球=目标末端位置，黄线=目标轨迹，红球=臂实际末端。关闭窗口退出。')
        while viewer.is_running():
            loop_start = time.time()
            target_ee = None
            for _ in range(int(1 / 60 / dt)):
                t = step * dt
                q, dq, ddq = targets(args.mode, t, with_derivatives=True)
                tau = bus.inverse_dynamics(q, dq, ddq) if args.gc else {i: 0.0 for i in ARM_IDS}
                for i in ARM_IDS:
                    bus.control_mit(i, KP[i], KD[i], q[i], tau=tau[i])
                grip = -0.39 * (1 - math.cos(2 * math.pi * t / 4.0))
                d.ctrl[grip_act] = grip
                bus.step()
                step += 1
            # 本帧的目标末端位置（正运动学）
            target_ee = bus.ee_position(q)
            draw_markers(viewer.user_scn, target_ee)
            viewer.sync()
            time.sleep(max(0, 1 / 60 - (time.time() - loop_start)))


if __name__ == '__main__':
    main()
