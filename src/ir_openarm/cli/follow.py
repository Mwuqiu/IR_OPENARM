#!/usr/bin/env python3
"""轨迹 Follow：真机跟踪一条简单轨迹（重力补偿 + PD + 速度前馈），仿真窗口实时镜像真机。

第一版：单轴 J4（肘）从零位平滑弯到 +30° 再回零；其余 6 轴使能并保持当前位置
（靠重力补偿悬停），把整臂稳住。仿真窗口显示真机实际姿态（镜像）与 J4 目标角。

控制律：control_mit(kp, kd, q_target, dq=目标角速度, tau=重力补偿)。
重力前馈扛重量、PD 管跟踪误差、dq 补动态滞后——都在仿真验证过。

必须用 mjpython（窗口要求）：
  .venv-sim/bin/mjpython follow.py --port /dev/cu.usbmodem00000000050C1 --side left

安全：轨迹幅度经 2s 渐入无冲击；反馈超时/状态异常立即失能；关窗或回车安全失能。
手扶、急停在手再运行。
"""
import argparse
import math
import os
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mujoco
import mujoco.viewer

from ir_openarm.bus import OpenArmBus
from ir_openarm.config import load_config
from ir_openarm.joint_model import JointModel
from ir_openarm.gravity import GravityModel
from ir_openarm.motion import Approach

ARM_IDS = tuple(range(1, 8))
SIM_DIR = Path(__file__).resolve().parent / 'sim'

# 有重力补偿后，kp/kd 只管跟踪，用温和值（远低于单轴无补偿时）
KP = {1: 35, 2: 40, 3: 30, 4: 40, 5: 12, 6: 12, 7: 12}
KD = {1: 1.5, 2: 1.8, 3: 1.2, 4: 1.5, 5: 0.6, 6: 0.6, 7: 0.5}


def read_all(bus):
    out = {}
    for i in ARM_IDS:
        st = bus.status(i, timeout=0.05)
        if st is None:
            return None, i
        out[i] = st
    return out, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', required=True)
    parser.add_argument('--side', choices=['left', 'right'], default='left')
    parser.add_argument('--mode', choices=['single', 'wave', 'hello'], default='single',
                        help='single=单轴弯伸；wave=J2+J4+J6 波浪；hello=举手+腕部左右挥手')
    parser.add_argument('--axis', type=int, default=4, help='single 模式做轨迹的轴，默认 J4')
    parser.add_argument('--amp-deg', type=float, default=30.0, help='single 幅度（单边），默认 30°')
    parser.add_argument('--period', type=float, default=6.0, help='一个来回的周期秒，默认 6s')
    parser.add_argument('--scale', type=float, default=0.8, help='重力补偿比例，用悬停验证过的 0.8')
    parser.add_argument('--start-deg', type=float, default=None,
                        help='轨迹轴的起始关节角(度)；给定则先平滑移动到该角再跑轨迹，不给用当前位置')
    parser.add_argument('--approach-speed', type=float, default=8.0,
                        help='移动到起始位的最大角速度(度/秒)，默认 8')
    parser.add_argument('--rate', type=float, default=100.0)
    args = parser.parse_args()

    model_path = SIM_DIR / 'openarm_v2_dual.xml'
    jname = lambda i: f'openarm_{args.side}_joint{i}'
    if not model_path.exists():
        print(f'缺少 {model_path}，先 .venv-sim/bin/python sim/build_dual.py', file=sys.stderr)
        return 1

    _, inventory = load_config()
    model = JointModel.load(inventory)
    grav = GravityModel(scale=1.0, side=args.side)
    if not grav.available:
        print('重力模型不可用。', file=sys.stderr)
        return 1

    mj_model = mujoco.MjModel.from_xml_path(str(model_path))
    mj_data = mujoco.MjData(mj_model)
    qadr = {i: mj_model.jnt_qposadr[mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, jname(i))]
            for i in ARM_IDS}
    # 从模型读本侧臂的真实关节限位（左臂镜像后的正确范围），用于硬裁剪，防撞限位
    jrng = {}
    for i in ARM_IDS:
        jid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, jname(i))
        jrng[i] = (float(mj_model.jnt_range[jid][0]), float(mj_model.jnt_range[jid][1]))

    def clamp(i, q):
        lo, hi = jrng[i]
        m = 0.05 * (hi - lo)
        return min(max(q, lo + m), hi - m)

    # wave 各轴：(幅度rad, 相位)。中心位在 approach 阶段选在限位内留足摆幅处。
    WAVE = {2: (math.radians(20), 0.0), 4: (math.radians(20), 0.8), 6: (math.radians(15), 1.6)}
    # hello：举手造型（approach 目标）+ 腕部 J6 左右挥
    HELLO_POSE = {2: math.radians(-160), 4: math.radians(90), 3: 0.0, 5: 0.0, 6: 0.0, 7: 0.0}
    HELLO_WAVE = {6: (math.radians(35), 0.0)}

    ax = args.axis
    amp = math.radians(args.amp_deg)
    w = 2 * math.pi / args.period
    period = 1.0 / args.rate
    stop = threading.Event()

    def waiter():
        try:
            input()
        except EOFError:
            pass
        stop.set()

    print(f'Follow：轴 J{ax} 从零位 ±{args.amp_deg}°，周期 {args.period}s，重力补偿 scale={args.scale}。')
    print('确认臂已在安全姿态（尤其 J4>0 一点）、手扶、急停在手。')
    if input('输入 GO 开始（回车取消）：').strip() != 'GO':
        print('已取消。')
        return 2

    try:
        with OpenArmBus(args.port, timeout=0.3, retries=2) as bus:
            for i in ARM_IDS:
                bus.inspect(i)
            pre, bad = read_all(bus)
            if pre is None:
                raise RuntimeError(f'使能前读取失败 ID {bad:#x}')
            if any(pre[i]['state_code'] != 0 for i in ARM_IDS):
                raise RuntimeError('有轴非失能，拒绝使能')
            # 各轴起点（关节角），轨迹与悬停都以此为基准
            start = {i: model.motor_to_joint(i, pre[i]['angle_rad']) for i in ARM_IDS}

            enabled = False
            try:
                for i in ARM_IDS:
                    bus.enable(i)
                enabled = True
                time.sleep(0.05)
                post, _ = read_all(bus)
                if post is None or any(post[i]['state_code'] != 1 for i in ARM_IDS):
                    raise RuntimeError('使能后未全部确认')

                with mujoco.viewer.launch_passive(mj_model, mj_data) as viewer:
                    viewer.cam.distance = 1.8
                    viewer.cam.azimuth = 50 if args.side == 'left' else 130
                    viewer.cam.elevation = -10
                    viewer.cam.lookat[:] = [0.0, 0.0, 0.6]
                    threading.Thread(target=waiter, daemon=True).start()

                    def control_step(targets, dqs):
                        """读反馈→重力补偿→下发→镜像仿真。返回当前关节角。"""
                        data, bad = read_all(bus)
                        if data is None:
                            return None
                        if any(data[i]['state_code'] != 1 for i in ARM_IDS):
                            raise RuntimeError('运行中有轴非使能')
                        q_now = {i: model.motor_to_joint(i, data[i]['angle_rad'])
                                 for i in ARM_IDS}
                        tau = grav.torque(q_now)
                        for i in ARM_IDS:
                            q_motor = model.joint_to_motor(i, targets[i])
                            dq_motor = dqs.get(i, 0.0) / model[i].direction
                            bus.control_mit(i, KP[i], KD[i], q_motor,
                                            dq=dq_motor, tau=args.scale * tau[i])
                            mj_data.qpos[qadr[i]] = q_now[i]
                        mujoco.mj_forward(mj_model, mj_data)
                        viewer.sync()
                        return q_now

                    # 计算主轨迹的"中心起始位"（绝对，在限位内留足摆幅）
                    center = dict(start)
                    active_wave = {}
                    if args.mode == 'wave':
                        active_wave = WAVE
                        desired = {2: math.radians(-15), 4: math.radians(40), 6: 0.0}
                        for i, (a, ph) in WAVE.items():
                            lo, hi = jrng[i]
                            m = 0.05 * (hi - lo)
                            center[i] = min(max(desired[i], lo + m + a), hi - m - a)
                    elif args.mode == 'hello':
                        active_wave = HELLO_WAVE
                        for i, v in HELLO_POSE.items():   # 举手造型（含挥手轴的中心 0）
                            center[i] = clamp(i, v)
                        for i, (a, ph) in HELLO_WAVE.items():  # 确保挥手轴留足摆幅
                            lo, hi = jrng[i]
                            m = 0.05 * (hi - lo)
                            center[i] = min(max(center[i], lo + m + a), hi - m - a)
                    elif args.start_deg is not None:
                        center[ax] = clamp(ax, math.radians(args.start_deg))

                    # 阶段 A：平滑移动到中心起始位
                    if any(abs(center[i] - start[i]) > math.radians(0.5) for i in ARM_IDS):
                        ap = Approach(start, center, max_speed_deg_s=args.approach_speed)
                        tgt_str = ' '.join(f'J{i}={math.degrees(center[i]):.0f}°'
                                           for i in ARM_IDS if abs(center[i]-start[i]) > 0.01)
                        print(f'移动到起始位 {tgt_str}（约 {ap.duration:.1f}s）…', flush=True)
                        ta = time.monotonic()
                        miss = 0
                        while not stop.is_set() and viewer.is_running():
                            tick = time.monotonic()
                            t = tick - ta
                            pos, vel = ap.at(t)
                            if control_step(pos, vel) is None:
                                miss += 1
                                if miss >= 3:
                                    raise RuntimeError('approach 反馈失败')
                                continue
                            miss = 0
                            if ap.done(t):
                                break
                            time.sleep(max(0.0, period - (time.monotonic() - tick)))
                        print('已到起始位。', flush=True)

                    label = {'wave': 'wave(J2+J4+J6)', 'hello': '举手挥手(J6)'}.get(
                        args.mode, f'J{ax}')
                    print(f'{label} 开始轨迹，仿真镜像真机。回车或关窗失能退出。', flush=True)
                    t0 = time.monotonic()
                    miss = 0
                    while not stop.is_set() and viewer.is_running():
                        tick = time.monotonic()
                        t = tick - t0
                        ramp = min(1.0, t / 2.0)  # 幅度 2s 渐入
                        targets = dict(center)
                        dqs = {i: 0.0 for i in ARM_IDS}
                        if active_wave:
                            for i, (a, ph) in active_wave.items():
                                targets[i] = clamp(i, center[i] + ramp * a * math.sin(w * t + ph))
                                dqs[i] = ramp * a * w * math.cos(w * t + ph)
                        else:
                            targets[ax] = clamp(ax, center[ax] + ramp * amp * (1 - math.cos(w * t)) / 2)
                            dqs[ax] = ramp * amp * w * math.sin(w * t) / 2
                        if control_step(targets, dqs) is None:
                            miss += 1
                            if miss >= 3:
                                raise RuntimeError('连续反馈失败')
                            continue
                        miss = 0
                        time.sleep(max(0.0, period - (time.monotonic() - tick)))
            finally:
                if enabled:
                    print('\n失能中…', flush=True)
                    for i in ARM_IDS:
                        try:
                            bus.disable(i)
                        except Exception:
                            pass
                    time.sleep(0.05)
                    ok = all((bus.status(i, timeout=0.2) or {}).get('state_code') == 0
                             for i in ARM_IDS)
                    print('已确认全部失能。' if ok else '警告：未完全确认失能，请复查！',
                          file=sys.stderr)
    except KeyboardInterrupt:
        print('\n中断。', file=sys.stderr)
    except (RuntimeError, OSError, ValueError) as exc:
        print(f'错误：{exc}', file=sys.stderr)
    return 0


def cli_main():
    from ..terminal_log import run_logged
    raise SystemExit(run_logged(main))


if __name__ == '__main__':
    cli_main()
