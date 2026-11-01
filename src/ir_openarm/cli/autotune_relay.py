#!/usr/bin/env python3
"""继电(relay)自动整定：对单轴自动测出 kp/kd 初值（Ziegler-Nichols）。

原理：绕初始位置施加继电力矩——实际偏低给 +τ_relay、偏高给 -τ_relay（带死区防噪声抖），
叠加重力补偿托住重量。这会让该轴等幅自激振荡；测出振荡周期 Tu 与幅度 a 后：
    Ku = 4·τ_relay / (π·a)          （继电法的临界增益估计）
    kp = 0.6·Ku,  kd = kp·Tu/8       （PD 近似，作为初值）
输出推荐 kp/kd，再用 follow_tune.py 在其附近扫描验证/微调即可。

安全：τ_relay 小幅、振幅超限立即停、反馈超时失能、回车/Ctrl+C 停。其余轴使能保持当前(悬停)。
用法（先摆安全姿态、手扶、急停）：
  .venv/bin/python autotune_relay.py --port /dev/cu.usbmodem00000000050C1 --axis 4 --tau 1.5
"""
import argparse
import math
import sys
import threading
import time

from ir_openarm.bus import OpenArmBus
from ir_openarm.config import load_config
from ir_openarm.joint_model import JointModel
from ir_openarm.gravity import GravityModel

ARM_IDS = tuple(range(1, 8))


def read_all(bus):
    out = {}
    for i in ARM_IDS:
        st = bus.status(i, timeout=0.05)
        if st is None:
            return None, i
        out[i] = st
    return out, None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--port', required=True)
    ap.add_argument('--side', choices=['left', 'right'], default='left')
    ap.add_argument('--axis', type=int, required=True, help='整定的轴 1..7')
    ap.add_argument('--tau', type=float, default=1.5, help='继电力矩幅度 Nm，从小试（默认1.5）')
    ap.add_argument('--deadband-deg', type=float, default=0.5, help='继电死区，防噪声抖')
    ap.add_argument('--max-amp-deg', type=float, default=12.0, help='振幅安全上限，超过即停')
    ap.add_argument('--cycles', type=int, default=6, help='测量的振荡周期数')
    ap.add_argument('--scale', type=float, default=0.8, help='重力补偿比例')
    ap.add_argument('--hold-kp', type=float, default=1.0, help='非整定轴保持刚度')
    ap.add_argument('--rate', type=float, default=200.0)
    args = ap.parse_args()
    ax = args.axis
    if not 1 <= ax <= 7:
        ap.error('axis 1..7')

    _, inv = load_config()
    model = JointModel.load(inv)
    grav = GravityModel(scale=1.0, side=args.side)
    if not grav.available:
        print('重力模型不可用。', file=sys.stderr)
        return 1

    deadband = math.radians(args.deadband_deg)
    max_amp = math.radians(args.max_amp_deg)
    period = 1.0 / args.rate
    stop = threading.Event()

    def waiter():
        try:
            input()
        except EOFError:
            pass
        stop.set()

    print(f'继电整定 J{ax}：τ_relay={args.tau}Nm 死区±{args.deadband_deg}° '
          f'振幅上限{args.max_amp_deg}° 测{args.cycles}周期。')
    print('确认臂在安全姿态、手扶、急停在手。')
    if input('输入 GO 开始（回车取消）：').strip() != 'GO':
        print('已取消。')
        return 2

    try:
        with OpenArmBus(args.port, timeout=0.3, retries=2) as bus:
            for i in ARM_IDS:
                bus.inspect(i)
            pre, bad = read_all(bus)
            if pre is None:
                raise RuntimeError(f'读取失败 ID {bad:#x}')
            if any(pre[i]['state_code'] != 0 for i in ARM_IDS):
                raise RuntimeError('有轴非失能')
            center = {i: model.motor_to_joint(i, pre[i]['angle_rad']) for i in ARM_IDS}
            q0 = center[ax]

            enabled = False
            try:
                for i in ARM_IDS:
                    bus.enable(i)
                enabled = True
                time.sleep(0.05)
                post, _ = read_all(bus)
                if post is None or any(post[i]['state_code'] != 1 for i in ARM_IDS):
                    raise RuntimeError('使能后未全部确认')

                print('开始继电振荡… 回车/Ctrl+C 停。', flush=True)
                threading.Thread(target=waiter, daemon=True).start()

                crossings = []     # 过零(相对q0)的时间戳
                peak = 0.0         # 本振幅
                amps = []          # 每半周期峰值
                sign_prev = 0
                miss = 0
                t_start = time.monotonic()
                while not stop.is_set():
                    tick = time.monotonic()
                    data, bad = read_all(bus)
                    if data is None:
                        miss += 1
                        if miss >= 3:
                            raise RuntimeError('反馈失败')
                        continue
                    miss = 0
                    if any(data[i]['state_code'] != 1 for i in ARM_IDS):
                        raise RuntimeError('有轴非使能')
                    q_now = {i: model.motor_to_joint(i, data[i]['angle_rad']) for i in ARM_IDS}
                    tau = grav.torque(q_now)
                    err = q0 - q_now[ax]          # 继电：偏低(err>0)给+，偏高给-
                    peak = max(peak, abs(q_now[ax] - q0))
                    if abs(q_now[ax] - q0) > max_amp:
                        raise RuntimeError(f'振幅超限 {math.degrees(peak):.1f}°，停止')
                    # 继电（死区内维持上一方向，避免噪声抖）
                    if err > deadband:
                        s = 1
                    elif err < -deadband:
                        s = -1
                    else:
                        s = sign_prev
                    if s != sign_prev and sign_prev != 0:
                        crossings.append(tick - t_start)
                        amps.append(peak)
                        peak = 0.0
                        if len(crossings) >= 2 * args.cycles + 1:
                            break
                    sign_prev = s
                    relay_tau = args.tau * s
                    # 下发：整定轴=重力补偿+继电；其余轴=保持+重力补偿
                    for i in ARM_IDS:
                        if i == ax:
                            bus.control_mit(i, 0.0, 0.1, model.joint_to_motor(i, q0),
                                            tau=args.scale * tau[i] + relay_tau / model[i].direction)
                        else:
                            bus.control_mit(i, args.hold_kp, 0.3,
                                            model.joint_to_motor(i, center[i]),
                                            tau=args.scale * tau[i])
                    time.sleep(max(0.0, period - (time.monotonic() - tick)))

                # 分析：半周期 → Tu，峰值均值 → a
                if len(crossings) >= 3:
                    half = [crossings[k+1] - crossings[k] for k in range(len(crossings)-1)]
                    Tu = 2 * (sum(half) / len(half))
                    a = sum(amps[1:]) / len(amps[1:]) if len(amps) > 1 else amps[-1]
                    Ku = 4 * args.tau / (math.pi * a) if a > 1e-6 else float('nan')
                    kp = 0.6 * Ku
                    kd = kp * Tu / 8
                    print(f'\n=== J{ax} 继电整定结果 ===')
                    print(f'  振荡周期 Tu = {Tu:.3f}s   振幅 a = {math.degrees(a):.2f}°')
                    print(f'  临界增益 Ku = {Ku:.1f}')
                    print(f'  推荐 kp = {kp:.1f}   kd = {kd:.2f}')
                    print(f'  建议：用 follow_tune.py 在 kp={kp*0.7:.0f}~{kp*1.3:.0f} 附近扫描验证')
                else:
                    print('\n振荡周期不足，未能估计；可增大 --tau 或 --cycles 重试。')
            finally:
                if enabled:
                    print('失能中…', flush=True)
                    for i in ARM_IDS:
                        try:
                            bus.disable(i)
                        except Exception:
                            pass
                    time.sleep(0.05)
                    ok = all((bus.status(i, timeout=0.2) or {}).get('state_code') == 0
                             for i in ARM_IDS)
                    print('已确认失能。' if ok else '警告：未确认失能，请复查！', file=sys.stderr)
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
