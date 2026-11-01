#!/usr/bin/env python3
"""重力补偿原地悬停测试：全臂使能，发前馈抗重力力矩，手推能动、松手停住。

第一次整臂使能+发力矩，做足安全：
  - scale 从小起步（默认 0.3），前馈力矩 = scale × 该姿态 qfrc_bias（由官方动力学模型算）
  - kp/kd 极小（近零刚度），主要靠前馈，手推可自由动
  - 启动 2s 渐入，力矩从 0 平滑加到目标，无冲击
  - 目标用“实时当前角”（零刚度悬停，不主动去某处）
  - 反馈超时/状态异常立即失能；回车或 Ctrl+C 安全失能

用法（先把臂摆到安全姿态：各轴离限位远、J4 明显>0、半举着）：
  .venv/bin/python gravity_test.py --port /dev/cu.usbmodem00000000050C1 --scale 0.3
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
    """读全臂电机角→关节角；任一轴失败返回 None。"""
    out = {}
    for i in ARM_IDS:
        st = bus.status(i, timeout=0.05)
        if st is None or st['state_code'] not in (0, 1):
            return None, i
        out[i] = st
    return out, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', required=True)
    parser.add_argument('--ids', type=lambda x: int(x, 0), nargs='+', default=list(ARM_IDS))
    parser.add_argument('--scale', type=float, default=0.3,
                        help='前馈力矩比例，0.3 起步，不够再加（上限 1.2）')
    parser.add_argument('--kp', type=float, default=1.0, help='极小位置刚度，默认 1')
    parser.add_argument('--kd', type=float, default=0.3, help='阻尼，默认 0.3')
    parser.add_argument('--rampin', type=float, default=2.0, help='力矩渐入秒数')
    parser.add_argument('--rate', type=float, default=100.0)
    parser.add_argument('--side', choices=['left', 'right'], default='left',
                        help='本机是哪只臂（决定重力模型，左右轴向不同，务必正确）')
    args = parser.parse_args()
    if not 0 < args.scale <= 1.2:
        parser.error('scale 需在 (0, 1.2]，第一次建议 0.3')
    ids = tuple(i for i in args.ids if 1 <= i <= 7)

    _, inventory = load_config()
    model = JointModel.load(inventory)
    grav = GravityModel(scale=1.0, side=args.side)   # scale 在循环里单独乘，便于渐入
    if not grav.available:
        print('重力模型不可用（mujoco 未装或模型缺失），无法做重力补偿。', file=sys.stderr)
        return 1
    print(f'重力模型：{args.side} 臂（{grav.side}）')

    period = 1.0 / args.rate
    stop = threading.Event()

    def waiter():
        try:
            input()
        except EOFError:
            pass
        stop.set()

    print(f'重力补偿测试：轴 {ids}，scale={args.scale}，kp={args.kp} kd={args.kd}。')
    print('确认已把臂摆到安全姿态、手扶住、急停在手。')
    ans = input('输入 GO 开始（回车取消）：').strip()
    if ans != 'GO':
        print('已取消，未使能。')
        return 2

    try:
        with OpenArmBus(args.port, timeout=0.3, retries=2) as bus:
            for i in ids:
                bus.inspect(i)
            # 使能前确认全失能
            pre, bad = read_all(bus)
            if pre is None:
                raise RuntimeError(f'使能前读取失败：ID {bad:#x}')
            offp = [i for i in ids if pre[i]['state_code'] != 0]
            if offp:
                raise RuntimeError(f'以下轴非失能，拒绝使能：{offp}')
            enabled = False
            try:
                for i in ids:
                    bus.enable(i)
                enabled = True
                time.sleep(0.05)
                post, bad = read_all(bus)
                if post is None or any(post[i]['state_code'] != 1 for i in ids):
                    raise RuntimeError('使能后未全部确认 state_code=1')

                print('已使能。前馈渐入中… 用手轻推感受，松手应停住。回车或 Ctrl+C 失能退出。',
                      flush=True)
                # 进入循环后再启动“等回车退出”线程，避免抢走 GO 的回车
                threading.Thread(target=waiter, daemon=True).start()
                t0 = time.monotonic()
                miss = 0
                last_print = 0.0
                while not stop.is_set():
                    tick = time.monotonic()
                    data, bad = read_all(bus)
                    if data is None:
                        miss += 1
                        if miss >= 3:
                            raise RuntimeError(f'连续反馈失败（ID {bad:#x}）')
                        continue
                    miss = 0
                    if any(data[i]['state_code'] != 1 for i in ids):
                        raise RuntimeError('运行中有轴非使能')
                    joint_now = {i: model.motor_to_joint(i, data[i]['angle_rad']) for i in ids}
                    tau_all = grav.torque(joint_now)
                    ramp = min(1.0, (tick - t0) / args.rampin) * args.scale
                    for i in ids:
                        q_motor = data[i]['angle_rad']   # 零刚度悬停：目标=当前
                        bus.control_mit(i, args.kp, args.kd, q_motor, tau=ramp * tau_all[i])
                    if tick - last_print >= 1.0:
                        tau_str = ' '.join(f'J{i}:{ramp*tau_all[i]:+.1f}' for i in ids)
                        print(f'  前馈力矩(Nm,已×{ramp:.2f})  {tau_str}', flush=True)
                        last_print = tick
                    time.sleep(max(0.0, period - (time.monotonic() - tick)))
            finally:
                # 同一总线内失能并回读确认，不另开串口
                if enabled:
                    print('\n失能中…', flush=True)
                    for i in ids:
                        try:
                            bus.disable(i)
                        except Exception:
                            pass
                    time.sleep(0.05)
                    ok = all((bus.status(i, timeout=0.2) or {}).get('state_code') == 0
                             for i in ids)
                    print('已确认全部失能。' if ok else
                          '警告：未完全确认失能，请只读复查并准备断电！', file=sys.stderr)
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
