#!/usr/bin/env python3
"""只使能 ID 0x08，缓慢从零位到 30°，再回到 5°，最后失能。"""

import argparse
import math
import sys
import time

from ir_openarm.bus import OpenArmBus
from ir_openarm.vendor.damiao.DM_CAN import DM_Motor_Type, DM_variable

MOTOR_ID = 0x08
MASTER_ID = 0x18


def preflight(bus):
    row = bus.inspect(MOTOR_ID)
    if not row['connected'] or row['angle_deg'] is None:
        raise RuntimeError('8 号电机未返回有效角度；未使能')
    if row['master_id'] != MASTER_ID:
        raise RuntimeError(f'8 号 Master ID 为 {row["master_id"]:#x}，预期 0x18；未使能')
    if row['state_code'] != 0:
        raise RuntimeError(f'8 号状态码 {row["state_code"]}，要求失能状态 0；未使能')
    if abs(row['angle_deg']) > 2.0:
        raise RuntimeError(f'当前角度 {row["angle_deg"]:.2f}°，离零位超过 2°；未使能')
    if row['pmax'] <= math.radians(35):
        raise RuntimeError('电机 PMAX 不足以安全表示 30°；未使能')
    bus.verify_model_limits(MOTOR_ID)
    mode = bus.read_param(MOTOR_ID, DM_variable.CTRL_MODE)
    if mode != 1:
        raise RuntimeError(f'控制模式为 {mode}，要求 MIT 模式 1；未切换模式或使能')
    return row


def feedback(bus, timeout=0.08):
    return bus.status(MOTOR_ID, timeout=timeout)


def wait_enabled(bus):
    deadline = time.monotonic() + 1.0
    while time.monotonic() < deadline:
        state = feedback(bus, timeout=0.1)
        if state is not None:
            if state['state_code'] == 1:
                return state
            if state['state_code'] != 0:
                raise RuntimeError(f'使能后状态码 {state["state_code"]}；已停止')
    raise RuntimeError('使能后未确认状态码 1；已停止')


def sweep(bus, start_deg, end_deg, speed_deg_s, kp, kd, period):
    # Half-cosine ramp; speed_deg_s is its maximum commanded speed.
    distance = abs(end_deg - start_deg)
    duration = math.pi * distance / (2 * speed_deg_s)
    start_time = time.monotonic()
    next_time = start_time
    last_report = start_time - 1
    missing = 0
    while True:
        now = time.monotonic()
        progress = min(1.0, (now - start_time) / duration)
        blend = (1 - math.cos(math.pi * progress)) / 2
        target = start_deg + (end_deg - start_deg) * blend
        bus.control_mit(MOTOR_ID, kp, kd, math.radians(target))
        state = feedback(bus)
        if state is None:
            missing += 1
            if missing >= 3:
                raise RuntimeError('连续三次未收到 8 号状态反馈；停止并失能')
        else:
            missing = 0
            if state['state_code'] != 1:
                raise RuntimeError(f'运行中状态码 {state["state_code"]}；停止并失能')
            if abs(state['angle_deg'] - target) > 10:
                raise RuntimeError(f'目标 {target:.2f}°，反馈 {state["angle_deg"]:.2f}°，偏差超过 10°；停止并失能')
            if now - last_report >= 1.0 or progress == 1.0:
                print(f'目标 {target:6.2f}°，反馈 {state["angle_deg"]:6.2f}°', flush=True)
                last_report = now
        if progress == 1.0:
            return
        next_time += period
        time.sleep(max(0.0, next_time - time.monotonic()))


def run_motion(bus, row, speed_deg_s=3.0, kp=5.0, kd=0.5, period=0.05):
    enabled_attempted = False
    try:
        enabled_attempted = True
        bus.enable(MOTOR_ID)
        wait_enabled(bus)
        print('8 号已使能，开始从当前位置缓慢移动到 30°。', flush=True)
        bus.control_mit(MOTOR_ID, kp, kd, math.radians(row['angle_deg']))
        sweep(bus, row['angle_deg'], 30.0, speed_deg_s, kp, kd, period)
        print('开始从 30° 返回 5°。', flush=True)
        sweep(bus, 30.0, 5.0, speed_deg_s, kp, kd, period)
        for _ in range(10):
            bus.control_mit(MOTOR_ID, kp, kd, math.radians(5.0))
            time.sleep(0.05)
        final = feedback(bus, timeout=0.2)
        if final is None or final['state_code'] != 1 or abs(final['angle_deg'] - 5.0) > 3:
            raise RuntimeError('终点 5° 未通过反馈验证；停止并失能')
        print(f'动作完成，8 号反馈 {final["angle_deg"]:.2f}°，正在失能。', flush=True)
    finally:
        if enabled_attempted:
            had_error = sys.exc_info()[0] is not None
            disable_error = None
            try:
                bus.disable(MOTOR_ID)
                for _ in range(3):
                    state = feedback(bus, timeout=0.2)
                    if state is not None and state['state_code'] == 0:
                        print('8 号已回报失能状态。', flush=True)
                        break
                else:
                    disable_error = RuntimeError('已发送失能命令，但没有收到 8 号失能状态确认')
            except OSError as exc:
                disable_error = RuntimeError(f'8 号失能命令发送失败：{exc}')
            if disable_error is not None:
                print(f'严重：{disable_error}', file=sys.stderr)
                if not had_error:
                    raise disable_error


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', required=True, help='USB-CAN 串口')
    parser.add_argument('--baud', type=int, default=921600)
    parser.add_argument('--motor-type', choices=[item.name for item in DM_Motor_Type],
                        help='覆盖配置中的 8 号型号；默认使用 DM4310')
    parser.add_argument('--speed-deg-s', type=float, default=3.0,
                        help='最大指令角速度，默认 3°/s，允许 0.5–5°/s')
    parser.add_argument('--kp', type=float, default=5.0)
    parser.add_argument('--kd', type=float, default=0.5)
    parser.add_argument('--period', type=float, default=0.05,
                        help='控制周期秒数，默认 0.05')
    args = parser.parse_args(argv)
    if (args.baud <= 0 or not math.isfinite(args.speed_deg_s) or
            not 0.5 <= args.speed_deg_s <= 5 or
            not math.isfinite(args.kp) or not 0 < args.kp <= 20 or
            not math.isfinite(args.kd) or not 0 < args.kd <= 3 or
            not math.isfinite(args.period) or not 0.02 <= args.period <= 0.2):
        parser.error('参数范围：速度 0.5–5°/s，kp (0,20]，kd (0,3]，period 0.02–0.2 秒')

    try:
        overrides = {MOTOR_ID: args.motor_type} if args.motor_type else None
        with OpenArmBus(args.port, args.baud, timeout=0.3, retries=2,
                        type_overrides=overrides) as bus:
            row = preflight(bus)
            print(f'8 号当前 {row["angle_deg"]:.2f}°，状态码 0（失能），MIT 模式。')
            answer = input('确认 8 号关节运动空间无碰撞、负载已扶稳、急停可用？输入 RUN 8 继续：').strip()
            if answer != 'RUN 8':
                print('已取消，未使能。')
                return 2
            # Last read before enabling; reject changes while waiting for confirmation.
            latest = feedback(bus, timeout=0.3)
            if (latest is None or latest['state_code'] != 0 or
                    abs(latest['angle_deg']) > 2):
                raise RuntimeError('确认后状态或角度已变化；未使能')
            row['angle_deg'] = latest['angle_deg']
            run_motion(bus, row, args.speed_deg_s, args.kp, args.kd, args.period)
            return 0
    except KeyboardInterrupt:
        print('\n已中断，程序已尝试失能 8 号。', file=sys.stderr)
        return 130
    except (RuntimeError, OSError, ValueError) as exc:
        print(f'错误：{exc}', file=sys.stderr)
        return 1


def cli_main():
    from ..terminal_log import run_logged
    raise SystemExit(run_logged(main))


if __name__ == '__main__':
    cli_main()
