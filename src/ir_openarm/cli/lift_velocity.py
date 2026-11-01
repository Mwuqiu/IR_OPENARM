#!/usr/bin/env python3
"""Continuous upward velocity control for the confirmed DM4310 ID1 lift."""
import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import signal
import sys
import threading
import time

from ir_openarm.bus import OpenArmBus
from ir_openarm.vendor.damiao.DM_CAN import DM_variable


def next_speed(previous, dt):
    target = -math.radians(67.5)
    return max(target, previous - .6 * max(0., min(dt, .15)))


def checked_status(bus, expected):
    row = bus.status(1, timeout=.08)
    if row is None or row['state_code'] != expected:
        raise RuntimeError(f'电机反馈/状态异常：{row}')
    keys = ('angle_rad', 'velocity_rad_s', 'torque_feedback_nm', 'feedback_monotonic_s')
    if not all(math.isfinite(row[k]) for k in keys):
        raise RuntimeError('非有限反馈')
    if not 0 <= time.monotonic() - row['feedback_monotonic_s'] <= .1:
        raise RuntimeError('反馈超时')
    return row


def run(bus, stop, write):
    """Caller owns serial context; every enable attempt has a disable finally."""
    attempted = disabled = False
    error = None
    try:
        if stop.is_set():
            return
        attempted = True
        bus.enable(1)
        checked_status(bus, 1)
        previous = time.monotonic()
        speed = 0.
        last_report = previous - 3
        while not stop.is_set():
            tick = time.monotonic()
            dt = tick - previous
            previous = tick
            if dt > .15:
                raise RuntimeError('控制周期超过150ms')
            state = checked_status(bus, 1)
            dq = state['velocity_rad_s']
            if abs(dq) > 3.2:
                raise RuntimeError('实际速度超过3.2rad/s')
            speed = next_speed(speed, dt)
            estimate = 1.5 * (speed - dq)
            if abs(estimate) > .8 or abs(state['torque_feedback_nm']) > 1.:
                raise RuntimeError(f'力矩保护：预测{estimate:.3f}Nm，反馈{state["torque_feedback_nm"]:.3f}Nm')
            if stop.is_set():
                break
            # Kp=0, fixed position field: continuous velocity, no position target or zeroing.
            bus.control_mit(1, 0., 1.5, 0., dq=speed, tau=0.)
            write({'kind': 'sample', 'target_velocity_rad_s': speed,
                   'estimated_torque_nm': estimate, **state})
            if tick - last_report >= 3:
                print(f'上升：目标{abs(math.degrees(speed)):.1f}°/s，实际{math.degrees(dq):.1f}°/s', flush=True)
                last_report = tick
            stop.wait(max(0., .02 - (time.monotonic() - tick)))
    except BaseException as exc:
        error = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        final = None
        try:
            if attempted:
                # Do not issue a high-torque instantaneous velocity reversal to brake.
                for _ in range(3):
                    try:
                        bus.disable(1)
                        final = checked_status(bus, 0)
                        disabled = True
                        break
                    except Exception:
                        time.sleep(.02)
                if not disabled:
                    raise RuntimeError('未确认失能，请使用硬件停止装置！')
                print(f'ID1已确认失能；反馈速度{math.degrees(final["velocity_rad_s"]):.2f}°/s。', flush=True)
        finally:
            write({'kind': 'end', 'error': error, 'enable_attempted': attempted,
                   'disabled_confirmed': disabled, 'final': final})
            if attempted and not disabled:
                print('未确认失能，请使用硬件停止装置！', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', default='openarm', help='升降电机USB-CAN串口；多个适配器连接时必须明确指定')
    parser.add_argument('--probe', action='store_true', help='只读检查，不使能')
    args = parser.parse_args()
    stop = threading.Event()
    old_handlers = {}
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        old_handlers[sig] = signal.signal(sig, lambda *_: stop.set())
    path = Path(__file__).resolve().parent / 'logs/lift_velocity' / f'{datetime.now().astimezone():%Y%m%d_%H%M%S_%f}.jsonl'
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open('x', encoding='utf-8') as log, OpenArmBus(
                args.port, timeout=.08, retries=2, type_overrides={1: 'DM4310'}) as bus:
            def write(row):
                log.write(json.dumps(row, ensure_ascii=False) + '\n')
                log.flush()
            print(f'逐帧日志：{path}', flush=True)
            row = bus.inspect(1)
            if 1 not in bus.known or row.get('angle_rad') is None:
                raise RuntimeError(f'未识别到DM4310 ID1：{row}')
            limits = bus.verify_model_limits(1)
            if bus.read_param(1, DM_variable.CTRL_MODE) != 1:
                raise RuntimeError('要求MIT模式，不自动修改固件控制模式')
            initial = checked_status(bus, 0)
            write({'kind': 'meta', 'motor_id': 1, 'type': 'DM4310', 'limits': limits,
                   'port': bus.port, 'direction': 'negative_up', 'peak_deg_s': 67.5, 'kd': 1.5,
                   'acceleration_rad_s2': .6, 'initial': initial})
            if args.probe:
                print(f'只读检查通过，未使能：{initial}', flush=True)
                return 0
            print('持续反转上升，峰值67.5°/秒；回车、Ctrl+C或SIGTERM停止并失能。')
            print('失能不等于抱闸或保持高度；无行程限位输入，请现场观察行程。')
            print('按一次回车开始，其他文字取消；开始后再次回车停止。', flush=True)
            if not sys.stdin.isatty():
                raise RuntimeError('请在交互式终端运行')
            # select permits SIGTERM/Ctrl+C to cancel before confirmation too.
            import select
            while not stop.is_set():
                if select.select([sys.stdin], [], [], .1)[0]:
                    line = sys.stdin.readline()
                    if not line or line.strip():
                        return 2
                    break
            if stop.is_set():
                return 0
            print('3秒后上升。', flush=True)
            if stop.wait(3):
                return 0
            initial = checked_status(bus, 0)
            if abs(initial['velocity_rad_s']) > .05:
                raise RuntimeError('电机仍在运动，未使能')
            def wait_enter():
                try:
                    sys.stdin.readline()
                finally:
                    stop.set()
            threading.Thread(target=wait_enter, daemon=True).start()
            run(bus, stop, write)
            return 0
    finally:
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)


def cli_main():
    from ..terminal_log import run_logged
    raise SystemExit(run_logged(main))


if __name__ == '__main__':
    cli_main()
