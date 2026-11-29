#!/usr/bin/env python3
"""升降平台键盘控制：按住方向键走、松开即停并保持当前高度。

按键（macOS 终端方向键会发转义序列，W/S 同样可用）：
  ↑ / W   上升（按住）
  ↓ / S   下降（按住）
  Space   立即停止并保持当前高度（不松开按键的急停）
  Q / 回车  退出并失能（平台会缓慢下滑，请先安排支撑）

松手后平台在当前高度主动保持（复用 VRLift：学习重力支撑、力矩预算、钳位、
±12.5 rad 回绕处理）。本工具只碰升降那一条总线，串口被占（例如 vr_real 还在
跑）时直接报错退出，不抢。
"""
import argparse
import json
import math
import os
import select
import signal
import sys
import termios
import threading
import time
import tty
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

from ..paths import config_dir, logs_dir
from ..terminal_log import run_logged


def _read_keys(fd):
    ready, _, _ = select.select([fd], [], [], 0)
    if not ready:
        return []
    data = os.read(fd, 64)
    keys = []
    i = 0
    while i < len(data):
        b = data[i:i + 1]
        if b == b'\x1b' and data[i:i + 3] in (b'\x1b[A', b'\x1b[B'):
            keys.append('up' if data[i:i + 3] == b'\x1b[A' else 'down')
            i += 3
        elif b in (b'w', b'W'):
            keys.append('up'); i += 1
        elif b in (b's', b'S'):
            keys.append('down'); i += 1
        elif b == b' ':
            keys.append('stop'); i += 1
        elif b in (b'q', b'Q', b'\r', b'\n'):
            keys.append('quit'); i += 1
        else:
            i += 1
    return keys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=config_dir() / 'vr_lift.json')
    args = parser.parse_args()
    if not sys.stdin.isatty():
        raise RuntimeError('需要交互式终端')
    from serial.tools import list_ports
    from ir_openarm.bus import OpenArmBus
    from ir_openarm.ports import resolve_identity_port
    from ir_openarm.vr_lift import VRLift, validate_lift_config
    raw = json.loads(args.config.read_text())
    settings = validate_lift_config(raw)
    from ir_openarm.adapter_role import resolve_lift_port
    port = resolve_lift_port(raw['usb_identity'], json.loads((config_dir() / 'dual_arm_ports.json').read_text()), list(list_ports.comports()))
    out = logs_dir() / 'lift_keyboard' / f'{datetime.now():%Y%m%d_%H%M%S}_kbd.jsonl'
    out.parent.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    handlers = {sig: signal.signal(sig, lambda *_: stop.set())
                for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    with out.open('x') as log, ExitStack() as stack:
        def event(kind, **kw):
            log.write(json.dumps({'kind': kind, 'monotonic_s': time.monotonic(), **kw},
                                 ensure_ascii=False, allow_nan=False) + '\n')
            log.flush()
        event('meta', port=port, settings=settings)
        bus = stack.enter_context(OpenArmBus(port['device'], timeout=.08, retries=2,
                                             type_overrides={1: 'DM4310'}))
        lift = VRLift(bus, settings)
        lift.preflight()
        print(f'升降键盘控制：{port["device"]}（location {port["location"]}）。只读预检通过，未使能。', flush=True)
        print('按住平台确认无人把手伸进机构，一次回车使能并开始保持。', flush=True)
        if input().strip():
            print('已取消，未使能。', flush=True)
            return 1
        bus.enable(lift.id)
        bus.control_mit(lift.id, 0., lift.s['kd'], 0., dq=0., tau=0.)
        lift.read(1, validate_motion=False)
        lift.capture()
        event('enable', angle_rad=lift.row['angle_rad'])
        fd = sys.stdin.fileno()
        saved = termios.tcgetattr(fd)
        tty.setcbreak(fd)
        held = None
        period = 1 / 60.
        last_report = time.monotonic() - 1
        errors = 0
        print('已使能并保持。↑/W 升、↓/S 降（按住）、Space 停住、Q/回车退出失能。', flush=True)
        try:
            while not stop.is_set():
                tick = time.monotonic()
                for key in _read_keys(fd):
                    if key == 'quit':
                        stop.set()
                    elif key == 'stop':
                        held = None
                        lift.capture()
                        lift.message = '升降已停，保持当前高度'
                    else:
                        held = key
                req = held
                try:
                    lift.read(1)
                    lift.set_request(req, tick)
                    cmd, row = lift.prepare(tick, period, True)
                    i, kp, kd, q, dq, tau = cmd
                    bus.control_mit(i, kp, kd, q, dq=dq, tau=tau)
                    errors = 0
                except RuntimeError as exc:
                    errors += 1
                    event('read_error', error=str(exc), consecutive=errors)
                    if errors >= 10:
                        print(f'升降反馈连续异常（{exc}），退出并失能。', flush=True)
                        break
                    time.sleep(.05)
                    continue
                event('sample', state=row['state'], request=req, position_rad=row['position_rad'],
                      torque_nm=row['torque_feedback_nm'], est_nm=row['estimated_torque_nm'])
                if tick - last_report >= .5:
                    print(f'{lift.state:5s} 电机角 {math.degrees(lift.position):+7.1f}° '
                          f'力矩 {row["torque_feedback_nm"]:+.2f} Nm', end='\r', flush=True)
                    last_report = tick
                stop.wait(max(0., period - (time.monotonic() - tick)))
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, saved)
        print()
        confirmed = False
        for _ in range(3):
            try:
                bus.disable(lift.id)
                lift.read(0, validate_motion=False)
                confirmed = True
                break
            except Exception:
                time.sleep(.02)
        event('end', disabled_confirmed=confirmed, position_rad=lift.position)
        print(f'已退出，失能确认={confirmed}。平台现在靠自重，会缓慢下滑。日志：{out}', flush=True)
        if not confirmed:
            raise RuntimeError('未确认升降失能，请目视平台并准备承托')
        return 0


def cli_main():
    raise SystemExit(run_logged(main))


if __name__ == '__main__':
    cli_main()
