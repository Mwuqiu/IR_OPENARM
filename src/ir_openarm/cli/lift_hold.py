#!/usr/bin/env python3
"""维护窗口升降保持器：在主会话（vr_real 等）重启/维护期间单独保持升降高度。

背景：升降丝杠不自锁，失力即被自重倒拖下滑。以前每轮改代码重启会话，
平台会在几分钟的失能窗口里自行下沉。本工具在窗口期间独占升降串口，
使能 ID1 并在当前位置主动保持（复用 VRLift：学习重力支撑、力矩预算、
钳位策略、±12.5 rad 回绕处理），本地回车/Ctrl+C 退出并确认失能。

安全边界：只碰升降那一条总线（按 usb_identity 解析，绝不猜）；串口被占
（例如 vr_real 还在跑）时直接报错退出；不控制任何机械臂。
"""
import argparse
import json
import math
import signal
import sys
import threading
import time
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

from ..paths import config_dir, logs_dir
from ..terminal_log import run_logged


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=config_dir() / 'vr_lift.json')
    args = parser.parse_args()
    from serial.tools import list_ports
    from ir_openarm.bus import OpenArmBus
    from ir_openarm.ports import resolve_identity_port
    from ir_openarm.vr_lift import VRLift, validate_lift_config
    raw = json.loads(args.config.read_text())
    settings = validate_lift_config(raw)
    from ir_openarm.adapter_role import resolve_lift_port
    port = resolve_lift_port(raw['usb_identity'], json.loads((config_dir() / 'dual_arm_ports.json').read_text()), list(list_ports.comports()))
    out = logs_dir() / 'lift_hold' / f'{datetime.now():%Y%m%d_%H%M%S}_hold.jsonl'
    out.parent.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    handlers = {sig: signal.signal(sig, lambda *_: stop.set())
                for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    with out.open('x') as log, ExitStack() as stack:
        def event(kind, **kw):
            row = {'kind': kind, 'monotonic_s': time.monotonic(), **kw}
            log.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            log.flush()
        event('meta', port=port, settings=settings)
        # 串口被占（vr_real 仍在运行）时 OpenArmCo 会抛 SerialException——
        # 这是单主人规则，直接让用户看见，而不是重试或抢。
        bus = stack.enter_context(OpenArmBus(port['device'], timeout=.08, retries=2,
                                             type_overrides={1: 'DM4310'}))
        lift = VRLift(bus, settings)
        lift.preflight()
        print(f'升降保持器：{port["device"]}（location {port["location"]}）。只读预检通过，未使能。', flush=True)
        print('按住平台确认无人把手伸进机构，一次回车开始保持（当前位置）；再按回车或 Ctrl+C 退出并失能。', flush=True)
        if input().strip():
            print('已取消，未使能。', flush=True)
            return 1
        bus.enable(lift.id)
        # 使能后立刻覆盖残留指令（与主会话相同的教训），再捕获保持。
        bus.control_mit(lift.id, 0., lift.s['kd'], 0., dq=0., tau=0.)
        lift.read(1, validate_motion=False)
        lift.capture()
        event('enable', angle_rad=lift.row['angle_rad'])
        stop_input = threading.Thread(target=lambda: (sys.stdin.readline(), stop.set()), daemon=True)
        stop_input.start()
        period = 1 / 60.
        last_report = time.monotonic() - 5
        errors = 0
        print('保持中。退出后平台会随自重缓慢下滑，请提前安排。', flush=True)
        while not stop.is_set():
            tick = time.monotonic()
            try:
                lift.read(1)
                cmd, row = lift.prepare(tick, period, False)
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
            event('sample', state=row['state'], position_rad=row['position_rad'],
                  torque_nm=row['torque_feedback_nm'], est_nm=row['estimated_torque_nm'])
            if tick - last_report >= 5:
                drop = math.degrees(lift.position - lift.start_position)
                print(f'保持中：电机角 {math.degrees(lift.position):+.0f}°，相对开始 {drop:+.1f}°，'
                      f'力矩 {row["torque_feedback_nm"]:+.2f} Nm', flush=True)
                last_report = tick
            stop.wait(max(0., period - (time.monotonic() - tick)))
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
