#!/usr/bin/env python3
"""一次检查并设置 ID 1–8 达妙电机的当前位置为零位。"""

import argparse
import math
import sys
import time

from ir_openarm.bus import OpenArmBus

MOTOR_IDS = tuple(range(1, 9))


def check_disabled(row, motor_id, stage):
    if not row['connected'] or row['angle_deg'] is None:
        raise RuntimeError(f'{stage}：ID {motor_id:#x} 没有有效角度反馈')
    if row.get('state_code') != 0:
        raise RuntimeError(f'{stage}：ID {motor_id:#x} 状态码为 {row.get("state_code")}，必须为失能状态 0')
    return row['angle_deg']


def preflight(bus, ids=MOTOR_IDS):
    """Check every motor before allowing any zero command."""
    readings = {}
    failures = []
    master_ids = set()
    for motor_id in ids:
        row = bus.inspect(motor_id)
        try:
            angle = check_disabled(row, motor_id, '设零前')
            master_id = row['master_id']
            if master_id in master_ids:
                raise RuntimeError(f'设零前：Master ID {master_id:#x} 重复')
            master_ids.add(master_id)
            readings[motor_id] = row
            print(f'ID {motor_id:#04x}  Master {master_id:#04x}  '
                  f'角度 {angle:9.3f}°  状态 0（失能）', flush=True)
        except RuntimeError as exc:
            failures.append(str(exc))
            print(f'ID {motor_id:#04x}  检查失败：{exc}', flush=True)
    if failures:
        raise RuntimeError('八台电机未全部通过设零前检查；未发送任何设零命令。' + '；'.join(failures))
    return readings


def zero_all(bus, readings, tolerance_deg=1.0, verify_attempts=10):
    """Recheck all, send one command per motor, then verify all."""
    ids = tuple(readings)
    for motor_id in ids:
        state = bus.status(motor_id)
        if state is None or state['state_code'] != 0:
            raise RuntimeError(f'发送前 ID {motor_id:#x} 失能状态复核失败；未发送任何设零命令')
    print('八台电机发送前状态复核通过，开始逐台发送设零命令。', flush=True)

    sent = []
    for motor_id in ids:
        try:
            bus.set_zero(motor_id)
        except OSError as exc:
            raise RuntimeError(f'向 ID {motor_id:#x} 发送失败；此前已发送：{sent}。'
                               '可能已部分设零，请先只读检查，勿盲目重试') from exc
        sent.append(motor_id)
        print(f'已向 ID {motor_id:#x} 发送设零命令', flush=True)

    results = {}
    failures = []
    for motor_id in ids:
        last = None
        for _ in range(verify_attempts):
            time.sleep(0.1)
            last = bus.status(motor_id)
            if last is None:
                continue
            if last['state_code'] != 0:
                break
            if abs(last['angle_deg']) <= tolerance_deg:
                results[motor_id] = last
                break
        if motor_id in results:
            print(f'ID {motor_id:#04x}  设零后 {results[motor_id]["angle_deg"]:.3f}°  状态 0（失能）  通过', flush=True)
        else:
            detail = '无反馈' if last is None else f'角度 {last["angle_deg"]:.3f}°，状态 {last["state_code"]}'
            failures.append(f'ID {motor_id:#x}: {detail}')
            print(f'ID {motor_id:#04x}  验证失败：{detail}', flush=True)
    if failures:
        raise RuntimeError('设零命令已向八台发送，但未全部验证成功：' + '；'.join(failures) +
                           '。请先只读检查，勿盲目重试')
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', required=True, help='USB-CAN 串口')
    parser.add_argument('--baud', type=int, default=921600)
    parser.add_argument('--timeout', type=float, default=0.5)
    parser.add_argument('--tolerance-deg', type=float, default=1.0,
                        help='成功判定角度误差，默认 ±1°')
    args = parser.parse_args(argv)
    if (args.baud <= 0 or not math.isfinite(args.timeout) or
            not 0.01 <= args.timeout <= 10 or
            not math.isfinite(args.tolerance_deg) or
            not 0.01 <= args.tolerance_deg <= 5):
        parser.error('检查波特率、timeout (0.01..10)、tolerance-deg (0.01..5)')

    try:
        with OpenArmBus(args.port, args.baud, args.timeout, 2) as bus:
            print('设零前检查 ID 1–8：', flush=True)
            readings = preflight(bus)
            answer = input('确认八个关节均已处于各自目标机械零位、机构已扶稳。'
                           '输入 ZERO ALL 继续：').strip()
            if answer != 'ZERO ALL':
                print('已取消，未发送设零命令。')
                return 2
            results = zero_all(bus, readings, args.tolerance_deg)
            near_zero_before = [i for i, r in readings.items()
                                if abs(r['angle_deg']) <= args.tolerance_deg]
            if near_zero_before:
                print(f'提示：设零前这些 ID 已接近零位：{near_zero_before}；'
                      '回读只能确认当前零位，不能单凭角度证明本次写入。')
            print(f'八台设零完成，全部处于失能状态；最大绝对角度 '
                  f'{max(abs(r["angle_deg"]) for r in results.values()):.3f}°。')
            return 0
    except KeyboardInterrupt:
        print('\n已中断；如果命令已经发出，可能已部分设零，请先只读检查。', file=sys.stderr)
        return 130
    except (RuntimeError, OSError) as exc:
        print(f'错误：{exc}', file=sys.stderr)
        return 1


def cli_main():
    from ..terminal_log import run_logged
    raise SystemExit(run_logged(main))


if __name__ == '__main__':
    cli_main()
