#!/usr/bin/env python3
"""电机侧通信看门狗（DM TIMEOUT 寄存器）读取与配置。

主机停止发包（kill -9、死锁、USB 断开）时，电机侧超时是唯一仍生效的卸力矩机制。
默认只读；--set 写入前要求逐台确认回读一致。寄存器单位/语义以达妙固件为准，
首次部署必须在台架上验证：配置后拔掉 USB-CAN，确认电机在超时后自动失能。

用法：
    ir-openarm-watchdog --port /dev/cu.usbmodem...          # 读取全部 ID 的 TIMEOUT
    ir-openarm-watchdog --port ... --set 100                # 写入（需人工确认）
"""
import argparse

from ir_openarm.bus import OpenArmBus


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', required=True)
    parser.add_argument('--ids', type=lambda x: int(x, 0), nargs='+', default=list(range(1, 9)))
    parser.add_argument('--set', type=float, default=None, metavar='VALUE',
                        help='写入 TIMEOUT 值（语义见模块说明）；缺省只读')
    args = parser.parse_args()
    with OpenArmBus(args.port) as bus:
        if args.set is None:
            for motor_id in args.ids:
                print(f'ID {motor_id}: TIMEOUT = {bus.read_watchdog(motor_id)}')
            return 0
        print(f'将把 ID {args.ids} 的 TIMEOUT 写为 {args.set}。')
        print('警告：首次部署必须在台架上验证拔线后电机自动失能。输入 y 确认：', flush=True)
        if input().strip().lower() != 'y':
            print('已取消。')
            return 1
        for motor_id in args.ids:
            readback = bus.configure_watchdog(motor_id, args.set)
            print(f'ID {motor_id}: TIMEOUT 已写入并回读 = {readback}')
    return 0


def cli_main():
    from ..terminal_log import run_logged
    raise SystemExit(run_logged(main))


if __name__ == '__main__':
    cli_main()
