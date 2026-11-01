#!/usr/bin/env python3
"""检查达妙电机连通性和当前角度；不使能、不发送运动指令。"""
import argparse
import json
import math
import sys
import time
from ir_openarm.bus import OpenArmBus


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', default='openarm', help='默认自动查找 openarm；也可指定串口路径')
    parser.add_argument('--list-ports', action='store_true', help='仅列出串口，不打开设备')
    parser.add_argument('--baud', type=int, default=921600)
    parser.add_argument('--ids', type=lambda x: int(x, 0), nargs='+', default=list(range(1, 9)))
    parser.add_argument('--timeout', type=float, default=0.5, help='识别电机时每次请求超时秒数，默认 0.5')
    parser.add_argument('--retries', type=int, default=2)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--watch', dest='watch', action='store_true', help='持续检查（默认），Ctrl+C 退出')
    mode.add_argument('--once', dest='watch', action='store_false', help='只检查一轮后退出')
    parser.set_defaults(watch=True)
    parser.add_argument('--interval', type=float, default=0.05, help='每轮完成后的间隔秒数')
    parser.add_argument('--discovery-interval', type=float, default=3.0, help='无响应电机重新探测的间隔秒数')
    parser.add_argument('--json', action='store_true', help='每轮输出一行 JSON')
    args = parser.parse_args()
    if (any(not 1 <= x <= 0x7FE for x in args.ids) or
            not math.isfinite(args.timeout) or not 0.01 <= args.timeout <= 10 or
            not 1 <= args.retries <= 10 or args.baud <= 0 or
            not math.isfinite(args.interval) or args.interval < 0 or
            not math.isfinite(args.discovery_interval) or args.discovery_interval < 0.1):
        parser.error('检查 ID、波特率、timeout (0.01..10)、retries (1..10)、interval (>=0)、discovery-interval (>=0.1)')
    try:
        from serial.tools import list_ports
    except ImportError:
        print('请先执行 python -m pip install -r requirements.txt', file=sys.stderr)
        return 1
    if args.list_ports:
        ports = list(list_ports.comports())
        for port in ports:
            print(f'{port.device}\t{port.description}')
        if not ports:
            print('未发现串口')
        return 0
    try:
        with OpenArmBus(args.port, args.baud, args.timeout, args.retries) as bus:
            while True:
                results = [(bus.poll(i, args.discovery_interval) if args.watch else bus.inspect(i))
                           for i in dict.fromkeys(args.ids)]
                if args.json:
                    print(json.dumps({'timestamp': time.time(), 'motors': results},
                                     ensure_ascii=False, allow_nan=False), flush=True)
                else:
                    print(f'\n更新时间：{time.strftime("%Y-%m-%d %H:%M:%S")}.{int(time.time() * 1000) % 1000:03d}')
                    print('ID       Master   角度(°)      弧度(rad)    状态码  检查结果')
                    for row in results:
                        master = row.get('master_id')
                        angle = row['angle_deg']
                        position = (f"{angle:11.3f} {row['angle_rad']:12.6f}"
                                    if angle is not None else '         --           --')
                        code = row.get('state_code', '--')
                        print(f"{row['id']:#06x}   {master if master is not None else '--':>6} "
                              f"{position} {str(code):>7}  {row['status']}", flush=True)
                if not args.watch:
                    return 0 if all(r['angle_rad'] is not None for r in results) else 2
                time.sleep(args.interval)
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError) as exc:
        print(f'串口错误：{exc}', file=sys.stderr)
        return 1


def cli_main():
    from ..terminal_log import run_logged
    raise SystemExit(run_logged(main))


if __name__ == '__main__':
    cli_main()
