"""只读 CAN 联通扫描：每个 USB-CAN 适配器上哪些电机 ID 在应答。

只发状态查询帧，不使能、不运动、不改参数。排查接线时反复运行用。
  ir-openarm-scan        扫一次
  ir-openarm-scan -w     每 2 秒重扫，Ctrl+C 结束
"""
import argparse
import json
import time

import serial
from serial.tools import list_ports

from ..paths import config_dir
from ..vendor.damiao.DM_CAN import MotorControl
from ._common import entry

BAUD = 921600
DEFAULT = {'左臂': range(1, 9), '右臂': range(1, 9), '升降': (1,)}
EXPECTED = dict(DEFAULT)


def roles():
    """USB location -> 设备名，取自当前配置。"""
    out = {}
    EXPECTED.clear()
    EXPECTED.update(DEFAULT)
    try:
        arms = json.loads((config_dir()/'dual_arm_ports.json').read_text())['arms']
        out[arms['left']['location']] = '左臂'
        out[arms['right']['location']] = '右臂'
        for side, name in (('left', '左臂'), ('right', '右臂')):
            for extra in arms[side].get('extra') or []:   # arm split over several adapters
                moved = set(extra['ids'])
                out[extra['location']] = name+'分路'
                EXPECTED[name+'分路'] = moved
                EXPECTED[name] = set(EXPECTED[name])-moved
    except (OSError, KeyError, ValueError):
        pass
    try:
        out[json.loads((config_dir()/'vr_lift.json').read_text())['usb_identity']['location']] = '升降'
    except (OSError, KeyError, ValueError):
        pass
    return out


def probe(port, ids=range(1, 9), tries=3):
    """返回应答的电机 ID 集合；串口打不开则抛 OSError。"""
    found = set()
    with serial.Serial(port, BAUD, timeout=.03) as s:
        s.reset_input_buffer()
        for _ in range(tries):
            for mid in ids:
                frame = MotorControl.send_data_frame.copy()
                frame[13] = 0xff
                frame[14] = 0x07
                frame[21:29] = [mid, 0, 0xCC, 0, 0, 0, 0, 0]   # 状态刷新请求，不改变电机状态
                s.write(bytes(frame))
                time.sleep(.03)
                if s.read(200):
                    found.add(mid)
    return found


def scan():
    known = roles()
    ports = {p.location: p.device for p in list_ports.comports() if 'usbmodem' in p.device}
    ok = True
    lines = []
    for location in sorted(set(known) | set(ports)):
        name = known.get(location, '未登记')
        want = set(EXPECTED.get(name, range(1, 9)))
        if location not in ports and name == '升降':
            lines.append(f'– {name:<3} {location}  未接（不影响手臂；本次不能用升降）')
            continue
        if location not in ports:
            lines.append(f'✗ {name:<3} {location}  适配器不在（USB 未插或 Hub 掉口）')
            ok = False
            continue
        try:
            found = probe(ports[location])
        except OSError as exc:
            lines.append(f'✗ {name:<3} {location}  串口打不开：{exc}')
            ok = False
            continue
        missing = sorted(want-found)
        extra = sorted(found-want)
        mark = '✓' if not missing and not extra and name != '未登记' else '✗'
        ok = ok and mark == '✓'
        text = '全部应答' if not missing else ('全部无应答' if not found & want else
               f'应答 {",".join(map(str, sorted(found & want)))}；缺 {",".join(map(str, missing))}')
        if extra:
            text += f'；多出 ID {",".join(map(str, extra))}'
        lines.append(f'{mark} {name:<3} {location}  {text}')
    return ok, lines


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('-w', '--watch', action='store_true', help='每 2 秒重扫一次，Ctrl+C 结束')
    args = p.parse_args(argv)
    try:
        while True:
            ok, lines = scan()
            print(time.strftime('%H:%M:%S'), '只读扫描（不使能）')
            print('\n'.join(lines))
            print('结果：' + ('全部联通，可以启动。' if ok else '未全部联通，不要启动。'), flush=True)
            if not args.watch:
                return 0 if ok else 1
            print()
            time.sleep(2.)
    except KeyboardInterrupt:
        return 0


def cli_main():
    entry(main)


if __name__ == '__main__':
    cli_main()
