#!/usr/bin/env python3
"""手动示教记录每个关节的活动范围；全程失能、只读角度，不发任何运动指令。

用途：连接后把电机置于失能（零力矩）状态，用手逐个关节摆到两端极限，
程序被动轮询角度并实时追踪每轴的最小/最大值，结束后写出 JSON。
仅调用官方库的只读状态刷新（与 check_motors.py 同一路径），不使能、不设零、不运动。
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

from ir_openarm.bus import OpenArmBus

MOTOR_IDS = tuple(range(1, 9))
REFERENCE_PATH = Path(__file__).resolve().parent / 'config' / 'openarm_v2_reference.json'


def load_reference():
    """官方 v2.0 关节软限位，仅作对照显示；缺失时返回空。"""
    try:
        with REFERENCE_PATH.open(encoding='utf-8') as file:
            data = json.load(file)
    except (OSError, ValueError):
        return {}
    ref = {}
    for joint in data.get('joints', {}).values():
        mid = joint.get('motor_id')
        if mid is not None:
            ref[mid] = (joint.get('lower_rad'), joint.get('upper_rad'))
    return ref


def preflight(bus, ids=MOTOR_IDS):
    """记录前复核：每台在线、有角度、且处于失能状态（state_code 0）。"""
    failures = []
    for motor_id in ids:
        row = bus.inspect(motor_id)
        if not row['connected'] or row['angle_deg'] is None:
            failures.append(f'ID {motor_id:#x} 无有效角度反馈')
            print(f'ID {motor_id:#04x}  检查失败：无有效角度反馈', flush=True)
            continue
        if row.get('state_code') != 0:
            failures.append(f'ID {motor_id:#x} 状态码 {row.get("state_code")}，必须失能 0')
            print(f'ID {motor_id:#04x}  检查失败：状态码 {row.get("state_code")}，必须失能 0', flush=True)
            continue
        print(f'ID {motor_id:#04x}  Master {row["master_id"]:#04x}  '
              f'当前 {row["angle_deg"]:9.3f}°  状态 0（失能）', flush=True)
    if failures:
        raise RuntimeError('记录前检查未全部通过，未开始记录：' + '；'.join(failures))


def fmt_ref(reference, motor_id):
    bounds = reference.get(motor_id)
    if not bounds or bounds[0] is None or bounds[1] is None:
        return '     --          --   '
    return f'{math.degrees(bounds[0]):8.2f}° {math.degrees(bounds[1]):8.2f}°'


def record(bus, ids, reference, interval, extremes):
    """被动轮询，原地更新传入的 extremes（min/max），直到 Ctrl+C。"""
    stale = {i: 0 for i in ids}
    print('\n开始记录。请逐个关节缓慢摆到两端极限，程序被动读取角度。'
          '按 Ctrl+C 结束并保存。\n', flush=True)
    while True:
        rows = []
        for motor_id in ids:
            state = bus.status(motor_id, timeout=min(bus.timeout, 0.08))
            ext = extremes[motor_id]
            if state is None:
                stale[motor_id] += 1
                rows.append((motor_id, None, None, ext))
                continue
            stale[motor_id] = 0
            if state['state_code'] != 0:
                # 失能态下不应被使能；提示但继续，不发任何命令。
                print(f'警告：ID {motor_id:#x} 状态码 {state["state_code"]}，'
                      '预期失能 0；请检查是否有其他程序在控制电机。', flush=True)
            deg, rad = state['angle_deg'], state['angle_rad']
            if ext['min_deg'] is None or deg < ext['min_deg']:
                ext['min_deg'], ext['min_rad'] = deg, rad
            if ext['max_deg'] is None or deg > ext['max_deg']:
                ext['max_deg'], ext['max_rad'] = deg, rad
            rows.append((motor_id, deg, state['state_code'], ext))

        print(f'\x1b[2J\x1b[H记录中（Ctrl+C 结束）  {time.strftime("%H:%M:%S")}', flush=True)
        print('ID     当前(°)   已记录min  已记录max |  官方参考 lower / upper', flush=True)
        for motor_id, deg, code, ext in rows:
            cur = f'{deg:8.2f}' if deg is not None else '    --  '
            lo = f'{ext["min_deg"]:8.2f}' if ext['min_deg'] is not None else '    --  '
            hi = f'{ext["max_deg"]:8.2f}' if ext['max_deg'] is not None else '    --  '
            flag = '  超时' if deg is None and stale[motor_id] else ''
            tag = '(夹爪)' if motor_id == 8 else ''
            print(f'{motor_id:#04x}{tag:>4} {cur}  {lo}  {hi} | {fmt_ref(reference, motor_id)}{flag}',
                  flush=True)
        time.sleep(interval)


def save(extremes_ids, extremes, out_path):
    result = {'timestamp': time.time(), 'note': '手动示教实测关节活动范围（电机坐标系，失能只读）',
              'joints': {}}
    for motor_id in extremes_ids:
        ext = extremes[motor_id]
        if ext['min_deg'] is None:
            continue
        result['joints'][str(motor_id)] = {
            'min_deg': round(ext['min_deg'], 3), 'max_deg': round(ext['max_deg'], 3),
            'min_rad': round(ext['min_rad'], 6), 'max_rad': round(ext['max_rad'], 6)}
    with out_path.open('w', encoding='utf-8') as file:
        json.dump(result, file, ensure_ascii=False, indent=2)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', required=True, help='USB-CAN 串口；先用 check_motors.py --list-ports 查询')
    parser.add_argument('--baud', type=int, default=921600)
    parser.add_argument('--timeout', type=float, default=0.3)
    parser.add_argument('--ids', type=lambda x: int(x, 0), nargs='+', default=list(MOTOR_IDS),
                        help='要记录的电机 ID，默认 1–8')
    parser.add_argument('--interval', type=float, default=0.1, help='每轮刷新间隔秒数')
    parser.add_argument('--out', default='joint_ranges.json', help='结果输出文件')
    args = parser.parse_args(argv)
    if (args.baud <= 0 or not math.isfinite(args.timeout) or not 0.01 <= args.timeout <= 10 or
            any(not 1 <= x <= 8 for x in args.ids) or
            not math.isfinite(args.interval) or not 0.02 <= args.interval <= 2):
        parser.error('检查波特率、timeout (0.01..10)、ids (1..8)、interval (0.02..2)')

    ids = tuple(dict.fromkeys(args.ids))
    reference = load_reference()
    out_path = Path(args.out)
    extremes = None
    try:
        with OpenArmBus(args.port, args.baud, args.timeout, retries=2) as bus:
            print('记录前检查：', flush=True)
            preflight(bus, ids)
            answer = input('确认所有电机均已失能、可用手自由转动、负载已扶稳。'
                           '输入 TEACH 开始记录：').strip()
            if answer != 'TEACH':
                print('已取消。')
                return 2
            extremes = {i: {'min_deg': None, 'max_deg': None,
                            'min_rad': None, 'max_rad': None} for i in ids}
            try:
                record(bus, ids, reference, args.interval, extremes)
            except KeyboardInterrupt:
                print('\n记录结束，正在保存。', flush=True)
    except KeyboardInterrupt:
        print('\n已中断。', file=sys.stderr)
        return 130
    except (RuntimeError, OSError, ValueError) as exc:
        print(f'错误：{exc}', file=sys.stderr)
        return 1
    if extremes is not None and any(e['min_deg'] is not None for e in extremes.values()):
        result = save(ids, extremes, out_path)
        print(f'\n已保存 {len(result["joints"])} 个关节范围到 {out_path}：', flush=True)
        for mid, r in result['joints'].items():
            print(f'  ID {int(mid):#04x}  min {r["min_deg"]:8.2f}°  max {r["max_deg"]:8.2f}°  '
                  f'（{r["min_rad"]:.4f} .. {r["max_rad"]:.4f} rad）', flush=True)
    else:
        print('未记录到任何角度，未写文件。', flush=True)
    return 0


def cli_main():
    from ..terminal_log import run_logged
    raise SystemExit(run_logged(main))


if __name__ == '__main__':
    cli_main()
