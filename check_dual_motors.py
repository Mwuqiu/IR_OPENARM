#!/usr/bin/env python3
"""双臂ID 1–8只读检查；仅查询参数/状态，不使能、不失能、不设零、不运动。"""
import argparse
from datetime import datetime
import json
import math
from pathlib import Path
from zoneinfo import ZoneInfo

from serial.tools import list_ports
from ir_openarm.bus import OpenArmBus
from ir_openarm.vendor.damiao.DM_CAN import DM_variable

ROOT = Path(__file__).resolve().parent


def resolve_dual_ports(config, ports):
    """Validate both identities before opening either port; never guess by order."""
    result = {}
    for side in ('left', 'right'):
        identity = config['arms'][side]
        keys = ('vid', 'pid', 'serial_number', 'location')
        if any(identity.get(k) is None for k in keys):
            raise ValueError(f'{side}: USB标识不完整，需包含location')
        matches = [p for p in ports if all(getattr(p, k, None) == identity[k] for k in keys)]
        if len(matches) != 1:
            raise ValueError(f'{side}: USB身份匹配到{len(matches)}个设备，未打开串口；请重新核对接线与配置')
        p = matches[0]
        result[side] = {'device': p.device, **{k: getattr(p, k) for k in keys}}
    if result['left']['device'] == result['right']['device']:
        raise ValueError('左右臂指向同一串口，拒绝连接')
    return result


def inspect_arm(bus):
    rows = []
    for motor_id in range(1, 9):
        row = bus.inspect(motor_id)
        row['joint'] = bus.inventory[motor_id]['joint']
        row['configured_motor_type'] = bus.inventory[motor_id]['type']
        if row['connected']:
            row['ranges'] = {name: bus.read_param(motor_id, register) for name, register in
                             [('pmax', DM_variable.PMAX), ('vmax', DM_variable.VMAX),
                              ('tmax', DM_variable.TMAX), ('ctrl_mode', DM_variable.CTRL_MODE)]}
            expected = bus.controller.Limit_Param[bus.motors[motor_id].MotorType]
            actual = [row['ranges'][k] for k in ('pmax', 'vmax', 'tmax')]
            row['ranges_match_profile'] = all(v is not None and math.isfinite(float(v)) and
                                              abs(float(v)-e) <= .2 for v,e in zip(actual,expected))
        row['read_complete'] = (row['angle_rad'] is not None and row.get('ranges_match_profile',False)
                                and row.get('ranges',{}).get('ctrl_mode') is not None)
        rows.append(row)
        angle = '--' if row['angle_deg'] is None else f"{row['angle_deg']:+.3f}°"
        print(f"  ID {motor_id} {row['joint']:8} {angle:>12} state={row.get('state_code','--')} "
              f"{row['status']} ranges={row.get('ranges')} match={row.get('ranges_match_profile',False)}", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'config/dual_arm_ports.json')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--list-ports', action='store_true')
    args = parser.parse_args()
    ports = list(list_ports.comports())
    if args.list_ports:
        for p in ports:
            print(p.device, p.hwid)
        return 0
    mapping = resolve_dual_ports(json.loads(args.config.read_text()), ports)
    now = datetime.now(ZoneInfo('Asia/Taipei'))
    out = args.out or ROOT/'logs/connections'/f'{now:%Y%m%d_%H%M%S_%f}_dual_motors.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    report = {'started_at':now.isoformat(), 'read_only':True, 'ports':mapping, 'arms':{},
              'note':'Queries only; no enable/disable, set-zero, parameter-write or motion commands. Angles are raw motor feedback, not calibrated model joint angles.'}
    # Check that output can be saved before touching hardware.
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    print('双臂只读检查：每侧7关节+1夹爪，不改变电机使能状态。', flush=True)
    try:
        for side, identity in mapping.items():
            print(f"\n{side.upper()} {identity['device']} USB={identity['location']}", flush=True)
            try:
                with OpenArmBus(identity['device']) as bus:
                    report['arms'][side] = {'motors':inspect_arm(bus)}
            except (OSError, ValueError) as exc:
                report['arms'][side] = {'error':str(exc)}
                print(f'{side}: {exc}', flush=True)
            out.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    finally:
        report['finished_at'] = datetime.now(ZoneInfo('Asia/Taipei')).isoformat()
        report['all_16_read_complete'] = all(len(report['arms'].get(s,{}).get('motors',[])) == 8 and
            all(r['read_complete'] for r in report['arms'][s]['motors']) for s in ('left','right'))
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
        print(f'结果保存：{out}', flush=True)
    return 0 if report['all_16_read_complete'] else 2


if __name__ == '__main__':
    from ir_openarm.terminal_log import run_logged
    raise SystemExit(run_logged(main))
