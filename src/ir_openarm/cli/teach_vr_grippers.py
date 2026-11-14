#!/usr/bin/env python3
"""双夹爪失能示教：手动摆开合端点，仅查询电机，不使能、不失能、不设零。"""
import argparse
from contextlib import ExitStack
from datetime import datetime
import json
from pathlib import Path
import statistics
import time
from zoneinfo import ZoneInfo
from serial.tools import list_ports
from ..ports import resolve_dual_ports
from ir_openarm.bus import OpenArmBus
from ir_openarm.vr_gripper import checked_feedback,validate_calibration
from ir_openarm.vendor.damiao.DM_CAN import DM_variable

from ..paths import config_dir, logs_dir, repo_root as _repo_root, sim_dir as _sim_dir
def require_disabled(buses):
    for side,bus in buses.items():
        for motor in range(1,9):
            row=bus.status(motor,timeout=.025)
            if row is None or row.get('state_code')!=0:
                raise RuntimeError(f'{side} ID{motor}: 必须已失能；本程序不会改变使能状态')


def capture_endpoint(buses,side):
    require_disabled(buses)
    samples=[]
    for _ in range(7):
        row=checked_feedback(buses[side],0)
        if abs(row['velocity_rad_s'])>.03:raise RuntimeError('夹爪仍在运动，请停稳后重新示教')
        samples.append(row['angle_rad']);time.sleep(.025)
    require_disabled(buses)
    if max(samples)-min(samples)>.01:raise RuntimeError('夹爪端点不稳定，请重新示教')
    return {'angle_rad':statistics.median(samples),'samples_rad':samples}


def teach(buses,ports,input_fn=input):
    require_disabled(buses)
    result={'schema':1,'read_only_teaching':True,'timestamp':datetime.now(ZoneInfo('Asia/Taipei')).isoformat(),'arms':{}}
    for side in ('left','right'):
        result['arms'][side]={'side':side,'usb_identity':{k:ports[side][k] for k in ('vid','pid','serial_number','location')},'evidence':{}}
        for endpoint,label in (('open','张开'),('closed','闭合')):
            print(f'{side} 夹爪：请手动放到{label}端，轻放至可用行程，不用力顶机械止挡；停稳后回车采样。其他文字取消。',flush=True)
            if input_fn().strip():raise RuntimeError('用户取消，未保存标定')
            evidence=capture_endpoint(buses,side)
            result['arms'][side][endpoint+'_rad']=evidence['angle_rad']
            result['arms'][side]['evidence'][endpoint]=evidence
            print(f'{side} {label}：{evidence["angle_rad"]:.6f} rad',flush=True)
    return validate_calibration(result)


REBIND_TOLERANCE_RAD=.05


def rebind(buses,ports,old):
    """Keep taught endpoints, move them to the current USB identities.

    Valid only after the arms were re-identified by motor replies (the
    dual_arm_ports.json rebind): each side's disabled ID8 reading must lie
    within its own taught interval, otherwise the gripper was re-zeroed or
    swapped and must be re-taught."""
    old=validate_calibration(old)
    require_disabled(buses)
    result=json.loads(json.dumps(old))
    for side in ('left','right'):
        arm=result['arms'][side]
        evidence=capture_endpoint(buses,side)
        lo,hi=sorted((arm['open_rad'],arm['closed_rad']))
        if not lo-REBIND_TOLERANCE_RAD<=evidence['angle_rad']<=hi+REBIND_TOLERANCE_RAD:
            raise RuntimeError(f'{side} ID8 读数 {evidence["angle_rad"]:.3f} rad 不在示教区间 [{lo:.3f}, {hi:.3f}] 内；请重新示教')
        arm.setdefault('evidence',{})['rebind']={'previous_usb_identity':arm['usb_identity'],'reading':evidence,
            'timestamp':datetime.now(ZoneInfo('Asia/Taipei')).isoformat()}
        arm['usb_identity']={k:ports[side][k] for k in ('vid','pid','serial_number','location')}
    return validate_calibration(result)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=config_dir()/'vr_grippers_taught.json')
    p.add_argument('--rebind',type=Path,help='不重新示教：把该标定的端点绑定到当前 USB 位置（要求各侧 ID8 读数在其示教区间内）')
    args=p.parse_args()
    if args.out.exists():raise ValueError(f'文件已存在，保留旧标定；请用--out指定新文件：{args.out}')
    ports=resolve_dual_ports(json.loads((config_dir()/'dual_arm_ports.json').read_text()),list(list_ports.comports()))
    print('先结束VR/补偿进程并确认双臂失能、可靠承托。示教过程全程只读，不会启动电机。',flush=True)
    with ExitStack() as stack:
        buses={side:stack.enter_context(OpenArmBus(port['device'],timeout=.08,retries=2)) for side,port in ports.items()}
        for side,bus in buses.items():
            for motor in range(1,9):
                row=bus.inspect(motor)
                if not row.get('connected') or motor not in bus.known:raise RuntimeError(f'{side} ID{motor} inspect failed')
            bus.verify_model_limits(8)
            if int(bus.read_param(8,DM_variable.CTRL_MODE) or 0)!=1:raise RuntimeError(f'{side} ID8 requires MIT mode')
        calibration=rebind(buses,ports,json.loads(args.rebind.read_text())) if args.rebind else teach(buses,ports)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('x') as output:json.dump(calibration,output,indent=2,ensure_ascii=False,allow_nan=False)
    print(f'左右夹爪示教已保存：{args.out.resolve()}。全程未使能/失能/设零/发送运动目标。',flush=True)
    return 0


def cli_main():
    from ..terminal_log import run_logged
    raise SystemExit(run_logged(main))


if __name__ == '__main__':
    cli_main()
