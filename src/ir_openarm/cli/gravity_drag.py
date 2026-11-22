#!/usr/bin/env python3
"""单臂可拖动重力补偿：Kp=0，仅阻尼和渐入重力前馈；保持本地确认及保护。"""
import argparse
from datetime import datetime
import json
import math
import time
from pathlib import Path
from zoneinfo import ZoneInfo
from serial.tools import list_ports
from ..paths import repo_root as _repo_root, sim_dir as _sim_dir, config_dir, logs_dir
from ir_openarm.ports import resolve_dual_ports
from ir_openarm.drag_session import GravityDragSession
from ir_openarm.safety import ArmState
from ir_openarm.bus import OpenArmBus
from ir_openarm.identification import IDS, IdentificationSession, collect, settings



def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=config_dir()/'gravity_drag_right.json')
    p.add_argument('--inspect',action='store_true',help='只读预检，不使能')
    args=p.parse_args()
    c=settings(args.config)
    mapping=resolve_dual_ports(json.loads((config_dir()/'dual_arm_ports.json').read_text()),list(list_ports.comports()))
    side=c['side']
    print(f'{side} {mapping[side]["device"]}: DRAG / Kp=0 / scale={c["gravity_scale"]} / speed=observe / limits={c.get("limit_policy", "stop")}',flush=True)
    passive=sorted(c.get('passive_joints', []))
    passive_text='；'+', '.join(f'J{i}' for i in passive)+' 不使能：靠机械限位承力' if passive else ''
    print('速度仅记录，不因超速退出；'+('软件限位仅警告，继续补偿。' if c.get('limit_policy') == 'warn' else '软件限位越界会停止。')+passive_text+'；夹爪ID8保持失能。',flush=True)
    with OpenArmBus(mapping[side]['device'],timeout=.08,retries=2) as bus:
        session=GravityDragSession(bus,c)
        if args.inspect:
            state=session.preflight()
            print(json.dumps({'read_only':True,'side':side,'pose_diagnostics':session.pose_diagnostics(state),
                              'gravity_nm':session.gravity.torque({i:r['q_rad'] for i,r in state.items()})},ensure_ascii=False,indent=2))
            return 0
        stamp=datetime.now(ZoneInfo('Asia/Taipei')).strftime('%Y%m%d_%H%M%S_%f')
        path=logs_dir()/'identification'/f'drag_{side}_{stamp}.jsonl'
        collect(session,path,'drag',f'{side}_drag_postzero','validation',
                '手动拖动观察，含人手外力；不用于无接触重力拟合')
        print(f'已确认失能，日志：{path}',flush=True)
    return 0


def cli_main():
    from ..terminal_log import run_logged
    raise SystemExit(run_logged(main))


if __name__ == '__main__':
    cli_main()
