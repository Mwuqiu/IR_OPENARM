#!/usr/bin/env python3
"""双臂重力+阻尼拖动：一次确认、共同渐入、任一侧故障共同失能。"""
import argparse
from contextlib import ExitStack
from datetime import datetime
import json
import math
from pathlib import Path
import threading
import time
from zoneinfo import ZoneInfo
from serial.tools import list_ports
from ..ports import resolve_dual_ports
from ..paths import config_dir, logs_dir, repo_root as _repo_root, sim_dir as _sim_dir
from ..drag_session import GravityDragSession
from ir_openarm.bus import OpenArmBus
from ir_openarm.identification import IDS, fingerprint, settings

SIDES = ('left', 'right')


def collect_dual(sessions, path, ports=None, stop=None, confirm=input,
                 countdown_s=1., watch_input=True):
    """One owner for both buses; cleanup every joint even after partial enable."""
    if set(sessions) != set(SIDES):
        raise ValueError('requires left and right sessions')
    for side, s in sessions.items():
        if s.config['side'] != side or s.limit_policy != 'warn':
            raise ValueError('requires matching side and warning-only gravity drag')
    stop = stop or threading.Event()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    attempted, error, samples, frames = False, None, 0, {}
    disabled, disable_errors = {}, []
    period = 1/min(s.config['requested_hz'] for s in sessions.values())
    deadline = min(s.config['max_cycle_s'] for s in sessions.values())
    meta = {'kind':'meta', 'mode':'dual_drag', 'timestamp':time.time(),
            'ports':ports, 'config':{k:s.config for k,s in sessions.items()},
            'load_note':'手动拖动含人手外力，不用于无接触重力拟合',
            'files':fingerprint([Path(__file__), Path(__file__).with_name('gravity_drag.py'),
                                _sim_dir()/'openarm_v2_dual.xml', config_dir()/'robot.json',
                                *[p for s in sessions.values() for p in s.mapping_paths]]),
            'joint_mapping':{side:{str(i):{'direction':s.model[i].direction,
                'offset_rad':s.model[i].offset_rad,'limits':s.ranges[i]} for i in IDS}
                for side,s in sessions.items()}}
    # Create log before hardware operations; preflight failure is also audited.
    with path.open('x') as out:
        def write(row):
            out.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n');out.flush()
        write(meta)
        try:
            for side in SIDES:
                frames[side] = sessions[side].preflight()
            write({'kind':'preflight','frames':frames})
            passive=sorted(set().union(*(s.passive_joints for s in sessions.values())))
            passive_text='；'+', '.join(f'J{i}' for i in passive)+' 不使能：靠机械限位承力' if passive else ''
            print('双臂Kp=0，仅重力+阻尼'+passive_text+'；速度只记录、软件限位只警告；两侧夹爪ID8均不使能。',flush=True)
            for side,s in sessions.items():
                print(f'{side} J1–J7重力比例：{s.config.get("gravity_scales",[s.config["gravity_scale"]]*7)}',flush=True)
            print('请同时可靠承托双臂，持续至record；补偿未标定，不保证松手悬停。',flush=True)
            print('一次回车确认将使能双臂，3秒倒计时；其他文字/Ctrl+C取消。运行中回车停止两侧。',flush=True)
            if confirm().strip():
                raise RuntimeError('cancelled before enabling')
            for n in (3,2,1):
                if stop.is_set():
                    raise RuntimeError('operator stop before enabling')
                print(f'{n}…',flush=True);time.sleep(countdown_s)
            for side in SIDES:
                frames[side] = sessions[side].read_frame(0)
                sessions[side].check_pose(frames[side])
            if stop.is_set():
                raise RuntimeError('operator stop before enabling')
            write({'kind':'enable_start','timestamp':time.time(),'frames':frames})
            attempted = True
            for side in SIDES:
                sessions[side].enable()
            if watch_input:
                def waiter():
                    try:
                        input()
                    except EOFError:
                        pass
                    finally:
                        stop.set()
                threading.Thread(target=waiter,daemon=True).start()
            t0 = last = time.monotonic()
            previous_phase = None
            startup = max(s.config['ramp_s']+s.config['settle_s'] for s in sessions.values())
            duration = max(s.config['record_s'] for s in sessions.values())
            while not stop.is_set():
                tick = time.monotonic();elapsed = tick-t0
                if tick-last > deadline:
                    raise RuntimeError('dual control-cycle deadline missed')
                last = tick
                frames = {}
                for side in SIDES:
                    frames[side] = sessions[side].read_frame(1)
                if time.monotonic()-tick > deadline:
                    raise RuntimeError('dual feedback cycle took too long')
                phase = ('ramp' if elapsed < max(s.config['ramp_s'] for s in sessions.values()) else
                         'settle' if elapsed < startup else
                         'record' if elapsed < startup+duration else 'await_support')
                if phase != previous_phase:
                    print('阶段：'+phase+{'ramp':'；继续承托双臂。','settle':'；继续承托观察。',
                        'record':'；渐入完成，可以慢速拖动。',
                        'await_support':'；继续补偿，请承托双臂后回车共同失能。'}[phase],flush=True)
                    previous_phase=phase
                if stop.is_set():
                    break
                rows, pending={}, {}
                for side in SIDES:
                    s=sessions[side]
                    scale=s.config['gravity_scale']*.5*(1-math.cos(math.pi*min(1.,elapsed/s.config['ramp_s'])))
                    pending[side],rows[side]=s.prepare_frame(frames[side],scale)
                if time.monotonic()-tick > deadline:
                    raise RuntimeError('dual frame validation took too long')
                if stop.is_set():
                    break
                for side in SIDES:
                    sessions[side].send_prepared(pending[side])
                write({'kind':'sample','t_s':elapsed,'phase':phase,
                       'cycle_s':time.monotonic()-tick,'arms':rows})
                samples+=1
                time.sleep(max(0.,period-(time.monotonic()-tick)))
        except BaseException as exc:
            error=f'{type(exc).__name__}: {exc}'
        finally:
            # All disable attempts precede readback; a bad side cannot skip its peer.
            if attempted:
                for side in SIDES:
                    for i in IDS:
                        try:
                            sessions[side].bus.disable(i)
                        except Exception as exc:
                            disable_errors.append(f'{side} J{i}: {exc}')
                for side in SIDES:
                    try:
                        disabled[side]=sessions[side].read_frame(0)
                    except Exception as exc:
                        disable_errors.append(f'{side} 失能回读: {exc}')
            confirmed=not attempted or len(disabled)==2
            write({'kind':'end','complete':error is None and confirmed,
                   'error':error,'fault_frame':frames if error else None,
                   'enable_attempted':attempted,'disabled_confirmed':confirmed,
                   'disabled_feedback':disabled,'disable_errors':disable_errors,'samples':samples})
    if not confirmed:
        raise RuntimeError(f'未确认双臂全失能，请承托并按硬件停止流程处理：{disable_errors}；{path}')
    if error:
        raise RuntimeError(f'{error}；双臂未使能或已确认失能；日志：{path}')
    print(f'双臂均已确认失能。日志：{path}',flush=True)
    return path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inspect',action='store_true',help='仅双臂只读预检，不使能')
    args=p.parse_args()
    configs={side:settings(config_dir()/f'gravity_drag_{side}.json') for side in SIDES}
    ports=resolve_dual_ports(json.loads((config_dir()/'dual_arm_ports.json').read_text()),list(list_ports.comports()))
    with ExitStack() as stack:
        sessions={side:GravityDragSession(stack.enter_context(OpenArmBus(ports[side]['device'],timeout=.08,retries=2)),configs[side]) for side in SIDES}
        if args.inspect:
            for side,s in sessions.items():
                state=s.preflight()
                print(json.dumps({'side':side,'port':ports[side],'read_only':True,
                    'state':state,'pose_diagnostics':s.pose_diagnostics(state)},ensure_ascii=False),flush=True)
            return 0
        stamp=datetime.now(ZoneInfo('Asia/Taipei')).strftime('%Y%m%d_%H%M%S_%f')
        collect_dual(sessions,logs_dir()/'identification'/f'drag_dual_{stamp}.jsonl',ports)
    return 0


def cli_main():
    from ..terminal_log import run_logged
    raise SystemExit(run_logged(main))


if __name__ == '__main__':
    cli_main()
