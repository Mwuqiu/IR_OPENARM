#!/usr/bin/env python3
"""独立双夹爪开合诊断：只控制ID8，J1–J7必须失能；本地回车后开始。"""
import argparse
from contextlib import ExitStack
from datetime import datetime
import json
import math
from pathlib import Path
import threading
import time
from types import SimpleNamespace

from serial.tools import list_ports
from ..ports import resolve_dual_ports
from ir_openarm.bus import OpenArmBus
from ir_openarm.vendor.damiao.DM_CAN import DM_variable
from ir_openarm.vr_gripper import checked_feedback, validate_calibration, VRGrippers, DEFAULTS
from ir_openarm.gripper_control import command

from ..paths import config_dir, logs_dir, repo_root as _repo_root, sim_dir as _sim_dir
def bounded_command(q, dq, reference, goal, budget, dt):
    """Bound total predicted PD effort, including damping, without windup."""
    if not all(math.isfinite(x) for x in (q, dq, reference, goal, budget, dt)):
        raise ValueError('non-finite command')
    if not 0 < budget <= .8 or not 0 < dt <= .15:
        raise ValueError('invalid torque budget/control interval')
    # A measured-position lead cap prevents the reference running away if stuck.
    step = max(-.12 * dt, min(.12 * dt, goal - reference))
    cmd = command(q, dq, reference+step, budget)
    return cmd[3], cmd


def arm_states(buses):
    for side, bus in buses.items():
        for motor in range(1, 8):
            row = bus.status(motor, timeout=.025)
            if row is None or row['state_code'] != 0:
                raise RuntimeError(f'{side} J{motor}: 必须失能；本程序不接管机械臂')


def read_gripper(bus, cal, expected):
    row = checked_feedback(bus, expected)
    lo, hi = sorted((cal['open_rad'], cal['closed_rad']))
    if not lo - .02 <= row['angle_rad'] <= hi + .02:
        raise RuntimeError('ID8 outside taught range')
    if abs(row['velocity_rad_s']) > .5:
        raise RuntimeError('ID8 actual speed exceeded')
    return row


def disable_checked(bus):
    # Retry the stop transaction, even if the first disable write fails.
    errors = []
    for _ in range(3):
        try:
            bus.disable(8)
            row = checked_feedback(bus, 0)
            return {'confirmed': True, 'feedback': row}
        except Exception as exc:
            errors.append(str(exc))
    return {'confirmed': False, 'errors': errors}


def move(bus, cal, side, goal, budget, stop, log, label):
    row = read_gripper(bus, cal, 1)
    reference = row['angle_rad']
    start = previous = time.monotonic()
    blocked_since = None
    progress_q = reference
    settled = None
    while not stop.is_set():
        now = time.monotonic()
        dt = max(.001, now - previous)
        if dt > .15:
            raise RuntimeError('gripper control deadline missed')
        previous = now
        row = read_gripper(bus, cal, 1)
        q, dq = row['angle_rad'], row['velocity_rad_s']
        if abs(row['torque_feedback_nm']) > budget + .2:
            raise RuntimeError('ID8 measured torque exceeded test budget + 0.2 Nm')
        reference, cmd = bounded_command(q, dq, reference, goal, budget, dt)
        if time.monotonic() - now > .1:
            raise RuntimeError('gripper command validation deadline missed')
        bus.control_mit(cmd[0], cmd[1], cmd[2], cmd[3], dq=cmd[4], tau=cmd[5])
        log({'kind': 'sample', 'side': side, 'phase': label, 'torque_budget_nm': budget,
             'goal_rad': goal, 'target_rad': reference, 'kp': cmd[1], 'kd': cmd[2],
             'predicted_nm': cmd[1]*(reference-q)-cmd[2]*dq+cmd[5], **row})
        if abs(q - goal) <= .015 and abs(dq) < .03:
            if settled is None: settled = now
            if now - settled >= .2: return 'reached'
        else:
            settled = None
        saturated = abs(reference - q) >= .029 or abs(cmd[1]*(reference-q)) >= budget - .02
        if abs(q - progress_q) >= .003 or not saturated:
            blocked_since, progress_q = None, q
        elif blocked_since is None:
            blocked_since = now
        elif now - blocked_since > .8:
            return 'stalled'
        if now - start > 10:
            return 'timeout'
        stop.wait(max(0., .02 - (time.monotonic() - now)))
    raise KeyboardInterrupt


def exercise(buses, calibration, stop, log):
    results = {}
    for side, bus in buses.items():
        cal = calibration['arms'][side]
        initial = read_gripper(bus, cal, 0)['angle_rad']
        lo, hi = sorted((cal['open_rad'], cal['closed_rad']))
        inset = lambda q: max(lo + .01, min(hi - .01, q))
        selected = None
        results[side] = {'initial_rad': initial, 'attempts': []}
        for budget in (.4, .6, .8):
            if stop.is_set(): raise KeyboardInterrupt
            arm_states(buses)
            read_gripper(bus, cal, 0)
            print(f'{side}：张开测试，力矩上限 {budget:.1f} Nm（空夹爪）。', flush=True)
            try:
                # Every enable attempt is covered by a confirmed disable.
                bus.enable(8)
                outcome = move(bus, cal, side, inset(cal['open_rad']), budget, stop, log, 'open')
                results[side]['attempts'].append({'budget_nm': budget, 'open': outcome})
                if outcome == 'reached':
                    selected = budget
                    for label, goal in [('close', cal['closed_rad']), ('return', initial)]:
                        print(f'{side}：{label}，上限 {budget:.1f} Nm。', flush=True)
                        result = move(bus, cal, side, inset(goal), budget, stop, log, label)
                        results[side][label] = result
                        if result != 'reached': break
                    if all(results[side].get(k) == 'reached' for k in ('close', 'return')):
                        break
            finally:
                disabled = disable_checked(bus)
                log({'kind': 'disable', 'side': side, **disabled})
                if not disabled['confirmed']:
                    raise RuntimeError(f'{side}: 未确认ID8失能，终止整组测试')
            if stop.wait(.5): raise KeyboardInterrupt
        results[side]['selected_budget_nm'] = selected
        results[side]['passed'] = selected is not None and all(
            results[side].get(k) == 'reached' for k in ('close', 'return'))
        print(f'{side} 结果：{json.dumps(results[side], ensure_ascii=False)}', flush=True)
        log({'kind': 'side_result', 'side': side, **results[side]})
    return results


def vr_check(buses, calibration, stop, log):
    """Replay explicitly simulated triggers through the production VRGrippers.

    This sends real ID8 commands; it never impersonates a Quest connection or
    enables/moves any arm joint. One gripper is enabled at a time.
    """
    g = VRGrippers({s:SimpleNamespace(bus=b) for s,b in buses.items()},calibration)
    for side in buses: g.read_side(side,0)
    g.capture()
    results = {}
    for side,bus in buses.items():
        arm_states(buses)
        peer = 'right' if side=='left' else 'left'
        peer_before = read_gripper(buses[peer],calibration['arms'][peer],0)['angle_rad']
        arm = {'engaged':False,'grip_target':0.,'trigger_value':0.,'trigger_input_valid':True}
        phases = {}
        try:
            bus.enable(8)
            for label,trigger in [('neutral',0.),('open',1.),('close',0.),('input_loss',1.)]:
                print(f'模拟VR {side}：{label}（握把未按下）。',flush=True)
                arm['trigger_value']=trigger
                arm['trigger_input_valid']=label!='input_loss'
                start=previous=time.monotonic();settled=None
                frozen=None
                while not stop.is_set():
                    now=time.monotonic();dt=max(.001,now-previous);previous=now
                    if dt>.15:raise RuntimeError('VR replay control deadline missed')
                    g.read_side(side,1)
                    row=g.rows[side]
                    cmd,status=g.prepare(side,'vr',arm,dt,1.)
                    if status['pause']:raise RuntimeError(f'{side}: VR replay paused: {status["pause"]}')
                    bus.control_mit(cmd[0],cmd[1],cmd[2],cmd[3],dq=cmd[4],tau=cmd[5])
                    log({'kind':'sample','source':'simulated_vr_trigger','side':side,'phase':label,
                         'trigger':trigger,'trigger_valid':arm['trigger_input_valid'],
                         'arm_grip':False,**status})
                    if label in ('neutral','input_loss'):
                        if frozen is None:frozen=cmd[3]
                        if label=='input_loss' and abs(cmd[3]-frozen)>.002:
                            raise RuntimeError('invalid trigger moved target')
                        if now-start>.3:break
                    else:
                        cal=calibration['arms'][side]
                        sign=1 if cal['closed_rad']>cal['open_rad'] else -1
                        goal=cal['open_rad']+sign*.01 if trigger else cal['closed_rad']-sign*.01
                        if abs(row['angle_rad']-goal)<.015 and abs(row['velocity_rad_s'])<.03:
                            if settled is None:settled=now
                            if now-settled>.2:break
                        else:settled=None
                    if now-start>10:raise RuntimeError(f'{side}: VR {label} timeout')
                    stop.wait(max(0.,.02-(time.monotonic()-now)))
                if stop.is_set():raise KeyboardInterrupt
                phases[label]='passed'
        finally:
            disabled=disable_checked(bus)
            log({'kind':'disable','side':side,**disabled})
            if not disabled['confirmed']:raise RuntimeError(f'{side}: ID8 disable unconfirmed')
        peer_after=read_gripper(buses[peer],calibration['arms'][peer],0)['angle_rad']
        if abs(peer_after-peer_before)>.01:raise RuntimeError('peer gripper moved during independent trigger test')
        results[side]={'passed':True,'phases':phases,'peer_motion_rad':peer_after-peer_before,
                       'settings':g.settings.copy()}
        log({'kind':'side_result','side':side,**results[side]})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--grippers', type=Path, required=True)
    parser.add_argument('--inspect', action='store_true', help='仅只读预检，不使能、不运动')
    parser.add_argument('--authorized', action='store_true', help='仅在用户明确授权免回车的会话中使用')
    parser.add_argument('--vr-check',action='store_true',help='用模拟扳机驱动正式VR夹爪控制器；只动真机ID8')
    args = parser.parse_args()
    calibration = validate_calibration(json.loads(args.grippers.read_text()))
    ports = resolve_dual_ports(json.loads((config_dir()/'dual_arm_ports.json').read_text()), list(list_ports.comports()))
    for side in ports:
        if any(calibration['arms'][side]['usb_identity'][k] != ports[side][k]
               for k in ('vid', 'pid', 'serial_number', 'location')):
            raise ValueError(f'{side}: gripper USB identity mismatch')
    directory = logs_dir()/'gripper_probe_real'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    directory.mkdir(parents=True)
    print(f'夹爪诊断日志：{directory}', flush=True)
    with (directory/'samples.jsonl').open('x') as output, ExitStack() as stack:
        def log(row):
            output.write(json.dumps({'monotonic_s': time.monotonic(), **row}, ensure_ascii=False, allow_nan=False)+'\n')
            output.flush()
        log({'kind': 'meta', 'calibration': calibration, 'ports': ports,
             'test_mode': 'simulated_vr_trigger' if args.vr_check else 'position_probe',
             'torque_stages_nm': [DEFAULTS['torque_limit_nm']] if args.vr_check else [.4, .6, .8],
             'speed_rad_s': .12, 'read_only': args.inspect,
             'locally_preauthorized': args.authorized})
        buses = {s: stack.enter_context(OpenArmBus(p['device'], timeout=.08, retries=2)) for s,p in ports.items()}
        for side, bus in buses.items():
            for motor in range(1, 9):
                bus.inspect(motor)
                if motor not in bus.known: raise RuntimeError(f'{side} ID{motor}: inspect failed')
            limits = bus.verify_model_limits(8)
            if int(bus.read_param(8, DM_variable.CTRL_MODE) or 0) != 1:
                raise RuntimeError(f'{side}: ID8 requires MIT mode')
            row = read_gripper(bus, calibration['arms'][side], 0)
            log({'kind': 'preflight', 'side': side, 'limits': limits, 'feedback': row})
            print(f'{side} ID8：q={row["angle_rad"]:.5f} rad，失能，量程={limits}', flush=True)
        arm_states(buses)
        if args.inspect: return 0
        print('只动夹爪ID8，双臂J1–J7始终失能。确认空夹爪、手指离开开合机构。', flush=True)
        phases='模拟左右扳机按下、松开、输入失效' if args.vr_check else '依次测试左右张开、闭合、返回'
        print(('已获本轮免回车授权；' if args.authorized else '本地回车后')+
              f'3秒倒计时，{phases}；Ctrl+C中止。', flush=True)
        if not args.authorized and input().strip(): return 0
        stop = threading.Event()
        def local_stop():
            try: input()
            except EOFError: pass
            finally: stop.set()
        if not args.authorized: threading.Thread(target=local_stop, daemon=True).start()
        for n in (3, 2, 1):
            print(f'{n}…尚未使能', flush=True)
            if stop.wait(1): return 0
        arm_states(buses)
        results = (vr_check if args.vr_check else exercise)(buses, calibration, stop, log)
        (directory/'summary.json').write_text(json.dumps(results, ensure_ascii=False, indent=2))
        print('整组结束；两侧夹爪均已回读确认失能。', flush=True)
        return 0 if all(r['passed'] for r in results.values()) else 2


def cli_main():
    from ..terminal_log import run_logged
    raise SystemExit(run_logged(main))


if __name__ == '__main__':
    cli_main()
