#!/usr/bin/env python3
"""DM4310 ID1 bounded rotation test; optional explicit segmented zeroing."""
import argparse
import json
import math
from pathlib import Path
import threading
import time
from datetime import datetime

from ir_openarm.bus import OpenArmBus
from ir_openarm.vendor.damiao.DM_CAN import DM_variable


def endpoints(q, pmax, direction=1, turns=2):
    if direction not in (-1, 1):
        raise ValueError('direction must be -1 or 1')
    if not math.isfinite(turns) or not 0 < turns <= 3:
        raise ValueError("turns must be in (0, 3]")
    end = q+direction*turns*2*math.pi
    if not all(-pmax+.1 < x < pmax-.1 for x in (q, end)):
        raise ValueError('当前位置无法按指定方向在量程内完成指定圈数；未使能，不自动设零或反转方向')
    return q, end


def reset_stopped_zero(bus, read, write):
    """Explicit coordinate change only while disabled and continuously stationary."""
    for _ in range(10):
        state = read(0)
        if abs(state['velocity_rad_s']) > .05:
            raise RuntimeError('设零前电机未停稳，取消')
        time.sleep(.05)
    before = state['angle_rad']
    bus.set_zero(1)
    time.sleep(.1)
    state = read(0)
    write({'kind': 'explicit_zero', 'before_rad': before, 'after': state})
    if abs(state['angle_rad']) > math.radians(1) or abs(state['velocity_rad_s']) > .05:
        raise RuntimeError('设零回读或停止速度验证失败')
    return state


def profile(t, duration, a, b):
    u = max(0., min(1., t/duration))
    return (a+(b-a)*(10*u**3-15*u**4+6*u**5),
            (b-a)*(30*u**2-60*u**3+30*u**4)/duration)


def velocity_step(q, endpoint, previous_speed, dt):
    """Feedback-distance planner, capped at 135deg/s and 0.6rad/s²."""
    error = endpoint-q
    magnitude = min(math.radians(135), math.sqrt(2*.6*abs(error)), 8*abs(error))
    desired = math.copysign(magnitude, error)
    change = .6*min(.15, max(0., dt))
    return max(previous_speed-change, min(previous_speed+change, desired))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--direction', choices=['positive', 'negative'], default='positive', help='首次旋转方向')
    parser.add_argument('--speed-multiplier', type=float, choices=[1., 3.], default=3.)
    parser.add_argument('--velocity-control', action='store_true', help='MIT Kp=0速度控制，三倍位置轨迹速度的两倍；主机角度闭环用于两圈终点修正')
    parser.add_argument('--turns', type=float, default=2, help='每程圈数，最多3圈')
    parser.add_argument('--one-way', action='store_true', help='单向到点停止，不返回')
    parser.add_argument('--segment-zero', action='store_true',
                        help='显式允许改变零点：每段最多1.5圈，段间停稳失能再设零，仅用于单向速度控制')
    parser.add_argument('--probe', action='store_true', help='仅查询反馈，不使能')
    args = parser.parse_args()
    if not math.isfinite(args.turns) or not 0 < args.turns <= 3:
        parser.error('--turns 必须在 (0,3]')
    if args.segment_zero and not (args.one_way and args.velocity_control):
        parser.error('--segment-zero 需要 --one-way --velocity-control')
    segment_count = math.ceil(args.turns / 1.5) if args.segment_zero else 1
    leg_turns = args.turns / segment_count
    direction = 1 if args.direction == 'positive' else -1
    duration = 60/args.speed_multiplier
    if args.velocity_control:
        duration = 12.
    duration *= args.turns / 2
    root = Path(__file__).resolve().parent
    path = root/'logs'/'motor_turns'/f'{datetime.now().astimezone():%Y%m%d_%H%M%S_%f}.jsonl'
    path.parent.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    attempted = False
    kp, kd = 8., .4
    if args.velocity_control:
        kp, kd = 0., 1.5
    print('仅用于已固定、空载、允许连续旋转的独立DM4310，ID1。不是机械臂J1测试。')
    print(f'首次方向{args.direction}转{args.turns*360:g}°，'
          f'{"到点停止、不返回" if args.one_way else "反向回起点"}；'
          f'每程约{duration:.0f}秒，目标峰值{135 if args.velocity_control else 22.5*args.speed_multiplier:.1f}°/s。中途回车/Ctrl+C停止并失能。')
    if args.velocity_control:
        print('MIT速度环：Kp=0、Kd=1.5；按实际剩余角度规划，加速度限制0.6rad/s²；不修改固件模式。')
    if args.segment_zero:
        print(f'明确改变电机零点：开始前及段间停稳、失能后设零；共{segment_count}段，每段{leg_turns:g}圈。原零点会丢失。')
    print(f'逐帧日志：{path}')
    with path.open('x') as log, OpenArmBus('openarm', timeout=.08, retries=2,
                                          type_overrides={1: 'DM4310'}) as bus:
        def write(row):
            log.write(json.dumps(row, ensure_ascii=False)+'\n')
            log.flush()
        def read(expected):
            row = bus.status(1, timeout=.08)
            if row is None or row['state_code'] != expected:
                raise RuntimeError(f'电机反馈/状态异常：{row}')
            if not all(math.isfinite(row[k]) for k in ('angle_rad', 'velocity_rad_s', 'torque_feedback_nm', 'feedback_monotonic_s')):
                raise RuntimeError('非有限反馈')
            if time.monotonic()-row['feedback_monotonic_s'] > .1:
                raise RuntimeError('反馈超时')
            return row
        row = bus.inspect(1)
        if 1 not in bus.known or row.get('angle_rad') is None:
            raise RuntimeError('未识别到电机')
        limits = bus.verify_model_limits(1)
        if bus.read_param(1, DM_variable.CTRL_MODE) != 1:
            raise RuntimeError('要求MIT模式，不自动修改模式')
        initial = read(0)
        print(f'只读反馈：{initial}，量程：{limits}', flush=True)
        if args.probe:
            return 0
        endpoints(0. if args.segment_zero else initial['angle_rad'], limits[0], direction, leg_turns)
        print(f'ID1，DM4310量程核对通过，当前{initial["angle_deg"]:.2f}°。按回车确认开始，其他文字取消：')
        if input().strip():
            return 2
        print('3秒后开始，请远离输出轴。', flush=True)
        time.sleep(3)
        initial = read(0)
        if abs(initial['velocity_rad_s']) > .05:
            raise RuntimeError('电机仍在运动，未使能')
        if args.segment_zero:
            initial = reset_stopped_zero(bus, read, write)
        q0, q1 = endpoints(initial['angle_rad'], limits[0], direction, leg_turns)
        write({'kind': 'meta', 'id': 1, 'motor_type': 'DM4310', 'limits': limits,
               'start_rad': q0, 'turnaround_rad': q1, 'kp': kp, 'kd': kd,
               'leg_duration_s': duration, 'speed_multiplier': args.speed_multiplier,
               'turns': args.turns, 'one_way': args.one_way, 'segment_zero': args.segment_zero,
               'segment_count': segment_count})
        write({'kind': 'control_mode', 'mode': 'mit_velocity_distance_planner_v2' if args.velocity_control else 'mit_position'})
        error = None
        disabled = False
        try:
            attempted = True
            bus.enable(1)
            read(1)
            def waiter():
                try:
                    input()
                except EOFError:
                    pass
                stop.set()
            threading.Thread(target=waiter, daemon=True).start()
            previous = time.monotonic()
            first = '正转' if direction == 1 else '反转'
            second = '反转' if direction == 1 else '正转'
            legs = [(first+f'{args.turns:g}圈', q0, q1)]
            if not args.one_way:
                legs.append((second+'回起点', q1, q0))
            if args.segment_zero:
                legs = [(first+f'第{i+1}/{segment_count}段 {leg_turns:g}圈', q0, q1)
                        for i in range(segment_count)]
            for leg_index, (name, a, b) in enumerate(legs):
                if stop.is_set():
                    raise RuntimeError('操作者停止')
                if args.segment_zero and leg_index:
                    bus.disable(1)
                    initial = reset_stopped_zero(bus, read, write)
                    a, b = endpoints(initial['angle_rad'], limits[0], direction, leg_turns)
                    if stop.is_set():
                        raise RuntimeError('操作者停止')
                    bus.enable(1)
                    read(1)
                previous = time.monotonic()
                print(name, flush=True)
                start = time.monotonic()
                last_report = -1
                settled_since = None
                commanded_speed = 0.
                while True:
                    tick = time.monotonic()
                    if stop.is_set():
                        raise RuntimeError('操作者停止')
                    if tick-previous > .15:
                        raise RuntimeError('控制周期超时')
                    dt = tick-previous
                    previous = tick
                    elapsed = tick-start
                    target, speed = profile(elapsed, duration, a, b)
                    state = read(1)
                    q, dq = state['angle_rad'], state['velocity_rad_s']
                    if abs(q) >= limits[0]-.05:
                        raise RuntimeError(f'位置量程保护：实际{math.degrees(q):.2f}°')
                    speed_limit = 3.2 if args.velocity_control else 1.6 if args.speed_multiplier == 3 else .65
                    if abs(dq) > speed_limit:
                        raise RuntimeError(f'超速保护：实际{math.degrees(dq):.2f}°/s，上限{math.degrees(speed_limit):.2f}°/s')
                    if args.velocity_control:
                        if q < min(a,b)-math.radians(10) or q > max(a,b)+math.radians(10):
                            raise RuntimeError(f'往返行程保护：实际{math.degrees(q):.2f}°越过端点10°')
                        speed = velocity_step(q, b, commanded_speed, dt)
                        commanded_speed = speed
                        # Kp is zero: no moving time-position target exists here.
                        target = b
                    elif abs(q-target) > math.radians(10):
                        raise RuntimeError(f'位置跟踪误差保护：误差{math.degrees(target-q):.2f}°，上限10°')
                    estimate = kp*(target-q)+kd*(speed-dq)
                    if abs(estimate) > .8 or abs(state['torque_feedback_nm']) > 1.:
                        raise RuntimeError(f'力矩保护：预测{estimate:.3f}Nm（上限0.8），反馈{state["torque_feedback_nm"]:.3f}Nm（上限1.0）；预测检查不等同于硬件力矩限制')
                    bus.control_mit(1, kp, kd, target, dq=speed)
                    write({'kind': 'sample', 'phase': name, 't': elapsed, 'target_rad': target,
                           'target_dq': speed, 'estimate_nm': estimate, **state})
                    if int(elapsed/3) != last_report:
                        last_report = int(elapsed/3)
                        print(f'目标{math.degrees(target-q0):.1f}°，实际相对起点{math.degrees(q-q0):.1f}°', flush=True)
                    if args.velocity_control or elapsed >= duration:
                        if abs(q-b) <= math.radians(2) and abs(dq) <= .05:
                            if settled_since is None:
                                settled_since = tick
                            if tick-settled_since >= .5:
                                break
                        else:
                            settled_since = None
                        if elapsed > (30*args.turns/2 if args.velocity_control else duration+4):
                            raise RuntimeError(f'终点等待仍未通过位置/停止速度验证，误差{math.degrees(b-q):.2f}°')
                    time.sleep(max(0., .02-(time.monotonic()-tick)))
        except BaseException as exc:
            error = f'{type(exc).__name__}: {exc}'
            raise
        finally:
            try:
                if attempted:
                    bus.disable(1)
                    final = read(0)
                    disabled = True
                    print(f'ID1已确认失能，最终角度{final["angle_deg"]:.2f}°。', flush=True)
            finally:
                write({'kind': 'end', 'error': error, 'disabled_confirmed': disabled,
                       'complete': error is None and disabled})
                if attempted and not disabled:
                    print('未确认失能，请立即按硬件停止流程处理！', flush=True)
    return 0


def cli_main():
    from ..terminal_log import run_logged
    raise SystemExit(run_logged(main))


if __name__ == '__main__':
    cli_main()
