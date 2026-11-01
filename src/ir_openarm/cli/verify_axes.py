#!/usr/bin/env python3
"""阶段 4 批量版：一次确认，逐轴自动验证多个关节。

安全策略不变——始终“一次只使能一个轴”，逐轴依次：preflight → 使能回读 →
慢速 ±angle 往返 → 失能确认 → 下一个。任一轴异常立即停止整批并失能。
相比 verify_axis.py 只是省去反复输命令/输 GO：一次 GO 确认后自动跑完指定各轴。

默认 kp/kd 按型号给（腕部 DM4310 / 中段 DM4340 / 大臂 DM8009），可用 --kp/--kd 统一覆盖。
每轴结果写 logs/，汇总写 logs/verify_axes_latest.txt。
"""
import argparse
import math
import os
import sys
import time
from datetime import datetime

from ir_openarm.bus import OpenArmBus
from ir_openarm.config import load_config
from ir_openarm.joint_model import JointModel
from ir_openarm.safety import SafetyMonitor, SafetyError, ArmState
from .verify_axis import preflight, sweep, analyze

LOG_DIR = 'logs'
SUMMARY = 'logs/verify_axes_latest.txt'

# 按型号的保守默认增益（单轴 ±5° 慢速够用；整臂精调留给加重力补偿后）
DEFAULT_GAINS = {
    'DM4310': (20.0, 0.8),
    'DM4340': (40.0, 1.5),
    'DM8009': (60.0, 2.0),
}


def run_axis(bus, model, mon, motor_id, kp, kd, angle_deg, speed, period, cycles):
    """单轴：使能→往返→失能。返回 (samples, fault, disabled_ok, q0_deg)。"""
    row, q0 = preflight(bus, model, motor_id, verify_limits=True)
    spec = model[motor_id]
    delta = math.radians(angle_deg)
    for q in (q0 + delta, q0 - delta):
        if not spec.within_limits(q):
            raise RuntimeError(f'ID {motor_id:#x} ±{angle_deg}° 超出软限位；检查零位或减小角度')
    bus.enable(motor_id)
    time.sleep(0.05)
    st = bus.status(motor_id, timeout=0.3)
    if st is None or st['state_code'] != 1:
        bus.disable(motor_id)
        raise RuntimeError(f'ID {motor_id:#x} 使能后未确认 state_code=1；已失能')
    mon.set_state(ArmState.ENABLED)
    mon.reset_tracking()
    mon.validate_command(motor_id, q0, seed=True)
    samples = []
    fault = None
    try:
        for _ in range(cycles):
            sweep(bus, model, mon, motor_id, kp, kd, q0, delta, speed, period, samples)
            sweep(bus, model, mon, motor_id, kp, kd, q0 + delta, -delta, speed, period, samples)
        for _ in range(10):
            bus.control_mit(motor_id, kp, kd, model.joint_to_motor(motor_id, q0))
            time.sleep(0.05)
    except SafetyError as exc:
        fault = exc
    finally:
        bus.disable(motor_id)
        time.sleep(0.05)
        fin = bus.status(motor_id, timeout=0.3)
        disabled_ok = fin is not None and fin['state_code'] == 0
    return samples, fault, disabled_ok, math.degrees(q0)


def fmt_axis(motor_id, spec, kp, kd, q0_deg, samples, fault, disabled_ok):
    a = analyze(samples)
    cov = (a.get('range_act', 0) / a['range_tgt'] * 100) if a.get('range_tgt') else 0
    status = ('FAULT:' + fault.reason.value) if fault else ('OK' if cov >= 85 else '偏软')
    line = (f'ID {motor_id:#x}({spec.name}) kp={kp} kd={kd} | {status} | '
            f'覆盖率{cov:.0f}% 最大误差{a.get("max_err",0):.2f}° 平均{a.get("mean_err",0):.2f}° | '
            f'起点{q0_deg:.1f}° 失能确认{"是" if disabled_ok else "否"}')
    return line, cov, a, status


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', required=True)
    parser.add_argument('--ids', type=lambda x: int(x, 0), nargs='+', required=True,
                        help='要依次验证的关节 ID，如 --ids 5 6 7')
    parser.add_argument('--angle-deg', type=float, default=5.0)
    parser.add_argument('--kp', type=float, default=None, help='统一覆盖所有轴的 kp；默认按型号')
    parser.add_argument('--kd', type=float, default=None)
    parser.add_argument('--speed-deg-s', type=float, default=5.0)
    parser.add_argument('--period', type=float, default=0.02)
    parser.add_argument('--cycles', type=int, default=2)
    parser.add_argument('--max-tracking-deg', type=float, default=8.0)
    parser.add_argument('--pause', type=float, default=1.5,
                        help='每轴之间停顿秒数，便于观察与扶稳')
    args = parser.parse_args(argv)
    if any(not 1 <= i <= 7 for i in args.ids):
        parser.error('--ids 仅支持臂关节 1..7')
    if not 0 < args.angle_deg <= 30:
        parser.error('angle-deg (0,30]')

    _, inventory = load_config()
    model = JointModel.load(inventory)
    mon = SafetyMonitor(model, max_step_rad=math.radians(5),
                        max_tracking_error_rad=math.radians(args.max_tracking_deg))

    # 预览每轴将用的增益
    print('将依次验证以下轴（始终一次只使能一个）：')
    plan = {}
    for i in args.ids:
        typ = inventory[i]['type']
        kp, kd = DEFAULT_GAINS.get(typ, (20.0, 0.8))
        if args.kp is not None:
            kp = args.kp
        if args.kd is not None:
            kd = args.kd
        plan[i] = (kp, kd)
        print(f'  ID {i:#x}  {model[i].name}  型号 {typ}  kp={kp} kd={kd}')
    print(f'每轴 ±{args.angle_deg}°，{args.cycles} 往返，轴间停顿 {args.pause}s。')
    ans = input('确认所有列出关节的运动空间无碰撞、机构扶稳、急停可用。输入 GO ALL 继续：').strip()
    if ans != 'GO ALL':
        print('已取消，未使能任何轴。')
        return 2

    os.makedirs(LOG_DIR, exist_ok=True)
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    results = []
    try:
        with OpenArmBus(args.port, timeout=0.3, retries=2) as bus:
            for idx, i in enumerate(args.ids):
                kp, kd = plan[i]
                print(f'\n[{idx+1}/{len(args.ids)}] 验证 ID {i:#x}（{model[i].name}）kp={kp} kd={kd} …',
                      flush=True)
                samples, fault, disabled_ok, q0_deg = run_axis(
                    bus, model, mon, i, kp, kd, args.angle_deg,
                    args.speed_deg_s, args.period, args.cycles)
                line, cov, a, status = fmt_axis(i, model[i], kp, kd, q0_deg,
                                                samples, fault, disabled_ok)
                print('  ' + line, flush=True)
                results.append(line)
                # 明细落盘
                import json
                with open(os.path.join(LOG_DIR, f'verify_id{i}_{ts}.jsonl'), 'w',
                          encoding='utf-8') as f:
                    f.write(json.dumps({'id': i, 'kp': kp, 'kd': kd,
                            'fault': str(fault) if fault else None}, ensure_ascii=False) + '\n')
                    for t, tg, ac in samples:
                        f.write(json.dumps({'t': round(t, 4), 'target': round(tg, 3),
                                'actual': round(ac, 3)}, ensure_ascii=False) + '\n')
                if fault is not None:
                    print(f'  ID {i:#x} 触发安全故障，停止整批。', file=sys.stderr)
                    break
                if idx < len(args.ids) - 1:
                    time.sleep(args.pause)
    except KeyboardInterrupt:
        print('\n已中断，程序已尝试失能。', file=sys.stderr)
    except (SafetyError, RuntimeError, OSError, ValueError) as exc:
        print(f'错误：{exc}', file=sys.stderr)
    finally:
        summary = f'=== verify_axes  {ts} ===\n' + '\n'.join(results) + '\n'
        with open(SUMMARY, 'w', encoding='utf-8') as f:
            f.write(summary)
        print('\n' + summary)
        print(f'汇总已写入 {SUMMARY}', flush=True)
    return 0


def cli_main():
    from ..terminal_log import run_logged
    raise SystemExit(run_logged(main))


if __name__ == '__main__':
    cli_main()
