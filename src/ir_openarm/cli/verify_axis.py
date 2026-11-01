#!/usr/bin/env python3
"""阶段 4：单轴使能验证。任意指定关节，低 kp、小角度、慢速往返，全程走安全层。

用于真机逐轴整定 kp/kd 与确认方向。安全流程：
  只读确认在线+失能 → 可选量程核准 → 人工确认 → 使能回读 →
  以当前位置为起点，半余弦慢速走 ±angle → 全程检查反馈/跟踪误差 → 失能回读确认。
任何异常立即停止并尝试失能。建议先空载、从腕部轻关节（J5/6/7）开始，再到 J1/2。
"""
import argparse
import math
import json
import os
import sys
import time
from datetime import datetime

from ir_openarm.bus import OpenArmBus
from ir_openarm.config import load_config
from ir_openarm.joint_model import JointModel
from ir_openarm.safety import SafetyMonitor, SafetyError, ArmState, FaultReason
from ir_openarm.vendor.damiao.DM_CAN import DM_variable


def preflight(bus, model, motor_id, verify_limits):
    row = bus.inspect(motor_id)
    if not row['connected'] or row['angle_deg'] is None:
        raise RuntimeError(f'ID {motor_id:#x} 无有效角度反馈；未使能')
    if row['state_code'] != 0:
        raise RuntimeError(f'ID {motor_id:#x} 状态码 {row["state_code"]}，要求失能 0；未使能')
    if verify_limits:
        bus.verify_model_limits(motor_id)   # P 变体核准；失败会抛错
        mode = bus.read_param(motor_id, DM_variable.CTRL_MODE)
        if mode != 1:
            raise RuntimeError(f'ID {motor_id:#x} 控制模式 {mode}，要求 MIT 模式 1；未使能')
    spec = model[motor_id]
    q_joint = spec.motor_to_joint(row['angle_rad'])
    return row, q_joint


def sweep(bus, model, mon, motor_id, kp, kd, start_joint, delta_joint,
          speed_deg_s, period, samples):
    """半余弦从 start 到 start+delta（关节角），全程校验与反馈检查。

    samples: 外部列表，逐点追加 (t, target_deg, actual_deg)，供事后分析与落盘。
    不再逐行打印，避免刷屏。
    """
    spec = model[motor_id]
    distance = abs(delta_joint)
    if distance < 1e-6:
        return
    duration = math.pi * distance / (2 * math.radians(speed_deg_s))
    t0 = time.monotonic()
    nxt = t0
    while True:
        now = time.monotonic()
        progress = min(1.0, (now - t0) / duration)
        blend = (1 - math.cos(math.pi * progress)) / 2
        target_joint = start_joint + delta_joint * blend
        # 安全校验 → 下发电机角
        q_motor = mon.validate_command(motor_id, target_joint)
        bus.control_mit(motor_id, kp, kd, q_motor)
        # 反馈检查
        st = bus.status(motor_id, timeout=0.08)
        reason = mon.check_feedback(
            motor_id,
            st if st is None else {'angle_rad': st['angle_rad'], 'state_code': st['state_code']},
            q_motor)
        if reason is not None:
            raise SafetyError(reason, f'运行中安全故障：{reason.value}')
        if st is not None:
            act_joint = spec.motor_to_joint(st['angle_rad'])
            samples.append((now, math.degrees(target_joint), math.degrees(act_joint)))
        if progress >= 1.0:
            return
        nxt += period
        time.sleep(max(0.0, nxt - time.monotonic()))


LOG_DIR = 'logs'
LATEST = 'logs/verify_axis_latest.txt'


def analyze(samples):
    """从 (t, target, actual) 样本算整定指标。角度单位度。"""
    if not samples:
        return {}
    errs = [abs(a - tg) for _, tg, a in samples]
    acts = [a for _, _, a in samples]
    tgts = [tg for _, tg, a in samples]
    # 稳态滞后：运动段(目标在变)的平均误差；死区：首尾实际差
    n = len(samples)
    return {
        'n': n,
        'max_err': max(errs),
        'mean_err': sum(errs) / n,
        'act_min': min(acts), 'act_max': max(acts),
        'tgt_min': min(tgts), 'tgt_max': max(tgts),
        'range_act': max(acts) - min(acts),
        'range_tgt': max(tgts) - min(tgts),
    }


def write_log(args, spec, q0_rad, samples, fault, disabled_ok):
    os.makedirs(LOG_DIR, exist_ok=True)
    a = analyze(samples)
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    verdict = ('FAULT: ' + str(fault)) if fault else '完成'
    # 覆盖率：实际运动范围 / 目标范围 → 判断是否“跟得动”
    coverage = (a.get('range_act', 0) / a['range_tgt'] * 100) if a.get('range_tgt') else 0
    lines = [
        f'=== verify_axis  ID {args.id:#x}（{spec.name}）  {ts} ===',
        f'参数: kp={args.kp} kd={args.kd} 角度=±{args.angle_deg}° 速度={args.speed_deg_s}°/s '
        f'往返={args.cycles}',
        f'结果: {verdict}；失能确认={"是" if disabled_ok else "否(需复查)"}',
        f'起点关节角: {math.degrees(q0_rad):.2f}°  软限位: '
        f'[{"—" if spec.lower_rad is None else round(math.degrees(spec.lower_rad),1)}, '
        f'{"—" if spec.upper_rad is None else round(math.degrees(spec.upper_rad),1)}]°',
    ]
    if a:
        lines += [
            f'样本数: {a["n"]}',
            f'目标范围: [{a["tgt_min"]:.2f}, {a["tgt_max"]:.2f}]°  跨度 {a["range_tgt"]:.2f}°',
            f'实际范围: [{a["act_min"]:.2f}, {a["act_max"]:.2f}]°  跨度 {a["range_act"]:.2f}°',
            f'跟踪覆盖率: {coverage:.0f}%  (100%=完全跟上；明显<100=kp偏软/卡滞)',
            f'最大误差: {a["max_err"]:.2f}°   平均误差: {a["mean_err"]:.2f}°',
        ]
    text = '\n'.join(lines) + '\n'
    # 明细 JSONL（全部样本），供需要时细看
    detail = os.path.join(LOG_DIR, f'verify_id{args.id}_{ts}.jsonl')
    with open(detail, 'w', encoding='utf-8') as f:
        f.write(json.dumps({'meta': {'id': args.id, 'kp': args.kp, 'kd': args.kd,
                'angle_deg': args.angle_deg, 'fault': str(fault) if fault else None}},
                ensure_ascii=False) + '\n')
        for t, tg, ac in samples:
            f.write(json.dumps({'t': round(t, 4), 'target': round(tg, 3),
                    'actual': round(ac, 3)}, ensure_ascii=False) + '\n')
    text += f'明细: {detail}\n'
    # 摘要写最新文件（我直接读这个）
    with open(LATEST, 'w', encoding='utf-8') as f:
        f.write(text)
    print('\n' + text, flush=True)
    print(f'摘要已写入 {LATEST}', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', required=True)
    parser.add_argument('--id', type=lambda x: int(x, 0), required=True, help='关节电机 ID 1..7')
    parser.add_argument('--angle-deg', type=float, default=5.0, help='单边转角，默认 ±5°')
    parser.add_argument('--kp', type=float, default=3.0, help='MIT 位置增益，从小往上调')
    parser.add_argument('--kd', type=float, default=0.5)
    parser.add_argument('--speed-deg-s', type=float, default=5.0)
    parser.add_argument('--period', type=float, default=0.02, help='控制周期秒')
    parser.add_argument('--cycles', type=int, default=2, help='往返次数')
    parser.add_argument('--skip-limit-check', action='store_true',
                        help='跳过量程/模式核准（P 变体未核准时临时用，自担风险）')
    parser.add_argument('--max-tracking-deg', type=float, default=8.0)
    args = parser.parse_args(argv)
    if not 1 <= args.id <= 7:
        parser.error('--id 仅支持臂关节 1..7（夹爪请用专门流程）')
    if not 0 < args.angle_deg <= 30 or not 0 < args.kp <= 30 or not 0 < args.kd <= 5:
        parser.error('angle-deg (0,30]，kp (0,30]，kd (0,5]')

    _, inventory = load_config()
    model = JointModel.load(inventory)
    mon = SafetyMonitor(model, max_step_rad=math.radians(5),
                        max_tracking_error_rad=math.radians(args.max_tracking_deg))
    try:
        with OpenArmBus(args.port, timeout=0.3, retries=2) as bus:
            row, q0 = preflight(bus, model, args.id, not args.skip_limit_check)
            spec = model[args.id]
            lo = '—' if spec.lower_rad is None else f'{math.degrees(spec.lower_rad):.1f}'
            hi = '—' if spec.upper_rad is None else f'{math.degrees(spec.upper_rad):.1f}'
            print(f'ID {args.id:#x}（{spec.name}）当前关节角 {math.degrees(q0):.2f}°，'
                  f'软限位 [{lo}, {hi}]°，失能、MIT。')
            print(f'将以 kp={args.kp} kd={args.kd} 慢速走 ±{args.angle_deg}°，{args.cycles} 个往返。')
            ans = input(f'确认 ID {args.id:#x} 空间无碰撞、负载已扶稳、急停可用。输入 GO 继续：').strip()
            if ans != 'GO':
                print('已取消，未使能。')
                return 2

            delta = math.radians(args.angle_deg)
            # 目标须在软限位内
            for q in (q0 + delta, q0 - delta):
                if not spec.within_limits(q):
                    raise RuntimeError(f'±{args.angle_deg}° 会超出软限位；减小角度或检查零位')

            bus.enable(args.id)
            time.sleep(0.05)
            st = bus.status(args.id, timeout=0.3)
            if st is None or st['state_code'] != 1:
                bus.disable(args.id)
                raise RuntimeError('使能后未确认 state_code=1；已失能')
            mon.set_state(ArmState.ENABLED)
            mon.reset_tracking()
            mon.validate_command(args.id, q0, seed=True)
            print('已使能，开始往返（数据将写入日志，无需复制控制台）。', flush=True)
            samples = []
            fault = None
            try:
                for c in range(args.cycles):
                    sweep(bus, model, mon, args.id, args.kp, args.kd, q0, delta,
                          args.speed_deg_s, args.period, samples)
                    sweep(bus, model, mon, args.id, args.kp, args.kd, q0 + delta, -delta,
                          args.speed_deg_s, args.period, samples)
                for _ in range(10):  # 回起点保持
                    bus.control_mit(args.id, args.kp, args.kd,
                                    model.joint_to_motor(args.id, q0))
                    time.sleep(0.05)
            except SafetyError as exc:
                fault = exc
            finally:
                bus.disable(args.id)
                time.sleep(0.05)
                fin = bus.status(args.id, timeout=0.3)
                disabled_ok = fin is not None and fin['state_code'] == 0
            write_log(args, spec, q0, samples, fault, disabled_ok)
            return 1 if fault else 0
    except KeyboardInterrupt:
        print('\n已中断，程序已尝试失能。', file=sys.stderr)
        return 130
    except (SafetyError, RuntimeError, OSError, ValueError) as exc:
        print(f'错误：{exc}', file=sys.stderr)
        return 1


def cli_main():
    from ..terminal_log import run_logged
    raise SystemExit(run_logged(main))


if __name__ == '__main__':
    cli_main()
