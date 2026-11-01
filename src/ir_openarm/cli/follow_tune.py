#!/usr/bin/env python3
"""PID 自动扫描调参：对指定轴跑复杂轨迹（抬起→两个余弦→放下），
用多组 kp/kd 各跑一遍，记录 target/actual，算跟踪指标并排名。

每组参数在运动中固定不变（安全），自动遍历，省去手改。重力补偿托住重量，
只扫 kp/kd 的跟踪表现。其余轴使能保持当前位置（悬停）把整臂稳住。

无窗口（专注出数据，跑得快）；重力补偿仍需 mujoco（.venv 自带无头版）。
数据写 logs/tune_<时间>.json，汇总打印排名。

用法（先摆安全姿态：J4 弯一点、初始 >0、留出 +抬升 空间；手扶、急停）：
  .venv/bin/python follow_tune.py --port /dev/cu.usbmodem00000000050C1 --axis 4
"""
import argparse
import json
import math
import os
import sys
import time
from datetime import datetime

from ir_openarm.bus import OpenArmBus
from ir_openarm.config import load_config
from ir_openarm.joint_model import JointModel
from ir_openarm.gravity import GravityModel

ARM_IDS = tuple(range(1, 8))
LOG_DIR = 'logs'

# 默认扫描的 kp/kd 组合（有重力补偿，温和区间）。可用 --kps/--kds 覆盖。
DEFAULT_KPS = [25, 40, 55, 70]
DEFAULT_KD_RATIO = 0.12   # kd = ratio * 2*sqrt(kp)，临界阻尼附近的比例


def read_all(bus):
    out = {}
    for i in ARM_IDS:
        st = bus.status(i, timeout=0.05)
        if st is None:
            return None, i
        out[i] = st
    return out, None


def traj_point(t, q0, lift, osc, t_lift, t_osc, t_down):
    """分段轨迹：抬起→两个余弦→放下。返回 (位置, 速度) 相对起点 q0 的绝对关节角与角速度。"""
    total = t_lift + t_osc + t_down
    if t <= t_lift:                      # 段1 抬起：半余弦 0→lift
        p = lift * (1 - math.cos(math.pi * t / t_lift)) / 2
        v = lift * math.pi / t_lift * math.sin(math.pi * t / t_lift) / 2
        return q0 + p, v
    if t <= t_lift + t_osc:               # 段2 在 lift 处做 2 个周期余弦
        tt = t - t_lift
        w = 2 * (2 * math.pi) / t_osc     # 两个完整周期
        p = lift - osc * (1 - math.cos(w * tt))   # 从 lift 出发，1-cos 保证衔接连续
        v = -osc * w * math.sin(w * tt)
        return q0 + p, v
    if t <= total:                        # 段3 放下：半余弦 lift→0
        tt = t - t_lift - t_osc
        p = lift * (1 + math.cos(math.pi * tt / t_down)) / 2
        v = -lift * math.pi / t_down * math.sin(math.pi * tt / t_down) / 2
        return q0 + p, v
    return q0, 0.0


def metrics(samples):
    """samples: [(t, target_rad, actual_rad)]。返回跟踪指标（度）。"""
    if not samples:
        return {}
    errs = [a - tg for _, tg, a in samples]
    abs_errs = [abs(e) for e in errs]
    n = len(errs)
    rms = math.degrees(math.sqrt(sum(e * e for e in errs) / n))
    mx = math.degrees(max(abs_errs))
    mean = math.degrees(sum(abs_errs) / n)
    # 抖动度：误差一阶差分的符号翻转次数（越高越抖/振荡）
    flips = sum(1 for k in range(2, n)
                if (errs[k] - errs[k-1]) * (errs[k-1] - errs[k-2]) < 0)
    jitter = flips / n
    return {'rms_deg': round(rms, 3), 'max_deg': round(mx, 3),
            'mean_deg': round(mean, 3), 'jitter': round(jitter, 3), 'n': n}


def run_one(bus, model, grav, ax, kp, kd, scale, start, params, rate):
    """用一组 kp/kd 跑一遍轨迹，返回样本。其余轴悬停。"""
    t_lift, t_osc, t_down = params['t_lift'], params['t_osc'], params['t_down']
    lift, osc = params['lift'], params['osc']
    total = t_lift + t_osc + t_down
    period = 1.0 / rate
    samples = []
    t0 = time.monotonic()
    miss = 0
    while True:
        tick = time.monotonic()
        t = tick - t0
        if t > total + 0.3:
            break
        data, bad = read_all(bus)
        if data is None:
            miss += 1
            if miss >= 3:
                raise RuntimeError(f'连续反馈失败 ID {bad:#x}')
            continue
        miss = 0
        if any(data[i]['state_code'] != 1 for i in ARM_IDS):
            raise RuntimeError('运行中有轴非使能')
        q_now = {i: model.motor_to_joint(i, data[i]['angle_rad']) for i in ARM_IDS}
        tau = grav.torque(q_now)
        tgt_ax, dq_ax = traj_point(t, start[ax], lift, osc, t_lift, t_osc, t_down)
        for i in ARM_IDS:
            if i == ax:
                q_t, dq_t = tgt_ax, dq_ax
            else:
                q_t, dq_t = start[i], 0.0
            q_m = model.joint_to_motor(i, q_t)
            dq_m = dq_t / model[i].direction
            k_p = kp if i == ax else _hold_kp(i)
            k_d = kd if i == ax else _hold_kd(i)
            bus.control_mit(i, k_p, k_d, q_m, dq=dq_m, tau=scale * tau[i])
        if ax in q_now:
            samples.append((t, tgt_ax, q_now[ax]))
        time.sleep(max(0.0, period - (time.monotonic() - tick)))
    return samples


def _hold_kp(i):
    return 35 if i in (1, 2, 3, 4) else 12


def _hold_kd(i):
    return 1.5 if i in (1, 2, 3, 4) else 0.6


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', required=True)
    parser.add_argument('--side', choices=['left', 'right'], default='left')
    parser.add_argument('--axis', type=int, default=4)
    parser.add_argument('--lift-deg', type=float, default=30.0, help='抬起角度')
    parser.add_argument('--osc-deg', type=float, default=15.0, help='余弦摆幅')
    parser.add_argument('--t-lift', type=float, default=2.5)
    parser.add_argument('--t-osc', type=float, default=6.0, help='两个余弦总时长')
    parser.add_argument('--t-down', type=float, default=2.5)
    parser.add_argument('--scale', type=float, default=0.8)
    parser.add_argument('--kps', type=float, nargs='+', default=DEFAULT_KPS)
    parser.add_argument('--kds', type=float, nargs='+', default=None,
                        help='与 kps 一一对应的 kd；缺省按临界阻尼比例自动算')
    parser.add_argument('--rate', type=float, default=100.0)
    parser.add_argument('--pause', type=float, default=2.0, help='每组之间停顿秒')
    args = parser.parse_args()

    ax = args.axis
    if not 1 <= ax <= 7:
        parser.error('axis 1..7')
    kps = args.kps
    if args.kds:
        if len(args.kds) != len(kps):
            parser.error('--kds 数量须与 --kps 一致')
        kds = args.kds
    else:
        kds = [round(DEFAULT_KD_RATIO * 2 * math.sqrt(k), 2) for k in kps]

    _, inventory = load_config()
    model = JointModel.load(inventory)
    grav = GravityModel(scale=1.0, side=args.side)
    if not grav.available:
        print('重力模型不可用。', file=sys.stderr)
        return 1

    params = {'lift': math.radians(args.lift_deg), 'osc': math.radians(args.osc_deg),
              't_lift': args.t_lift, 't_osc': args.t_osc, 't_down': args.t_down}

    print(f'自动扫描 J{ax}：{len(kps)} 组参数，各跑一遍（抬起{args.lift_deg}°→两余弦±{args.osc_deg}°→放下）。')
    print('  组合：' + '  '.join(f'kp={k}/kd={d}' for k, d in zip(kps, kds)))
    print('确认臂在安全姿态（J4 弯一点、留出抬升空间）、手扶、急停在手。')
    if input('输入 GO 开始（回车取消）：').strip() != 'GO':
        print('已取消。')
        return 2

    os.makedirs(LOG_DIR, exist_ok=True)
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    results = []
    try:
        with OpenArmBus(args.port, timeout=0.3, retries=2) as bus:
            for i in ARM_IDS:
                bus.inspect(i)
            pre, bad = read_all(bus)
            if pre is None:
                raise RuntimeError(f'使能前读取失败 ID {bad:#x}')
            if any(pre[i]['state_code'] != 0 for i in ARM_IDS):
                raise RuntimeError('有轴非失能，拒绝使能')
            start = {i: model.motor_to_joint(i, pre[i]['angle_rad']) for i in ARM_IDS}

            enabled = False
            try:
                for i in ARM_IDS:
                    bus.enable(i)
                enabled = True
                time.sleep(0.05)
                post, _ = read_all(bus)
                if post is None or any(post[i]['state_code'] != 1 for i in ARM_IDS):
                    raise RuntimeError('使能后未全部确认')

                for idx, (kp, kd) in enumerate(zip(kps, kds)):
                    print(f'\n[{idx+1}/{len(kps)}] kp={kp} kd={kd} 跑轨迹…', flush=True)
                    samples = run_one(bus, model, grav, ax, kp, kd, args.scale,
                                      start, params, args.rate)
                    m = metrics(samples)
                    m.update({'kp': kp, 'kd': kd})
                    results.append({'kp': kp, 'kd': kd, 'metrics': m,
                                    'samples': [(round(t, 3), round(math.degrees(tg), 3),
                                                 round(math.degrees(a), 3))
                                                for t, tg, a in samples]})
                    print(f'   RMS误差={m["rms_deg"]}°  最大={m["max_deg"]}°  '
                          f'均值={m["mean_deg"]}°  抖动={m["jitter"]}', flush=True)
                    # 回到起点保持，停顿观察
                    t_hold = time.monotonic()
                    while time.monotonic() - t_hold < args.pause:
                        data, _ = read_all(bus)
                        if data is None:
                            continue
                        q_now = {i: model.motor_to_joint(i, data[i]['angle_rad']) for i in ARM_IDS}
                        tau = grav.torque(q_now)
                        for i in ARM_IDS:
                            bus.control_mit(i, _hold_kp(i), _hold_kd(i),
                                            model.joint_to_motor(i, start[i]),
                                            tau=args.scale * tau[i])
                        time.sleep(0.02)
            finally:
                if enabled:
                    print('\n失能中…', flush=True)
                    for i in ARM_IDS:
                        try:
                            bus.disable(i)
                        except Exception:
                            pass
                    time.sleep(0.05)
                    ok = all((bus.status(i, timeout=0.2) or {}).get('state_code') == 0
                             for i in ARM_IDS)
                    print('已确认全部失能。' if ok else '警告：未完全确认失能，请复查！',
                          file=sys.stderr)
    except KeyboardInterrupt:
        print('\n中断。', file=sys.stderr)
    except (RuntimeError, OSError, ValueError) as exc:
        print(f'错误：{exc}', file=sys.stderr)
    finally:
        if results:
            path = os.path.join(LOG_DIR, f'tune_J{ax}_{ts}.json')
            with open(path, 'w', encoding='utf-8') as f:
                json.dump({'axis': ax, 'side': args.side, 'scale': args.scale,
                           'params': {k: (math.degrees(v) if 'lift' in k or 'osc' in k else v)
                                      for k, v in params.items()},
                           'results': results}, f, ensure_ascii=False, indent=2)
            # 排名：综合 RMS + 抖动惩罚
            ranked = sorted(results, key=lambda r: r['metrics']['rms_deg']
                            + 20 * r['metrics']['jitter'])
            print('\n=== 排名（综合 RMS + 抖动）===')
            for r in ranked:
                m = r['metrics']
                print(f"  kp={r['kp']:>4} kd={r['kd']:<5} | RMS={m['rms_deg']:.2f}° "
                      f"max={m['max_deg']:.2f}° 抖动={m['jitter']:.3f}")
            best = ranked[0]
            print(f"\n推荐：kp={best['kp']} kd={best['kd']}")
            print(f'明细数据：{path}')
    return 0


def cli_main():
    from ..terminal_log import run_logged
    raise SystemExit(run_logged(main))


if __name__ == '__main__':
    cli_main()
