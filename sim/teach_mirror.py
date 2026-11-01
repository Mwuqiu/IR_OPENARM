#!/usr/bin/env python3
"""示教镜像：手动摆真机 → 仿真实时跟随 → 同时记录每轴 min/max。

真机全程失能、只读（安全），用手自由转动每个关节；仿真窗口里的机械臂实时跟随，
同时追踪每轴关节角的最小/最大值。Ctrl+C 或关窗退出时写 joint_ranges.json。

macOS 必须用 mjpython 启动（窗口要求）：
    cd /Users/wuqiu/Documents/IR_OpenArm
    .venv-sim/bin/mjpython sim/teach_mirror.py --port /dev/cu.usbmodem00000000050C1 --side left

只读、不使能、不发任何运动指令。电机角经 joint_model 换算为关节角后喂给仿真。
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mujoco
import mujoco.viewer

from ir_openarm.bus import OpenArmBus
from ir_openarm.config import load_config
from ir_openarm.joint_model import JointModel

ARM_IDS = tuple(range(1, 8))
SIM_DIR = Path(__file__).resolve().parent
OUT = Path('joint_ranges.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', required=True)
    parser.add_argument('--side', choices=['left', 'right'], default='left')
    parser.add_argument('--out', default=str(OUT))
    parser.add_argument('--rate', type=float, default=60.0, help='读取/刷新频率 Hz')
    parser.add_argument('--dual', action='store_true',
                        help='用官方原版双臂模型，只驱动本侧臂，另一臂静止')
    parser.add_argument('--gripper', action='store_true',
                        help='同时读 ID 8 夹爪并驱动仿真手指开合，记录其电机角范围')
    args = parser.parse_args()

    if args.dual:
        model_path = SIM_DIR / 'openarm_v2_dual.xml'
        joint_name = lambda i: f'openarm_{args.side}_joint{i}'
        build_hint = '.venv-sim/bin/python sim/build_dual.py'
    else:
        model_path = SIM_DIR / f'openarm_v2_{args.side}.xml'
        joint_name = lambda i: f'joint{i}'
        build_hint = f'.venv/bin/python sim/build_model.py --side {args.side}'
    if not model_path.exists():
        print(f'缺少 {model_path}，先生成：{build_hint}', file=sys.stderr)
        return 1

    _, inventory = load_config()
    jmodel = JointModel.load(inventory, use_measured=False)
    mj_model = mujoco.MjModel.from_xml_path(str(model_path))
    mj_data = mujoco.MjData(mj_model)
    qadr = {i: mj_model.jnt_qposadr[mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, joint_name(i))]
            for i in ARM_IDS}

    # 夹爪（ID 8）：传动比未知，动态归一化电机角到手指 0~0.785rad。记录电机角 min/max。
    grip_name = f'openarm_{args.side}_finger_joint1' if args.dual else 'finger_joint1'
    grip_jid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, grip_name)
    grip_qadr = mj_model.jnt_qposadr[grip_jid] if grip_jid >= 0 else None
    grip_range = mj_model.jnt_range[grip_jid] if grip_jid >= 0 else (0.0, 0.785)

    ids = ARM_IDS + (8,) if args.gripper else ARM_IDS
    extremes = {i: {'min': None, 'max': None} for i in ids}
    period = 1.0 / args.rate

    def update_extremes(i, q):
        e = extremes[i]
        if e['min'] is None or q < e['min']:
            e['min'] = q
        if e['max'] is None or q > e['max']:
            e['max'] = q

    print(f'示教镜像启动（{args.side} 臂）。真机失能只读，手动转动各关节，仿真跟随。')
    print('Ctrl+C 或关窗退出并保存 min/max。\n')
    try:
        with OpenArmBus(args.port, timeout=0.3, retries=2) as bus:
            # 建立各轴 master id（inspect 一次）
            for i in (ids if args.gripper else ARM_IDS):
                bus.inspect(i)
            with mujoco.viewer.launch_passive(mj_model, mj_data) as viewer:
                if args.dual:
                    viewer.cam.distance = 1.8
                    viewer.cam.azimuth = 90
                    viewer.cam.elevation = -8
                    viewer.cam.lookat[:] = [0.0, 0.0, 0.6]
                else:
                    viewer.cam.distance = 2.2
                    viewer.cam.azimuth = 50 if args.side == 'left' else 130
                    viewer.cam.elevation = -12
                    viewer.cam.lookat[:] = [0.0, 0.0, 0.45]
                last_print = 0.0
                while viewer.is_running():
                    t0 = time.time()
                    for i in ARM_IDS:
                        st = bus.status(i, timeout=0.05)
                        if st is None:
                            continue
                        q_joint = jmodel.motor_to_joint(i, st['angle_rad'])
                        mj_data.qpos[qadr[i]] = q_joint
                        update_extremes(i, q_joint)
                    # 夹爪 ID 8：记录电机角，动态归一化驱动仿真手指
                    if args.gripper and grip_qadr is not None:
                        st8 = bus.status(8, timeout=0.05)
                        if st8 is not None:
                            qm = st8['angle_rad']
                            update_extremes(8, qm)
                            lo, hi = extremes[8]['min'], extremes[8]['max']
                            frac = 0.0 if hi - lo < 1e-4 else (qm - lo) / (hi - lo)
                            mj_data.qpos[grip_qadr] = grip_range[0] + frac * (grip_range[1] - grip_range[0])
                    mujoco.mj_forward(mj_model, mj_data)
                    viewer.sync()
                    # 每秒在控制台打一行当前 min/max 概览
                    if t0 - last_print >= 1.0:
                        cur = '  '.join(
                            f'J{i}:[{math.degrees(extremes[i]["min"]):.0f},'
                            f'{math.degrees(extremes[i]["max"]):.0f}]'
                            if extremes[i]['min'] is not None else f'J{i}:--'
                            for i in ARM_IDS)
                        if args.gripper and extremes[8]['min'] is not None:
                            cur += (f'  夹爪电机:[{math.degrees(extremes[8]["min"]):.0f},'
                                    f'{math.degrees(extremes[8]["max"]):.0f}]')
                        print('已记录范围(°)  ' + cur, flush=True)
                        last_print = t0
                    time.sleep(max(0.0, period - (time.time() - t0)))
    except KeyboardInterrupt:
        print('\n退出，保存中…')
    except (OSError, ValueError) as exc:
        print(f'错误：{exc}', file=sys.stderr)
        return 1
    finally:
        save(extremes, Path(args.out))
    return 0


def save(extremes, out_path):
    result = {'timestamp': time.time(),
              'note': '示教镜像实测关节活动范围（关节坐标，失能只读）',
              'joints': {}}
    any_data = False
    for i in sorted(extremes):
        e = extremes[i]
        if e['min'] is None:
            continue
        any_data = True
        key = 'gripper(ID8电机角)' if i == 8 else str(i)
        result['joints'][key] = {
            'min_rad': round(e['min'], 6), 'max_rad': round(e['max'], 6),
            'min_deg': round(math.degrees(e['min']), 2),
            'max_deg': round(math.degrees(e['max']), 2)}
    if not any_data:
        print('未记录到任何角度，未写文件。')
        return
    with out_path.open('w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f'已保存到 {out_path}：')
    for i, r in result['joints'].items():
        print(f'  J{i}: [{r["min_deg"]:.1f}, {r["max_deg"]:.1f}]°')


if __name__ == '__main__':
    main()
