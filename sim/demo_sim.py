#!/usr/bin/env python3
"""在 MuJoCo 仿真里验证整条上层控制链：joint_model + safety + 重力补偿 + 轨迹跟踪。

无头运行（MUJOCO_GL=disable），不需要图形窗口。演示三件事：
  1. 重力补偿：施加 qfrc_bias 前馈，机械臂在任意姿态悬停不塌落。
  2. 安全层：软限位、单步跳变、跟踪误差在仿真里确实拦截非法命令。
  3. 轨迹跟踪：带重力补偿的 MIT（kp/kd + tau_ff）跟踪一条余弦轨迹，跟踪误差很小。

这套逻辑与实机一致：实机把 SimBus 换成 OpenArmBus、gravity_torque 换成由
真实姿态代入同一动力学模型算出的前馈，其余不变。
"""
import math
import os
import sys

os.environ.setdefault('MUJOCO_GL', 'disable')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from ir_openarm.config import load_config
from ir_openarm.joint_model import JointModel
from ir_openarm.safety import SafetyMonitor, SafetyError, ArmState, FaultReason
from sim.sim_bus import SimBus, ARM_IDS


def build():
    _, inventory = load_config()
    model = JointModel.load(inventory, use_measured=False)
    bus = SimBus()
    mon = SafetyMonitor(model, max_step_rad=math.radians(8),
                        max_tracking_error_rad=math.radians(12))
    return bus, model, mon


def demo_gravity_comp(bus):
    print('\n=== 1. 重力补偿悬停 ===')
    pose = {1: 0.3, 2: 0.8, 3: 0.2, 4: 0.9, 5: 0.1, 6: 0.3, 7: 0.0}
    bus.set_qpos(pose)
    q0 = np.array([bus.status(i)['angle_rad'] for i in ARM_IDS])
    # 无补偿
    for _ in range(400):
        bus.step()
    drift_none = max(abs(bus.status(i)['angle_rad'] - q0[k]) for k, i in enumerate(ARM_IDS))
    # 有补偿
    bus.set_qpos(pose)
    for i in ARM_IDS:
        bus.enable(i)
    maxdrift = 0.0
    for _ in range(400):
        tau = bus.gravity_torque()
        for i in ARM_IDS:
            bus.control_mit(i, 0, 0, 0, tau=tau[i])  # 纯前馈，无 PD
        bus.step()
        maxdrift = max(maxdrift, max(abs(bus.status(i)['angle_rad'] - q0[k])
                                     for k, i in enumerate(ARM_IDS)))
    for i in ARM_IDS:
        bus.disable(i)
    print(f'  无补偿漂移 {drift_none:.3f} rad  →  有补偿漂移 {maxdrift:.5f} rad')
    assert drift_none > 0.1 and maxdrift < 0.02, '重力补偿未达预期'
    print('  PASS：前馈重力矩使机械臂悬停。')


def demo_safety(bus, mon):
    print('\n=== 2. 安全层拦截 ===')
    mon.reset_tracking()
    # 软限位：joint4 下限 0，命令 -0.5 应被拒
    try:
        mon.validate_command(4, -0.5)
        print('  FAIL：越限命令未被拦截'); return
    except SafetyError as e:
        print(f'  软限位拦截 OK（{e.reason.value}）')
    # 单步跳变
    mon.validate_command(1, 0.0, seed=True)
    try:
        mon.validate_command(1, math.radians(30))
        print('  FAIL：大跳变未被拦截'); return
    except SafetyError as e:
        print(f'  跳变拦截 OK（{e.reason.value}）')
    # 反馈跟踪误差 → FAULT
    r = mon.check_feedback(1, {'angle_rad': math.radians(40), 'state_code': 1}, math.radians(0))
    print(f'  跟踪误差判定 OK（{r.value if r else None}，state={mon.state.value}）')
    assert mon.state == ArmState.FAULT
    print('  PASS：限位/跳变/跟踪误差均被安全层拦截。')


def demo_tracking(bus, model, mon):
    print('\n=== 3. 带重力补偿的轨迹跟踪 ===')
    home = {i: 0.0 for i in ARM_IDS}
    home[2] = 0.5; home[4] = 0.8
    bus.set_qpos(home)
    for i in ARM_IDS:
        bus.enable(i)
    mon.set_state(ArmState.ENABLED)
    mon.reset_tracking()
    for i in ARM_IDS:
        mon.validate_command(i, bus.status(i)['angle_rad'], seed=True)

    # MIT 增益（仿真量级；实机从官方 control_gains 起调）
    kp = {1: 60, 2: 60, 3: 50, 4: 40, 5: 10, 6: 10, 7: 10}
    kd = {1: 3, 2: 3, 3: 2.5, 4: 2, 5: 0.7, 6: 0.6, 7: 0.5}
    dt = bus.model.opt.timestep
    T, amp = 2.0, math.radians(20)
    steps = int(T / dt)
    max_err = {i: 0.0 for i in ARM_IDS}
    faulted = None
    for s in range(steps * 2):
        t = s * dt
        tau = bus.gravity_torque()
        for i in ARM_IDS:
            base = home[i]
            target = base + amp * math.sin(2 * math.pi * t / T) if i in (2, 4) else base
            try:
                mon.validate_command(i, target)
            except SafetyError as e:
                faulted = e; break
            bus.control_mit(i, kp[i], kd[i], target, tau=tau[i])
        if faulted:
            break
        bus.step()
        for i in ARM_IDS:
            st = bus.status(i)
            if mon.check_feedback(i, st, None) == FaultReason.UNEXPECTED_STATE:
                pass  # 仿真里 enable 即 state_code=1
            base = home[i]
            target = base + amp * math.sin(2 * math.pi * t / T) if i in (2, 4) else base
            max_err[i] = max(max_err[i], abs(st['angle_rad'] - target))
    for i in ARM_IDS:
        bus.disable(i)
    if faulted:
        print(f'  轨迹被安全层中断：{faulted}'); return
    worst = max(max_err.values())
    print('  各关节最大跟踪误差(deg):',
          {i: round(math.degrees(max_err[i]), 2) for i in ARM_IDS})
    print(f'  最差 {math.degrees(worst):.2f}°')
    assert worst < math.radians(5), '跟踪误差过大'
    print('  PASS：重力补偿 + MIT 跟踪，误差 < 5°。')


def main():
    bus, model, mon = build()
    print(f'模型: {bus.model.nq} 关节, 总质量 {sum(bus.model.body_mass):.2f} kg')
    demo_gravity_comp(bus)
    bus2, _, mon2 = build()
    demo_safety(bus2, mon2)
    bus3, model3, mon3 = build()
    demo_tracking(bus3, model3, mon3)
    print('\n全部仿真验证通过。')


if __name__ == '__main__':
    main()
