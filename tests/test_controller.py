"""Controller 生命周期与安全流程测试（用内存 FakeBus，不依赖物理/串口）。"""
import math
import unittest

from ir_openarm.controller import Controller
from ir_openarm.safety import ArmState, SafetyError, FaultReason


class FakeBus:
    """最小内存总线：status/enable/disable/control_mit，关节角=电机角直通。"""
    def __init__(self, angles=None):
        self.angles = angles or {i: 0.0 for i in range(1, 8)}
        self.enabled = set()
        self.offline = set()
        self.last_cmd = {}

    def status(self, motor_id, timeout=None):
        if motor_id in self.offline:
            return None
        return {'angle_rad': self.angles[motor_id], 'angle_deg': math.degrees(self.angles[motor_id]),
                'state_code': 1 if motor_id in self.enabled else 0}

    def enable(self, motor_id):
        self.enabled.add(motor_id)

    def disable(self, motor_id):
        self.enabled.discard(motor_id)

    def control_mit(self, motor_id, kp, kd, q_rad, dq=0.0, tau=0.0):
        self.last_cmd[motor_id] = (kp, kd, q_rad, tau)
        # 理想跟随：立即到位（便于测试命令链路，不测物理）
        self.angles[motor_id] = q_rad


class ControllerTests(unittest.TestCase):
    def make(self, **kw):
        bus = FakeBus()
        ctrl = Controller(bus, use_measured_limits=False, **kw)
        return bus, ctrl

    def test_enable_requires_disabled_online(self):
        bus, ctrl = self.make()
        self.assertEqual(ctrl.state, ArmState.DISCONNECTED)
        ctrl.enable()
        self.assertEqual(ctrl.state, ArmState.ENABLED)
        self.assertTrue(all(i in bus.enabled for i in range(1, 8)))

    def test_enable_aborts_if_offline(self):
        bus, ctrl = self.make()
        bus.offline.add(3)
        with self.assertRaises(SafetyError):
            ctrl.enable()

    def test_command_rejected_when_not_enabled(self):
        bus, ctrl = self.make()
        with self.assertRaises(SafetyError):
            ctrl.command_joint({5: 0.1})

    def test_command_limit_violation(self):
        bus, ctrl = self.make()
        ctrl.enable()
        # joint4 官方下限 0；命令负值应被拒
        with self.assertRaises(SafetyError) as c:
            ctrl.command_joint({4: -0.5})
        self.assertEqual(c.exception.reason, FaultReason.LIMIT_VIOLATION)

    def test_command_applies_gravity_feedforward(self):
        bus, ctrl = self.make()
        ctrl.enable()
        ctrl.command_joint({2: 0.05}, use_gravity=True)  # 小步，不触发跳变上限
        # 若 gravity 模型可用，tau 非 0；不可用则为 0（都不应报错）
        kp, kd, q, tau = bus.last_cmd[2]
        self.assertAlmostEqual(q, 0.05, places=6)
        self.assertIsInstance(tau, float)

    def test_estop_disables_and_faults(self):
        bus, ctrl = self.make()
        ctrl.enable()
        ctrl.estop(FaultReason.FEEDBACK_TIMEOUT)
        self.assertEqual(ctrl.state, ArmState.FAULT)
        self.assertEqual(len(bus.enabled), 0)
        # 复位回 DISABLED
        ctrl.recover()
        self.assertEqual(ctrl.state, ArmState.DISABLED)

    def test_check_feedback_timeout_triggers_estop(self):
        bus, ctrl = self.make()
        ctrl.enable()
        bus.offline = set(range(1, 8))  # 全部掉线 → 反馈 None
        for _ in range(ctrl.safety.max_missing):
            reason = ctrl.check()
        self.assertEqual(reason, FaultReason.FEEDBACK_TIMEOUT)
        self.assertEqual(ctrl.state, ArmState.FAULT)


class GravityModelTests(unittest.TestCase):
    def test_gravity_returns_dict_or_degrades(self):
        from ir_openarm.gravity import GravityModel
        g = GravityModel()
        tau = g.torque({i: 0.0 for i in range(1, 8)})
        self.assertEqual(set(tau), set(range(1, 8)))
        for v in tau.values():
            self.assertIsInstance(v, float)


if __name__ == '__main__':
    unittest.main()
