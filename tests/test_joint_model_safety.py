"""joint_model 与 safety 的纯计算单元测试（不依赖串口）。"""
import math
import unittest

from ir_openarm.joint_model import JointSpec, JointModel, JointLimitError, _tighten
from ir_openarm.safety import SafetyMonitor, SafetyError, FaultReason, ArmState


class JointSpecTests(unittest.TestCase):
    def test_passthrough_default(self):
        s = JointSpec(1)
        self.assertEqual(s.motor_to_joint(0.5), 0.5)
        self.assertEqual(s.joint_to_motor(0.5), 0.5)

    def test_direction_and_offset_roundtrip(self):
        s = JointSpec(1, direction=-1, offset_rad=0.2)
        for q in (-1.0, 0.0, 0.7):
            self.assertAlmostEqual(s.joint_to_motor(s.motor_to_joint(q)), q, places=9)

    def test_direction_validation(self):
        with self.assertRaises(ValueError):
            JointSpec(1, direction=0)

    def test_limits_check_and_clamp(self):
        s = JointSpec(1, lower_rad=-1.0, upper_rad=1.0)
        self.assertTrue(s.within_limits(0.5))
        self.assertFalse(s.within_limits(1.5))
        self.assertEqual(s.clamp(2.0), 1.0)
        self.assertEqual(s.clamp(-2.0), -1.0)
        with self.assertRaises(JointLimitError):
            s.check(1.5)
        # margin 收紧
        self.assertFalse(s.within_limits(0.95, margin_rad=0.1))

    def test_tighten_takes_conservative(self):
        self.assertEqual(_tighten(-2, 2, -1, 3), (-1, 2))
        self.assertEqual(_tighten(None, 2, -1, None), (-1, 2))
        self.assertEqual(_tighten(None, None, None, None), (None, None))


class SafetyTests(unittest.TestCase):
    def build(self, **kw):
        model = JointModel([JointSpec(1, lower_rad=-1.0, upper_rad=1.0, name='joint1')])
        return SafetyMonitor(model, **kw)

    def test_limit_violation_rejected(self):
        mon = self.build()
        with self.assertRaises(SafetyError) as ctx:
            mon.validate_command(1, 2.0)
        self.assertEqual(ctx.exception.reason, FaultReason.LIMIT_VIOLATION)

    def test_step_jump_rejected(self):
        mon = self.build(max_step_rad=math.radians(5))
        mon.validate_command(1, 0.0, seed=True)
        # 远跳
        with self.assertRaises(SafetyError) as ctx:
            mon.validate_command(1, math.radians(20))
        self.assertEqual(ctx.exception.reason, FaultReason.TRACKING_ERROR)
        # 小步放行
        mon.reset_tracking(1)
        mon.validate_command(1, 0.0, seed=True)
        self.assertAlmostEqual(mon.validate_command(1, math.radians(3)), math.radians(3), places=6)

    def test_feedback_timeout_faults_after_max_missing(self):
        mon = self.build(max_missing=3)
        self.assertIsNone(mon.check_feedback(1, None))
        self.assertIsNone(mon.check_feedback(1, None))
        self.assertEqual(mon.check_feedback(1, None), FaultReason.FEEDBACK_TIMEOUT)
        self.assertEqual(mon.state, ArmState.FAULT)

    def test_feedback_unexpected_state_faults(self):
        mon = self.build()
        r = mon.check_feedback(1, {'angle_rad': 0.0, 'state_code': 0}, 0.0)
        self.assertEqual(r, FaultReason.UNEXPECTED_STATE)

    def test_feedback_tracking_error_faults(self):
        mon = self.build(max_tracking_error_rad=math.radians(10))
        r = mon.check_feedback(1, {'angle_rad': math.radians(30), 'state_code': 1},
                               math.radians(0))
        self.assertEqual(r, FaultReason.TRACKING_ERROR)

    def test_feedback_actual_out_of_limit_faults(self):
        mon = self.build()
        r = mon.check_feedback(1, {'angle_rad': 2.0, 'state_code': 1}, None)
        self.assertEqual(r, FaultReason.LIMIT_VIOLATION)

    def test_feedback_normal_passes(self):
        mon = self.build()
        r = mon.check_feedback(1, {'angle_rad': 0.3, 'state_code': 1}, 0.3)
        self.assertIsNone(r)
        self.assertNotEqual(mon.state, ArmState.FAULT)


class JointModelLoadTests(unittest.TestCase):
    def test_load_from_config_and_reference(self):
        from ir_openarm.config import load_config
        _, inventory = load_config()
        model = JointModel.load(inventory, use_measured=False)
        # joint1 官方限位应加载
        self.assertIn(1, model)
        s1 = model[1]
        self.assertAlmostEqual(s1.lower_rad, -1.3963, places=3)
        self.assertAlmostEqual(s1.upper_rad, 3.4907, places=3)
        # 默认直通
        self.assertEqual(s1.direction, 1)
        self.assertEqual(s1.offset_rad, 0.0)
        # 夹爪无官方关节限位 -> None
        self.assertIsNone(model[8].lower_rad)


if __name__ == '__main__':
    unittest.main()
