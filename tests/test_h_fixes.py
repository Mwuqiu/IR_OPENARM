"""H2/H4/M2/M4/L4 修复的回归测试。"""
import math
import unittest
from unittest.mock import MagicMock

from ir_openarm.config import load_config
from ir_openarm.controller import Controller
from ir_openarm.motion import Approach
from ir_openarm.safety import ArmState


def make_bus(state_code=0):
    """仿真总线：初始失能（0），enable 后回报使能（1）。"""
    bus = MagicMock()
    bus._state = {'code': 0 if state_code == 0 else 1}
    def status(i):
        return {'angle_rad': 0.0, 'state_code': bus._state['code']}
    def enable(i):
        bus._state['code'] = 1
    bus.status.side_effect = status
    bus.enable.side_effect = enable
    return bus


class H2TrajectoryTests(unittest.TestCase):
    def test_serial_exception_triggers_estop_before_reraise(self):
        """H2：非 SafetyError 异常逃逸时必须 estop，电机不得挂着使能。"""
        bus = make_bus()
        c = Controller(bus)
        c.enable()
        bus.control_mit.side_effect = OSError('serial unplugged')
        with self.assertRaises(OSError):
            c.execute_trajectory([{i: 0.01 for i in range(1, 8)}])
        self.assertEqual(c.state, ArmState.FAULT)
        self.assertTrue(bus.disable.called)

    def test_keyboard_interrupt_triggers_estop(self):
        bus = make_bus()
        c = Controller(bus)
        c.enable()
        bus.control_mit.side_effect = KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            c.execute_trajectory([{i: 0.01 for i in range(1, 8)}])
        self.assertEqual(c.state, ArmState.FAULT)


class H4EnableRollbackTests(unittest.TestCase):
    def test_partial_enable_rolls_back(self):
        """H4：第 4 轴使能失败时，前 3 轴必须被回滚失能。"""
        bus = make_bus(state_code=0)
        calls = []
        def enable_side_effect(i):
            calls.append(i)
            if i == 4:
                raise OSError('bus error')
        bus.enable.side_effect = enable_side_effect
        c = Controller(bus)
        with self.assertRaises(OSError):
            c.enable()
        disabled = [a.args[0] for a in bus.disable.call_args_list]
        self.assertEqual(sorted(disabled), [1, 2, 3])
        self.assertEqual(c.state, ArmState.FAULT)

    def test_disable_continues_after_single_failure(self):
        """H4：单轴失能失败不中止其余轴失能。"""
        bus = make_bus()
        c = Controller(bus)
        c.enable()
        def disable_side_effect(i):
            if i == 3:
                raise OSError('stuck')
        bus.disable.side_effect = disable_side_effect
        with self.assertRaises(RuntimeError):
            c.disable()
        attempted = sorted(a.args[0] for a in bus.disable.call_args_list)
        self.assertEqual(attempted, [1, 2, 3, 4, 5, 6, 7])


class L1OfflineTargetTests(unittest.TestCase):
    def test_offline_target_axis_blocks_whole_frame(self):
        """L1：目标轴离线时整帧拒绝，任何轴都不收新命令。"""
        bus = make_bus()
        c = Controller(bus)
        c.enable()
        bus.status.side_effect = lambda i: None if i == 3 else {'angle_rad': 0.0, 'state_code': 1}
        from ir_openarm.safety import SafetyError
        with self.assertRaises(SafetyError):
            c.command_joint({i: 0.01 for i in range(1, 8)}, use_gravity=False)
        bus.control_mit.assert_not_called()


class M4ConfigValidationTests(unittest.TestCase):
    def test_master_slave_overlap_rejected(self):
        import json, tempfile
        from pathlib import Path
        data = {'serial_baud': 921600, 'motors': [
            {'id': i, 'type': 'DM4310', 'master_id': 0x10 + i, 'joint': f'joint{i}'}
            for i in range(1, 9)]}
        data['motors'][1]['master_id'] = 1  # 与 ID 1 冲突
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'robot.json'
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, '冲突'):
                load_config(path)


class H3WatchdogTests(unittest.TestCase):
    def test_configure_watchdog_writes_timeout_register(self):
        """H3：看门狗配置必须写 DM TIMEOUT 寄存器（RID 9）并回读确认。"""
        from ir_openarm.bus import OpenArmBus
        from ir_openarm.vendor.damiao.DM_CAN import DM_variable
        bus = OpenArmBus.__new__(OpenArmBus)
        bus.type_overrides = {}
        bus.inventory = {1: {'type': 'DM4310'}}
        bus.motors = {}
        bus.retries = 2
        bus.controller = MagicMock()
        bus.device = MagicMock()
        bus.controller.change_motor_param.return_value = True
        bus.controller.read_motor_param.return_value = 100
        result = bus.configure_watchdog(1, 100)
        args = bus.controller.change_motor_param.call_args.args
        self.assertEqual(args[1], DM_variable.TIMEOUT)
        self.assertEqual(args[2], 100)
        self.assertEqual(result, 100)

    def test_configure_watchdog_rejects_negative_and_unconfirmed(self):
        from ir_openarm.bus import OpenArmBus
        bus = OpenArmBus.__new__(OpenArmBus)
        bus.type_overrides = {}
        bus.inventory = {1: {'type': 'DM4310'}}
        bus.motors = {}
        bus.retries = 2
        bus.controller = MagicMock()
        bus.device = MagicMock()
        with self.assertRaises(ValueError):
            bus.configure_watchdog(1, -1)
        bus.controller.change_motor_param.return_value = False
        with self.assertRaises(RuntimeError):
            bus.configure_watchdog(1, 100)


class L4ApproachTests(unittest.TestCase):
    def test_mismatched_keys_rejected(self):
        with self.assertRaises(ValueError):
            Approach({1: 0.0, 2: 0.0}, {1: 0.1})


if __name__ == '__main__':
    unittest.main()
