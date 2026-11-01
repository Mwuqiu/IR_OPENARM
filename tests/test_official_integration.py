import contextlib
import io
import math
import unittest
from unittest.mock import patch

from ir_openarm.bus import OpenArmBus
from ir_openarm.vendor.damiao.DM_CAN import DM_variable
from ir_openarm.cli.move_motor8 import preflight as motion_preflight, run_motion
from ir_openarm.cli.set_zero import preflight as zero_preflight, zero_all
from tests.fake_adapter import FakeSerial


class Tests(unittest.TestCase):
    def setUp(self):
        FakeSerial.instances = []
        FakeSerial.offline = set()
        FakeSerial.enabled = set()

    def test_official_driver_reads_eight_and_fresh_feedback(self):
        with OpenArmBus('fake', serial_factory=FakeSerial, timeout=.02, retries=1) as bus:
            rows = [bus.inspect(i) for i in range(1, 9)]
            self.assertTrue(all(r['angle_deg'] is not None for r in rows))
            self.assertEqual([r['master_id'] for r in rows], list(range(17, 25)))
            self.assertEqual(bus.read_param(8, DM_variable.CTRL_MODE), 1)
            bus.device.offline.add(8)
            self.assertIsNone(bus.status(8, timeout=.01))
            self.assertIsNone(bus.poll(8)['angle_deg'])

    def test_eight_zero_uses_official_driver_and_aborts_if_missing(self):
        FakeSerial.offline = {8}
        with OpenArmBus('fake', serial_factory=FakeSerial, timeout=.005, retries=1) as bus:
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, '未发送任何设零命令'):
                    zero_preflight(bus)
            self.assertFalse(any(f[21:29] == bytes([255] * 7 + [0xFE]) for f in bus.device.sent))
        FakeSerial.offline = set()
        with OpenArmBus('fake', serial_factory=FakeSerial, timeout=.02, retries=1) as bus:
            with contextlib.redirect_stdout(io.StringIO()):
                readings = zero_preflight(bus)
                result = zero_all(bus, readings)
            self.assertEqual(len(result), 8)
            zero_commands = [int.from_bytes(f[13:15], 'little') for f in bus.device.sent
                             if f[21:29] == bytes([255] * 7 + [0xFE])]
            self.assertEqual(zero_commands, list(range(1, 9)))

    def test_scheduler_overrun_drains_buffered_fresh_reply_without_retry(self):
        with OpenArmBus('fake',serial_factory=FakeSerial,timeout=.025,retries=1) as bus:
            bus.inspect(4)
            before=bus._motor(4).feedback_seq;sent=len(bus.device.sent)
            clock=[0.];read=bus.device.read_all
            def read_when_awake():return read() if clock[0] else b''
            def oversleep(seconds):clock[0]+=.043
            with patch('ir_openarm.bus.time.monotonic',side_effect=lambda:clock[0]), \
                 patch('ir_openarm.bus.time.sleep',side_effect=oversleep) as sleep, \
                 patch.object(bus.device,'read_all',side_effect=read_when_awake):
                result=bus.status(4,timeout=.025)
            self.assertIsNotNone(result)
            self.assertEqual(result['feedback_seq'],before+1)
            self.assertEqual(len(bus.device.sent)-sent,1)
            sleep.assert_called_once_with(.002)

    def test_scheduler_overrun_does_not_accept_cached_or_other_motor_feedback(self):
        with OpenArmBus('fake',serial_factory=FakeSerial,timeout=.025,retries=1) as bus:
            bus.inspect(4);bus.inspect(5);bus.device.offline.add(4)
            before=bus._motor(4).feedback_seq;clock=[0.]
            def oversleep(seconds):
                clock[0]+=.043;bus.device._status(5)
            with patch('ir_openarm.bus.time.monotonic',side_effect=lambda:clock[0]), \
                 patch('ir_openarm.bus.time.sleep',side_effect=oversleep) as sleep:
                self.assertIsNone(bus.status(4,timeout=.025))
            self.assertEqual(bus._motor(4).feedback_seq,before)
            sleep.assert_called_once_with(.002)

    def test_motion_uses_official_driver_only_for_eight(self):
        with OpenArmBus('fake', serial_factory=FakeSerial, timeout=.02, retries=1) as bus:
            bus.device.positions[8] = 32768
            row = motion_preflight(bus)
            def quick_sweep(bus, start, end, speed, kp, kd, period):
                bus.control_mit(8, kp, kd, math.radians(end))
            with contextlib.redirect_stdout(io.StringIO()), patch('ir_openarm.cli.move_motor8.sweep', quick_sweep), patch('ir_openarm.cli.move_motor8.time.sleep'):
                run_motion(bus, row)
            controls = [int.from_bytes(f[13:15], 'little') for f in bus.device.sent
                        if int.from_bytes(f[13:15], 'little') != 0x7FF]
            self.assertTrue(controls)
            self.assertTrue(all(i == 8 for i in controls))
            self.assertNotIn(8, bus.device.enabled)

    def test_wrong_motor_profile_rejected_before_enable(self):
        with OpenArmBus('fake', serial_factory=FakeSerial, timeout=.02, retries=1,
                        type_overrides={8: 'DMH3510'}) as bus:
            bus.device.positions[8] = 32768
            with self.assertRaisesRegex(RuntimeError, '量程'):
                motion_preflight(bus)
            self.assertNotIn(8, bus.device.enabled)


if __name__ == '__main__':
    unittest.main()
