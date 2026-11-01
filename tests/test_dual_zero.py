import contextlib
import io
import unittest
from unittest.mock import patch
from ir_openarm.cli.set_dual_zero import recheck_all, write_and_verify, IDS
from ir_openarm.bus import OpenArmBus
from tests.fake_adapter import FakeSerial


class DualZeroTests(unittest.TestCase):
    def setUp(self):
        FakeSerial.instances=[];FakeSerial.offline=set();FakeSerial.enabled=set()

    def test_right_enabled_aborts_before_any_write(self):
        class Bus:
            def __init__(self,state): self.state=state
            def status(self,i):return {'state_code':self.state,'angle_deg':0.,'velocity_rad_s':0.}
        before={s:{i:{'angle_deg':0.} for i in IDS} for s in ('left','right')}
        with self.assertRaisesRegex(RuntimeError,'未发送任何'):
            recheck_all({'left':Bus(0),'right':Bus(1)},before)

    def test_only_14_zero_commands_no_enable_no_gripper(self):
        audit={'attempted':[],'sent':[],'after':{}}
        with contextlib.ExitStack() as stack, patch('ir_openarm.cli.set_dual_zero.time.sleep'),contextlib.redirect_stdout(io.StringIO()):
            buses={s:stack.enter_context(OpenArmBus(s,serial_factory=FakeSerial)) for s in ('left','right')}
            for b in buses.values():
                for i in IDS:
                    m=b._motor(i);m.MasterID=i+16;b.controller.addMotor(m)
            write_and_verify(buses,audit,lambda:None)
        self.assertTrue(audit['verified']);self.assertEqual(len(audit['sent']),14)
        for serial in FakeSerial.instances:
            commands=[w for w in serial.sent if int.from_bytes(w[13:15],'little')!=0x7ff]
            self.assertEqual([int.from_bytes(w[13:15],'little') for w in commands],list(IDS))
            self.assertTrue(all(w[21:29]==bytes([255]*7+[0xfe]) for w in commands))
            self.assertFalse(serial.is_open)

if __name__=='__main__':unittest.main()
