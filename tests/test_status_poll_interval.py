import unittest
from unittest.mock import patch
from ir_openarm.bus import OpenArmBus
from tests.fake_adapter import FakeSerial


class StatusPollIntervalTests(unittest.TestCase):
    def setUp(self):
        FakeSerial.instances=[];FakeSerial.offline=set();FakeSerial.enabled=set()

    def test_shorter_poll_waits_for_new_reply_without_extra_query(self):
        with OpenArmBus('fake',serial_factory=FakeSerial,status_poll_interval_s=.0005) as bus:
            bus.inspect(4);seq=bus._motor(4).feedback_seq;sent=len(bus.device.sent)
            clock=[0.];original=bus.device.read_all;waits=[]
            def read():return original() if clock[0]>=.001 else b''
            def wait(dt):waits.append(dt);clock[0]+=dt
            with patch('ir_openarm.bus.time.monotonic',side_effect=lambda:clock[0]),patch('ir_openarm.bus.time.sleep',side_effect=wait),patch.object(bus.device,'read_all',side_effect=read):
                result=bus.status(4,timeout=.025)
            self.assertEqual(result['feedback_seq'],seq+1);self.assertEqual(len(bus.device.sent)-sent,1)
            self.assertEqual(waits,[.0005,.0005])

    def test_shorter_poll_still_rejects_missing_feedback_at_same_deadline(self):
        with OpenArmBus('fake',serial_factory=FakeSerial,status_poll_interval_s=.0005) as bus:
            bus.inspect(4);seq=bus._motor(4).feedback_seq;bus.device.offline.add(4);clock=[0.]
            with patch('ir_openarm.bus.time.monotonic',side_effect=lambda:clock[0]),patch('ir_openarm.bus.time.sleep',side_effect=lambda dt:clock.__setitem__(0,clock[0]+dt)):
                self.assertIsNone(bus.status(4,timeout=.025))
            self.assertEqual(bus._motor(4).feedback_seq,seq);self.assertGreaterEqual(clock[0],.025)
            self.assertLess(clock[0],.026)

    def test_interval_bounds_and_default(self):
        bus=OpenArmBus('fake');self.assertEqual(bus.status_poll_interval_s,.002)
        for invalid in (0.,.0001,.0021,float('nan'),float('inf'),'fast'):
            with self.assertRaises(ValueError):bus.status_poll_interval_s=invalid
        self.assertEqual(bus.status_poll_interval_s,.002)


if __name__=='__main__':unittest.main()
