import contextlib
import io
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ir_openarm.cli.check_dual_motors import inspect_arm, resolve_dual_ports
from ir_openarm.bus import OpenArmBus
from tests.fake_adapter import FakeSerial


class DualReadOnlyTests(unittest.TestCase):
    def test_duplicate_serial_disambiguated_by_location_and_missing_refused(self):
        identity=dict(vid=11912,pid=17923,serial_number='duplicate')
        cfg={'arms':{s:{**identity,'location':loc} for s,loc in [('left','usb'),('right','typec')]}}
        ports=[SimpleNamespace(device='/dev/'+loc,location=loc,**identity) for loc in ('usb','typec')]
        self.assertEqual(resolve_dual_ports(cfg,ports)['right']['device'],'/dev/typec')
        with self.assertRaises(ValueError): resolve_dual_ports(cfg,ports[:1])
        cfg['arms']['right']['location']='usb'
        with self.assertRaises(ValueError): resolve_dual_ports(cfg,ports)

    def test_wire_contains_only_parameter_reads_and_status_queries(self):
        FakeSerial.instances=[];FakeSerial.offline=set();FakeSerial.enabled=set()
        # Use matching 4310 profiles for the fake adapter's advertised ranges.
        for side in ('left','right'):
            with OpenArmBus(side,serial_factory=FakeSerial,type_overrides={i:'DM4310' for i in range(1,9)}) as bus:
                with patch('ir_openarm.vendor.damiao.DM_CAN.sleep'), contextlib.redirect_stdout(io.StringIO()):
                    rows=inspect_arm(bus)
                self.assertEqual(len(rows),8)
                self.assertTrue(all(r['read_complete'] for r in rows))
        for serial in FakeSerial.instances:
            self.assertFalse(serial.is_open)
            self.assertFalse(serial.enabled)
            for wire in serial.sent:
                self.assertEqual(int.from_bytes(wire[13:15],'little'),0x7ff)
                self.assertIn(wire[23],(0x33,0xcc))

if __name__=='__main__':unittest.main()
