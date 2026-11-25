import unittest
from types import SimpleNamespace
from unittest.mock import patch

from ir_openarm.cli import can_scan

ROLES = {'0-1.1.4': '左臂', '0-1.1.2': '右臂', '0-1.1.3': '升降'}


class CanScanTests(unittest.TestCase):
    def scan(self, present, answers):
        ports = [SimpleNamespace(device=f'/dev/cu.usbmodem{k}', location=loc) for k, loc in enumerate(present)]
        by_device = {p.device: answers.get(p.location, set()) for p in ports}
        with patch.object(can_scan, 'roles', return_value=ROLES), \
             patch.object(can_scan.list_ports, 'comports', return_value=ports), \
             patch.object(can_scan, 'probe', side_effect=lambda device: by_device[device]):
            return can_scan.scan()

    def test_all_answering_is_ok(self):
        full = set(range(1, 9))
        ok, lines = self.scan(ROLES, {'0-1.1.4': full, '0-1.1.2': full, '0-1.1.3': {1}})
        self.assertTrue(ok)
        self.assertTrue(all(line.startswith('✓') for line in lines))

    def test_missing_ids_and_missing_adapter_are_reported(self):
        ok, lines = self.scan(['0-1.1.2', '0-1.1.3'], {'0-1.1.2': set(range(2, 9)), '0-1.1.3': {1}})
        self.assertFalse(ok)
        text = '\n'.join(lines)
        self.assertIn('缺 1', text)            # right arm J1 silent
        self.assertIn('适配器不在', text)      # left adapter unplugged
        self.assertIn('✓ 升降', text)

    def test_unregistered_adapter_is_not_ok(self):
        full = set(range(1, 9))
        ok, lines = self.scan(list(ROLES)+['0-9'], {'0-1.1.4': full, '0-1.1.2': full, '0-1.1.3': {1}, '0-9': full})
        self.assertFalse(ok)
        self.assertIn('未登记', '\n'.join(lines))


if __name__ == '__main__':
    unittest.main()
