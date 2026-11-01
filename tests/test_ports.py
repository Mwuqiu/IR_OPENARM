from types import SimpleNamespace
import unittest

from ir_openarm.ports import resolve_port


def port(path='/dev/cu.changed', serial='00000000050C'):
    return SimpleNamespace(device=path, vid=11912, pid=17923, serial_number=serial)


class PortTests(unittest.TestCase):
    def test_replug_path_change_preserves_identity(self):
        self.assertEqual(resolve_port('openarm', [port()]), '/dev/cu.changed')
        self.assertEqual(resolve_port(None, [port(serial='different'), port()]), '/dev/cu.changed')

    def test_missing_and_ambiguous_devices_refuse_connection(self):
        for devices in ([], [port(serial='different')], [port(), port('/dev/cu.second')]):
            with self.assertRaises(ValueError):
                resolve_port('openarm', devices)

    def test_explicit_path_unchanged(self):
        self.assertEqual(resolve_port('/dev/cu.manual', []), '/dev/cu.manual')


if __name__ == '__main__':
    unittest.main()
