import unittest
from unittest.mock import patch

from ir_openarm import adapter_role as ar


class AdapterRoleTests(unittest.TestCase):
    def test_id1_and_id2_is_right_arm_split(self):
        self.assertEqual(ar.classify_shared({1, 2}), 'right_split')
        self.assertEqual(ar.classify_shared({1, 2, 5}), 'right_split')

    def test_id1_only_is_the_lift(self):
        self.assertEqual(ar.classify_shared({1}), 'lift')

    def test_nothing_answering_is_empty(self):
        self.assertEqual(ar.classify_shared(set()), 'empty')

    def test_id2_alone_is_refused_not_guessed(self):
        with self.assertRaises(ValueError):ar.classify_shared({2})

    def test_detect_uses_probe(self):
        with patch.object(ar, 'probe_ids', return_value={1}):
            self.assertEqual(ar.detect_shared_role('/dev/null'), 'lift')


class ResolveLiftPortTests(unittest.TestCase):
    PORTS = {'arms': {'right': {'extra': [{'vid': 1, 'pid': 2, 'serial_number': 'S', 'location': '3-1.3.3', 'ids': [1, 2]}]}}}

    def com(self):
        from types import SimpleNamespace
        return [SimpleNamespace(device='/dev/x', vid=1, pid=2, serial_number='S', location='3-1.3.3')]

    def test_lift_found_on_shared_adapter(self):
        port = ar.resolve_lift_port({'vid': 1, 'pid': 2, 'location': '0-1.1.3'}, self.PORTS, self.com(), detect=lambda d: 'lift')
        self.assertEqual(port['device'], '/dev/x')

    def test_right_arm_on_shared_adapter_is_refused(self):
        with self.assertRaises(ValueError):
            ar.resolve_lift_port({'vid': 1, 'pid': 2, 'location': '0-1.1.3'}, self.PORTS, self.com(), detect=lambda d: 'right_split')

    def test_empty_shared_adapter_is_refused(self):
        with self.assertRaises(ValueError):
            ar.resolve_lift_port({'vid': 1, 'pid': 2, 'location': '0-1.1.3'}, self.PORTS, self.com(), detect=lambda d: 'empty')

    def test_registered_location_wins_without_probing(self):
        def boom(d):
            raise AssertionError('should not probe')
        port = ar.resolve_lift_port({'vid': 1, 'pid': 2, 'location': '3-1.3.3'}, self.PORTS, self.com(), detect=boom)
        self.assertEqual(port['location'], '3-1.3.3')


if __name__ == '__main__':
    unittest.main()
