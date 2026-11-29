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


if __name__ == '__main__':
    unittest.main()
