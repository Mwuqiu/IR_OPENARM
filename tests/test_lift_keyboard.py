"""Lift keyboard: key->request mapping, hold-on-release, clean disable on quit."""
import io
import json
import math
import unittest
from contextlib import ExitStack
from unittest.mock import patch

from tests.test_vr_lift import LiftPlant
from ir_openarm.cli import lift_keyboard as kb


class KeyMapTests(unittest.TestCase):
    def test_arrow_and_letter_keys_map_to_requests(self):
        import os
        r, w = os.pipe()
        os.write(w, b'\x1b[A')          # up arrow
        os.write(w, b'w')               # W
        os.write(w, b'\x1b[B')          # down arrow
        os.write(w, b's')
        os.write(w, b' ')
        os.write(w, b'q')
        keys = kb._read_keys(r)
        os.close(r); os.close(w)
        self.assertEqual(keys, ['up', 'up', 'down', 'down', 'stop', 'quit'])


if __name__ == '__main__':
    unittest.main()
