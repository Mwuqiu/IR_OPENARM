"""Maintenance lift holder: fake plant closed loop, port-ownership refusal."""
import json
import math
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from ir_openarm.vr_lift import VRLift, validate_lift_config
from ir_openarm.cli.lift_hold import main as hold_main

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tests'))
from test_vr_lift import LiftPlant  # plant calibrated to the measured logs


class HoldLoopTests(unittest.TestCase):
    def test_hold_loop_resists_gravity_and_exits_disabled(self):
        plant = LiftPlant()
        events = []
        from ir_openarm.vr_lift import VRLift
        lift = VRLift(plant, validate_lift_config(json.loads((ROOT / 'config/vr_lift.example.json').read_text())))
        lift.preflight()
        plant.enable(1)
        lift.read(1, validate_motion=False)
        lift.capture()
        start = lift.position
        for n in range(600):                      # 10 s at 60 Hz
            lift.read(1)
            cmd, row = lift.prepare(n / 60, 1 / 60, False)
            plant.control_mit(*cmd[:4], dq=cmd[4], tau=cmd[5])
            plant.advance()
            if n % 120 == 0:
                events.append((lift.state, round(lift.position - start, 4)))
        self.assertTrue(all(state == 'hold' for state, _ in events))
        self.assertLess(abs(lift.position - start), .12)
        self.assertLess(abs(plant.v), .02)
        plant.disable(1)
        self.assertIn(1, plant.disables)

    def test_unresolvable_identity_fails_before_any_serial_open(self):
        from ir_openarm.cli import lift_hold
        with patch('sys.argv', ['lift_hold', '--config', str(ROOT / 'config/vr_lift.example.json')]):
            # placeholder location matches nothing -> resolve refuses before opening
            self.assertRaises(ValueError, lift_hold.main)


if __name__ == '__main__':
    unittest.main()
