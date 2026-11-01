"""Holding must retain positional stiffness during prolonged input rejection."""
import unittest
from unittest.mock import patch

import numpy as np

from tests.test_continuous_control import CONFIG, align, target_packet
from tests.test_preview_control import frame
from continuous_control import ContinuousDualArmVR
from hold_disturbance_probe import run


class HoldDisturbanceTests(unittest.TestCase):
    def test_rejection_and_missing_tracking_hold_against_external_load(self):
        baseline = run('released')
        for case in ('unreachable', 'clearance', 'missing_controller'):
            with self.subTest(case=case):
                result = run(case)
                self.assertLess(result['max_command_drift_rad'], 1e-12)
                self.assertAlmostEqual(result['final_z_drop_mm'], baseline['final_z_drop_mm'], delta=.1)
                # A finite PD load deflection is expected, continued drift is not.
                self.assertLess(abs(result['samples'][-1]['z_drop_mm']-
                                    result['samples'][-61]['z_drop_mm']), .1)

    def test_hold_anchor_survives_guard_reason_change_and_clears_on_recovery(self):
        sim = ContinuousDualArmVR(CONFIG)
        d = align(sim)
        d.feed(frame(0, grip=True), physics=True)
        d.feed(target_packet(sim, [.4, 0, 0]), physics=True)
        anchors = {s: a['command'].copy() for s, a in sim.arms.items()}
        with patch.object(sim.clearance, 'minimum', return_value=.001):
            d.feed(target_packet(sim, [-.01, 0, 0]), physics=True)
        for s, a in sim.arms.items():
            np.testing.assert_array_equal(a['command'], anchors[s])
        d.feed(target_packet(sim, [-.01, 0, 0]), physics=True)
        self.assertTrue(all(v is None for v in sim.guard_holds.values()))
        for _ in range(90):
            d.feed(target_packet(sim, [-.01, 0, 0]), physics=True)
        d.feed(target_packet(sim, [.4, 0, 0]))
        for s, a in sim.arms.items():
            np.testing.assert_array_equal(a['command'], sim.data.qpos[a['q']])
        d.feed(frame(0))
        self.assertTrue(all(v is None for v in sim.guard_holds.values()))


if __name__ == '__main__':
    unittest.main()
