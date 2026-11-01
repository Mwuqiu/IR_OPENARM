import json
from pathlib import Path
import unittest
import numpy as np
from autonomous_friction_tune import expanded_plan


class ExpandedPlanTests(unittest.TestCase):
    def test_larger_faster_plan_retains_start_center_and_wrist_bounds(self):
        root=Path(__file__).resolve().parents[1]
        original=json.loads((root/'logs/friction_probe_ready_20261027/ready_plan.json').read_text())
        p=expanded_plan(original)
        self.assertEqual(p['nodes_rad'][0],original['nodes_rad'][0])
        self.assertEqual(p['center_rad'],original['center_rad'])
        self.assertEqual(p['amplitude_deg'],[6.]*6+[1.5])
        self.assertLess(p['times_s'][-1],original['times_s'][-1])
        center=np.asarray(p['center_rad'])
        for n,phase in enumerate(p['phases']):
            self.assertAlmostEqual(phase['start_s'],p['times_s'][n])
            self.assertAlmostEqual(phase['end_s'],p['times_s'][n+1])
            if phase['joint'] is not None:
                delta=np.asarray(p['nodes_rad'][n+1])-center
                old=np.asarray(original['nodes_rad'][n+1])-center
                np.testing.assert_allclose(delta,old*np.array([2.]*6+[1.]))

    def test_rejects_mismatched_segments(self):
        with self.assertRaises(ValueError):expanded_plan(dict(nodes_rad=[],phases=[]))
