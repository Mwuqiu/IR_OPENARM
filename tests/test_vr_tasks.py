"""Task separation and physical zero-to-ready handoff, without hardware access."""
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

if sys.version_info < (3, 12):
    raise unittest.SkipTest('Use .venv-sim Python 3.12')

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'sim'))
from ir_openarm.vr_core import DualArmVR, SIM_DIR
from ir_openarm.joint_trajectory import ReadyTransition
from dual_motion import Choreography
from build_teleop_scene import build_teleop_scene
from tests.test_vr_sim import packet


class TaskTests(unittest.TestCase):
    def test_empty_scene_preserves_robot_and_source_task_assets(self):
        source = SIM_DIR/'openarm_v2_dual.xml'
        digest = hashlib.sha256(source.read_bytes()).digest()
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp)/'empty.xml'
            build_teleop_scene(source, target)
            first = target.read_bytes()
            build_teleop_scene(source, target)
            self.assertEqual(first, target.read_bytes())
            root = ET.parse(target).getroot()
            self.assertIsNone(root.find(".//body[@name='task_table']"))
            self.assertIsNone(root.find(".//body[@name='task_cube']"))
        self.assertEqual(digest, hashlib.sha256(source.read_bytes()).digest())
        empty = DualArmVR(task='teleop')
        table = DualArmVR(task='pick-place')
        self.assertIsNone(empty.task)
        self.assertIsNotNone(table.task)
        for side, a in empty.arms.items():
            np.testing.assert_allclose(a['limits'], table.arms[side]['limits'])
            for i in range(1, 7):
                name = f'openarm_{side}_link{i}'
                self.assertEqual(empty.model.body(name).mass, table.model.body(name).mass)

    def test_zero_startup_physics_blocks_input_and_requires_fresh_clutch(self):
        sim = DualArmVR(task='teleop', start_at_zero=True)
        for a in sim.arms.values():
            np.testing.assert_array_equal(sim.data.qpos[a['q']], np.zeros(7))
            np.testing.assert_array_equal(a['command'], np.zeros(7))
        sim.accept(packet(False), 0.)
        sim.accept(packet(True), .01)
        self.assertFalse(any(a['engaged'] for a in sim.arms.values()))
        peak_speed = 0.
        while sim.startup:
            sim.step(20)
            peak_speed = max(peak_speed, *(np.max(np.abs(sim.data.qvel[a['dof']])) for a in sim.arms.values()))
            self.assertLess(sim.data.time, 18.)
        self.assertLess(peak_speed, .2)
        for a in sim.arms.values():
            np.testing.assert_allclose(sim.data.qpos[a['q']], a['home'], atol=.001)
        sim.accept(packet(True), 20.)
        self.assertFalse(any(a['engaged'] for a in sim.arms.values()))
        sim.accept(packet(False), 20.01)
        sim.accept(packet(True), 20.02)
        self.assertTrue(all(a['engaged'] for a in sim.arms.values()))
        for side, a in sim.arms.items():
            np.testing.assert_allclose(a['raw_target'][0], sim.tcp(side)[0])

    def test_stop_cancels_startup_and_holds_current_pose(self):
        sim = DualArmVR(task='teleop', start_at_zero=True)
        sim.step(3000)
        before = {s: sim.data.qpos[a['q']].copy() for s, a in sim.arms.items()}
        sim.accept({'session': 'stop', 'action': 'stop'}, 3.)
        self.assertIsNone(sim.startup)
        for side, a in sim.arms.items():
            np.testing.assert_allclose(a['command'], before[side])
        sim.step(2000)
        for side, a in sim.arms.items():
            np.testing.assert_allclose(sim.data.qpos[a['q']], before[side], atol=.002)

    def test_demo_starts_at_zero_and_transition_rejects_excess_speed(self):
        sim = DualArmVR(task='teleop', start_at_zero=True)
        sim.startup = None
        demo = Choreography(sim)
        self.assertEqual(demo.duration, 36.)
        for q, dq in demo.sample(0.)[1].values():
            np.testing.assert_array_equal(q, np.zeros(7))
            np.testing.assert_array_equal(dq, np.zeros(7))
        for side, (q, dq) in demo.sample(12.)[1].items():
            np.testing.assert_allclose(q, sim.arms[side]['home'])
            np.testing.assert_array_equal(dq, np.zeros(7))
        with self.assertRaisesRegex(ValueError, 'speed/acceleration'):
            ReadyTransition(sim, duration=.1)


if __name__ == '__main__':
    unittest.main()
