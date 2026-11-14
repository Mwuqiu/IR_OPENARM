"""Real MuJoCo task regression: settle, contact-assisted pick, transport, release, reset."""
import sys
import unittest
from pathlib import Path

if sys.version_info < (3, 12):
    raise unittest.SkipTest('Task simulation uses Python 3.12 .venv-sim')

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'sim'))
from ir_openarm.vr_core import DualArmVR


class PickPlaceTests(unittest.TestCase):
    def test_cube_settles_on_table_and_nearby_closed_gripper_cannot_pick(self):
        sim = DualArmVR(task='pick-place')
        sim.step(1500)
        self.assertIsNone(sim.task.held_by)
        self.assertFalse(sim.task.success)
        np.testing.assert_allclose(sim.data.xpos[sim.task.cube], [.35, .32, .342], atol=.001)

    def test_full_pick_transport_drop_and_reset(self):
        sim = DualArmVR(task='pick-place')
        a = sim.arms['left']
        sim.step(500)
        rotation = sim.tcp('left')[1].copy()
        # tcp() is now the pinch centre itself (default control point), so the
        # grasp point is the IK target directly; only re-add any offset the
        # model site has beyond the configured tool point (none by default).
        offset = np.array([-.00143, 0, -.146]) - a['tcp_offset']
        cube = sim.data.xpos[sim.task.cube].copy()

        def move(grasp_point, seconds=2.5):
            q = sim.solve('left', (np.array(grasp_point) - rotation @ offset, rotation), iterations=200)
            start = a['command'].copy()
            for i in range(int(seconds * 1000)):
                t = (i+1)/(seconds*1000)
                a['command'] = start + (q-start) * t*t*(3-2*t)
                a['velocity'] = (q-start) * (6*t*(1-t)/seconds)
                sim.step()
            a['velocity'][:] = 0
            sim.step(300)

        a['grip_target'] = 1
        sim.step(800)
        move(cube + [0, 0, .06])
        move(cube)
        self.assertIsNone(sim.task.held_by)
        a['grip_target'] = 0
        sim.step(1200)
        self.assertEqual(sim.task.held_by, 'left')
        move(cube + [0, 0, .16])
        self.assertGreater(sim.data.xpos[sim.task.cube][2], .43)
        # An attached cube held over the basket must never count as success.
        move([.40, .08, .50], 4)
        self.assertFalse(sim.task.success)
        a['grip_target'] = 1
        sim.step(2000)
        self.assertIsNone(sim.task.held_by)
        self.assertTrue(sim.task.success)
        self.assertEqual(sim.task.status()['state'], 'success')
        self.assertLess(sim.data.xpos[sim.task.cube][2], .39)
        sim.accept({'session': 'reset-test', 'action': 'reset_task'}, 10.)
        self.assertFalse(sim.task.success)
        self.assertFalse(any(sim.data.eq_active[e] for e in sim.task.weld.values()))
        sim.step(500)
        np.testing.assert_allclose(sim.data.xpos[sim.task.cube], [.35, .32, .342], atol=.002)

    def test_hovering_cube_and_cube_outside_basket_never_count(self):
        sim = DualArmVR(task='pick-place')
        for pos in ([.40, .08, .55], [.55, .08, .36]):
            sim.data.qpos[sim.task.qa:sim.task.qa+3] = pos
            sim.data.qvel[:] = 0
            mujoco.mj_forward(sim.model, sim.data)
            for _ in range(600):
                sim.task.after_step()
            self.assertFalse(sim.task.success)


if __name__ == '__main__':
    unittest.main()
