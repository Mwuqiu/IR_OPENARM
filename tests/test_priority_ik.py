"""Position-first IK: a saturated wrist must not cost position or pause the arm."""
import math
import unittest

import mujoco
import numpy as np

from ir_openarm.vr_core import DualArmVR, rotation_step, rotation_vector

J7_RANGE = (math.radians(-2.2), math.radians(12.5))   # measured left J7 working interval


FLANGE = {s: {'position_m': [0, 0, 0], 'quaternion_xyzw': [0, 0, 0, 1], 'calibrated': False}
          for s in ('left', 'right')}


def setup(j7_target=.6):
    # Control point pinned at the flange: these cases exercise the solver's
    # wrist-saturation logic, whose geometry is defined with J7 on the tool
    # axis (a pinch-centre offset couples J7 into position as well).
    sim = DualArmVR(task='teleop', config_overrides={'tcp_frames': FLANGE})
    a = sim.arms['left']
    a['limits'][6] = J7_RANGE
    probe = mujoco.MjData(sim.model)
    probe.qpos[:] = sim.data.qpos
    q = a['home'].copy()
    q[[0, 1, 3]] += [.15, -.1, .2]
    q[6] = j7_target                      # beyond the J7 working interval
    probe.qpos[a['q']] = q
    mujoco.mj_forward(sim.model, probe)
    return sim, a, sim.tcp('left', probe)


class PriorityIKTests(unittest.TestCase):
    def test_reachable_pose_still_converges_fully(self):
        sim, a, target = setup(j7_target=.1)      # inside the interval
        for _ in range(40):
            sim.solve('left', target)
        self.assertLess(a['diagnostics']['ik_error_m'], 5e-4)
        self.assertLess(a['diagnostics']['ik_error_rad'], math.radians(.5))

    def test_saturated_wrist_keeps_position_and_respects_limits(self):
        sim, a, target = setup()
        for _ in range(60):                       # successive control frames, warm-started
            q = sim.solve('left', target)
            a['command'] = q.copy()
        self.assertLess(a['diagnostics']['ik_error_m'], 2e-3)
        self.assertGreater(a['diagnostics']['ik_error_rad'], math.radians(5))   # genuinely unreachable
        self.assertTrue(np.all(q >= a['limits'][:, 0]) and np.all(q <= a['limits'][:, 1]))
        self.assertAlmostEqual(q[6], J7_RANGE[1] - .015, places=3)             # wrist parked at its limit

    def test_unreachable_orientation_is_reported_not_paused(self):
        # A 150 deg roll about the tool axis at the same position: with J7 at
        # ~15 deg no branch reaches it (45/90 deg rolls are reachable through
        # the redundant DoF and must keep converging).
        sim, a, _ = setup()
        sim.config.update(max_ik_position_error_m=.01, max_ik_rotation_error_rad=.15)
        p0, r0 = sim.tcp('left')
        target = (p0.copy(), r0 @ rotation_step(np.array([0., 0., 1.]), math.radians(150)))
        a.update(engaged=True, origin=(np.zeros(3), np.eye(3), p0, r0), target=(p0.copy(), r0.copy()),
                 raw_target=target, intent_target=target)
        for n in range(240):
            sim.last_receive = n / 60             # fresh input every frame, as from the headset
            sim.update(n / 60, 1 / 60)
            sim.data.qpos[a['q']] = a['command']  # ideal plant: arm tracks its command
            mujoco.mj_forward(sim.model, sim.data)
        self.assertIsNone(a['tracking_pause'])
        self.assertTrue(a['diagnostics']['orientation_limited'])
        self.assertGreater(sim.status()['left']['orientation_limited_deg'], 30)
        self.assertLess(np.linalg.norm(sim.tcp('left')[0] - target[0]), .002)
        self.assertLessEqual(a['command'][6], J7_RANGE[1])

    def test_default_control_point_is_the_model_pinch_centre(self):
        for task in ('teleop', 'pick-place'):
            sim = DualArmVR(task=task)
            for side in ('left', 'right'):
                site = sim.data.site_xpos[sim.model.site(f'task_{side}_grasp').id]
                np.testing.assert_allclose(sim.tcp(side)[0], site, atol=1e-9)
        explicit = DualArmVR(task='teleop', config_overrides={'tcp_frames': FLANGE})
        np.testing.assert_allclose(explicit.arms['left']['tcp_offset'], 0)

    def test_position_unreachable_still_holds(self):
        sim, a, _ = setup()
        sim.config.update(max_ik_position_error_m=.01, max_ik_rotation_error_rad=.15)
        p0, r0 = sim.tcp('left')
        target = (p0 + np.array([1.5, 0., 0.]), r0)             # far beyond reach
        a.update(engaged=True, origin=(np.zeros(3), np.eye(3), p0, r0), target=(p0.copy(), r0.copy()),
                 raw_target=target, intent_target=target)
        for n in range(240):
            sim.last_receive = n / 60
            sim.update(n / 60, 1 / 60)
            sim.data.qpos[a['q']] = a['command']
            mujoco.mj_forward(sim.model, sim.data)
        self.assertEqual((a['tracking_pause'] or {}).get('reason'), 'ik')


if __name__ == '__main__':
    unittest.main()
