"""Strength test ('最大力矩保持'): staged stiffness/torque, oscillation back-off, exit restores limits."""
import contextlib
import io
import time
import unittest

from tests.test_route import RouteTests
from ir_openarm.identification import IDS


class StrongTests(unittest.TestCase):
    def setUp(self):
        self.t = RouteTests()
        self.b = self.t.backend()
        self.now = time.monotonic()

    def tick(self, n=1, dt=1 / 60.):
        for _ in range(n):
            self.now += dt
            self.t.tick(self.b, self.now)

    def last_cmd(self, side, i):
        return [c for c in self.b.sessions[side].bus.commands if c[0][0] == i][-1][0]

    def test_only_offered_in_hold_and_exit_restores_normal_limits(self):
        b = self.b
        self.assertIn('strong', b.allowed_actions())
        b.action('strong', now=self.now)
        self.assertTrue(b.last_action['ok'])
        self.assertIsNotNone(b.strong)
        self.assertNotIn('strong', b.allowed_actions())
        b.action('hold', now=self.now)
        self.assertIsNone(b.strong)
        self.assertIsNone(b.grippers.strong)

    def test_stages_raise_gains_and_caps_to_peak_without_disabling(self):
        b = self.b
        b.action('strong', now=self.now)
        kp1_before = b.strong_gains(1)[0]
        self.assertEqual(b.strong_gains(1)[2], b.STRONG_CAP[0])         # cap is the peak from stage 0
        self.tick(int((b.STRONG_STAGE_S * len(b.STRONG_STAGES) + 3) * 60))
        self.assertTrue(b.enabled)
        self.assertIsNone(b.fault)
        self.assertEqual(b.strong['stage'], len(b.STRONG_STAGES) - 1)
        self.assertGreater(b.strong_gains(1)[0], kp1_before * 5)
        self.assertAlmostEqual(b.strong_gains(1)[0], b.STRONG_KP[0], places=6)
        g = b.grippers.strong
        self.assertAlmostEqual(g['budget'], b.STRONG_GRIP['budget'], places=6)
        self.assertAlmostEqual(g['kp'], b.STRONG_GRIP['kp'], places=6)
        # the gripper actually receives the wider command (kp, kd on the MIT frame)
        c = self.last_cmd('left', 8)
        self.assertAlmostEqual(c[1], b.STRONG_GRIP['kp'], places=3)

    def test_oscillation_steps_back_one_stage_and_locks_never_disables(self):
        b = self.b
        b.action('strong', now=self.now)
        self.tick(int((b.STRONG_STAGE_S * 3 + .5) * 60))
        stage = b.strong['stage']
        self.assertGreaterEqual(stage, 3)
        bus = b.sessions['right'].bus
        status = bus.status
        sign = [1]

        def shaking(i, timeout=None):
            row = status(i, timeout)
            if i == 4:
                sign[0] = -sign[0]
                row['velocity_rad_s'] = .5 * sign[0]
            return row
        bus.status = shaking
        self.tick(int(1.5 * 60))
        self.assertTrue(b.enabled)
        self.assertIsNone(b.fault)
        self.assertTrue(b.strong['locked'])
        self.assertEqual(b.strong['stage'], stage - 1)
        locked_stage = b.strong['stage']
        bus.status = status
        self.tick(int(8 * 60))
        self.assertEqual(b.strong['stage'], locked_stage)               # stays locked
        self.assertIn('strong_oscillation', [e['kind'] for e in b.events])

    def test_gripper_strength_has_no_stall_pause_and_wide_budget(self):
        b = self.b
        b.action('strong', now=self.now)
        self.tick(int((b.STRONG_STAGE_S * 6 + 1) * 60))
        # a gripper that cannot move (held shut by an object / by a hand)
        for side in ('left', 'right'):
            bus = b.sessions[side].bus
            orig = bus.control_mit
            bus.control_mit = lambda i, kp, kd, q, dq=0., tau=0., o=orig: None if i == 8 else o(i, kp, kd, q, dq=dq, tau=tau)
        b.grippers.targets['left'] += .0
        b.grippers.armed['left'] = True
        b.grippers.activated['left'] = True
        b.grippers.contact_hold['left'] = False
        self.tick(int(2 * 60))
        for side in ('left', 'right'):
            self.assertIsNone(b.grippers.paused[side])               # stall pause is off in the strength test
        # the budget itself is the wide one
        cmd, _ = b.grippers.prepare('left', 'hold', b.sim.arms['left'], 1 / 60., 1.)
        self.assertEqual(cmd[1], b.STRONG_GRIP['kp'])
        self.assertGreater(cmd[1] * 0.05, .8)                          # 5 deg error already exceeds the stock 0.8 Nm budget

if __name__ == '__main__':
    unittest.main()
