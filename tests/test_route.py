"""Taught joint-space route: validation, start-pose gate, sequencing, speed, gripper hand-offs."""
import contextlib
import io
import math
import time
import unittest
from unittest.mock import patch

import numpy as np

from tests import test_vr_hardware as hw
from tests.test_keyboard_teleop import FollowingBus
from tests.test_vr_commissioning import calibration
from ir_openarm.identification import IDS
from ir_openarm.vr_gripper import VRGrippers


def line(a, b, step=math.radians(1.)):
    a, b = np.array(a, float), np.array(b, float)
    n = max(2, int(np.max(np.abs(b - a)) / step) + 1)
    return [(a + (b - a) * k / (n - 1)).tolist() for k in range(n)]


class RouteTests(unittest.TestCase):
    def backend(self):
        helper = hw.HardwareTests()
        b = helper.create()
        for s in b.sessions.values():
            cls = FollowingBus.make().__class__
            bus = cls()
            bus.positions[2] = .5 if s is b.sessions['right'] else -.5
            bus.positions[7] = .09
            bus.positions[8] = .25
            s.bus = bus
        b.grippers = VRGrippers(b.sessions, calibration())
        b.preflight()
        b.authorize()
        with patch('ir_openarm.controller.time.sleep'):
            b.enable(time.monotonic())
        b.enable_time -= 4
        b.position_ramp -= 4
        return b

    def route(self, b, grip_right=(0, 1)):
        start = {s: np.array([b.frames[s][i]['q_rad'] for i in IDS]) for s in ('left', 'right')}
        end_r = start['right'] + np.array([.12, .05, 0, 0, 0, -.1, 0])
        end_l = start['left'] + np.array([-.1, 0, 0, 0, .08, .12, 0])
        return {'schema': 1, 'name': 't', 'phases': [
            {'side': 'right', 'grip': {'left': 0, 'right': grip_right[0]}, 'q_rad': line(start['right'], end_r)},
            {'side': 'left', 'grip': {'left': 1, 'right': grip_right[1]}, 'q_rad': line(start['left'], end_l)}]}, end_l, end_r

    def tick(self, b, now):
        b.last_tick = now - 1 / 60
        with contextlib.redirect_stdout(io.StringIO()):
            b.cycle([], now)

    def run_route(self, b, seconds=400, hz=60., action='route'):
        clock = time.monotonic()
        b.action(action, now=clock)
        self.assertTrue(b.last_action['ok'], b.last_action)
        log = []
        for _ in range(int(seconds * hz)):
            clock += 1 / hz
            self.tick(b, clock)
            log.append((clock, {s: [b.sessions[s].bus.positions[i] for i in IDS] for s in ('left', 'right')},
                        b.sim.mode, [b.sessions[s].bus.positions[8] for s in ('left', 'right')]))
            if b.route_run is None:
                break
        return log

    def test_route_loaded_validates_shape_and_step(self):
        b = self.backend()
        good, _, _ = self.route(b)
        b.load_route(good)
        bad = dict(good, phases=[dict(good['phases'][0], q_rad=[good['phases'][0]['q_rad'][0], [9.] * 7])])
        with self.assertRaises(ValueError):
            b.load_route(bad)
        with self.assertRaises(ValueError):
            b.load_route({'schema': 1, 'phases': []})

    def test_refuses_to_start_far_from_taught_start_pose(self):
        b = self.backend()
        r, _, _ = self.route(b)
        b.load_route(r)
        for i in IDS:
            b.sessions['left'].bus.positions[i] += 2.5       # ~143 deg, beyond the 120 deg approach limit
        self.tick(b, time.monotonic())                   # the next control cycle reads the new pose
        b.action('route', now=time.monotonic())
        self.assertFalse(b.last_action['ok'])
        self.assertIn('离示教起点太远', b.last_action['message'])
        self.assertTrue(b.enabled)
        self.assertEqual(b.sim.mode, 'hold')

    def test_start_error_up_to_the_limit_is_approached_one_arm_at_a_time(self):
        b = self.backend()
        r, end_l, end_r = self.route(b)
        b.load_route(r)
        for sd in ('left', 'right'):
            for i in IDS:
                b.sessions[sd].bus.positions[i] += .5        # ~29 deg on BOTH arms
        self.tick(b, time.monotonic())
        log = self.run_route(b, seconds=600)
        self.assertTrue(b.last_action['ok'], b.last_action)
        np.testing.assert_allclose(np.array(log[-1][1]['left']), end_l, atol=math.radians(.5))
        np.testing.assert_allclose(np.array(log[-1][1]['right']), end_r, atol=math.radians(.5))
        both = 0
        for a_, b_ in zip(log, log[1:]):
            dt = b_[0] - a_[0]
            vl = max(abs(np.array(b_[1]['left']) - np.array(a_[1]['left']))) / dt
            vr = max(abs(np.array(b_[1]['right']) - np.array(a_[1]['right']))) / dt
            both += vl > .02 and vr > .02
        self.assertEqual(both, 0)

    def test_small_start_error_is_approached_slowly_then_route_runs(self):
        b = self.backend()
        r, end_l, end_r = self.route(b)
        b.load_route(r)
        for i in IDS:
            b.sessions['left'].bus.positions[i] += .15       # ~8.6 deg off the taught start
        self.tick(b, time.monotonic())
        log = self.run_route(b)
        self.assertEqual(b.route_run, None)
        self.assertTrue(b.last_action['ok'], b.last_action)
        np.testing.assert_allclose(np.array(log[-1][1]['left']), end_l, atol=math.radians(.5))
        peak = max(max(abs(np.array(b_[1]['left']) - np.array(a_[1]['left']))) / (b_[0] - a_[0])
                   for a_, b_ in zip(log, log[1:]))
        self.assertLessEqual(peak, b.ROUTE_SPEED * 1.1)

    def test_route_only_offered_in_hold_when_loaded(self):
        b = self.backend()
        self.assertNotIn('route', b.allowed_actions())
        r, _, _ = self.route(b)
        b.load_route(r)
        self.assertIn('route', b.allowed_actions())

    def test_full_route_reaches_end_pose_one_arm_at_a_time_within_speed_limit(self):
        b = self.backend()
        r, end_l, end_r = self.route(b)
        b.load_route(r)
        log = self.run_route(b)
        self.assertIsNone(b.route_run)
        self.assertEqual(b.sim.mode, 'hold')
        self.assertTrue(b.last_action['ok'])
        last = log[-1][1]
        # the follower bus tracks the commanded path; end pose within 0.5 deg
        np.testing.assert_allclose(np.array(last['right']) * 1, end_r * 1, atol=math.radians(.5))
        np.testing.assert_allclose(np.array(last['left']), end_l, atol=math.radians(.5))
        # never both arms moving at once
        prev = None
        both = 0
        peak = 0.
        for t, q, mode, g in log:
            if prev:
                dt = t - prev[0]
                vl = max(abs(np.array(q['left']) - np.array(prev[1]['left']))) / dt
                vr = max(abs(np.array(q['right']) - np.array(prev[1]['right']))) / dt
                if vl > .02 and vr > .02:
                    both += 1
                peak = max(peak, vl, vr)
            prev = (t, q)
        self.assertEqual(both, 0)
        self.assertLessEqual(peak, b.ROUTE_SPEED * 1.1)

    def test_route_back_reverses_order_and_direction(self):
        b = self.backend()
        r, end_l, end_r = self.route(b)
        b.load_route(r)
        # forward route reaches the grasp pose
        log = self.run_route(b)
        self.assertEqual(b.sim.mode, 'hold')
        np.testing.assert_allclose(np.array(log[-1][1]['left']), end_l, atol=math.radians(.5))
        # now go back: back_phases must start from the grasp pose and end at the start pose
        self.assertEqual(len(b.route['back_phases']), len(b.route['phases']))
        self.assertEqual(b.route['back_phases'][0]['side'], b.route['phases'][-1]['side'])
        log2 = self.run_route(b, action='route_back')
        self.assertEqual(b.sim.mode, 'hold')
        # ends back at the original start pose (bus positions at route start)
        start_l = np.array([b.frames['left'][i]['q_rad'] for i in range(1, 8)])
        # the forward route ended at end_l/end_r; the back route should return near the
        # pose the bus had at the very beginning of this test's forward run
        first = log[0][1]
        np.testing.assert_allclose(np.array(log2[-1][1]['left']), np.array(first['left']), atol=math.radians(1.5))
        np.testing.assert_allclose(np.array(log2[-1][1]['right']), np.array(first['right']), atol=math.radians(1.5))

    def test_gripper_must_reach_goal_before_arm_moves_and_timeout_holds_without_disable(self):
        b = self.backend()
        r, _, _ = self.route(b, grip_right=(0, 1))
        b.load_route(r)
        b.ROUTE_GRIP_TIMEOUT_S = 1.
        # freeze the right gripper: it can never reach its commanded goal
        g = b.sessions['right'].bus
        orig = g.control_mit
        g.control_mit = lambda i, kp, kd, q, dq=0., tau=0.: None if i == 8 else orig(i, kp, kd, q, dq=dq, tau=tau)
        b.sessions['left'].bus.positions[8] = .25
        # phase 1 needs right gripper 'closed' (0); calibration closed_rad=0, current .25 -> must move
        log = self.run_route(b, seconds=6)
        self.assertTrue(b.enabled)                       # no disable
        self.assertIsNone(b.fault)
        self.assertFalse(b.last_action['ok'])
        self.assertIn('夹爪', b.last_action['message'])
        self.assertEqual(b.sim.mode, 'hold')
        start = np.array([b.frames['right'][i]['q_rad'] for i in IDS])
        moved = max(abs(np.array(log[-1][1]['right']) - np.array(log[0][1]['right'])))
        self.assertLess(moved, math.radians(.5))         # arm never started


if __name__ == '__main__':
    unittest.main()
