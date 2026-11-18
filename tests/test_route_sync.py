"""Sync route: both arms move together on a shared timeline, end poses reached, grippers change on schedule."""
import contextlib
import io
import math
import time
import unittest
from unittest.mock import patch

import numpy as np

from tests.test_route import RouteTests
from ir_openarm.identification import IDS


def line(a, b, step=math.radians(1.)):
    a, b = np.array(a, float), np.array(b, float)
    n = max(2, int(np.max(np.abs(b - a)) / step) + 1)
    return [(a + (b - a) * k / (n - 1)).tolist() for k in range(n)]


class SyncRouteTests(unittest.TestCase):
    def setUp(self):
        self.t = RouteTests()
        self.b = self.t.backend()
        self.now = time.monotonic()

    def tick(self, n=1, dt=1 / 60.):
        for _ in range(n):
            self.now += dt
            self.t.tick(self.b, self.now)

    def build(self, n=40):
        b = self.b
        start = {s: np.array([b.frames[s][i]['q_rad'] for i in IDS]) for s in ('left', 'right')}
        end_l = start['left'] + np.array([.1, 0, 0, 0, .08, .12, 0])
        end_r = start['right'] + np.array([.12, .05, 0, 0, 0, -.1, 0])
        q = {'left': np.array(line(start['left'], end_l, .6 * math.radians(1))),
             'right': np.array(line(start['right'], end_r, .6 * math.radians(1)))}
        m = max(len(q['left']), len(q['right']))
        for s in q:
            while len(q[s]) < m:
                q[s] = np.vstack([q[s], q[s][-1:]])
        grip = {'left': [0] * (m // 2) + [1] * (m - m // 2), 'right': [1] * m}
        return {'schema': 2, 'sync': True, 'name': 't', 'q': {s: q[s].tolist() for s in q}, 'grip': grip,
                'lift_raw_angle_rad_at_teach': None}, end_l, end_r

    def run_route(self, b, seconds=120, hz=60., action='route'):
        clock = [self.now]
        b.action(action, now=clock[0])
        assert b.last_action['ok'], b.last_action
        log = []
        for _ in range(int(seconds * hz)):
            clock[0] += 1 / hz
            self.t.now = clock[0]
            self.t.tick(b, clock[0])
            log.append((clock[0], {s: [b.sessions[s].bus.positions[i] for i in IDS] for s in ('left', 'right')},
                        b.sim.mode, [b.sessions[s].bus.positions[8] for s in ('left', 'right')]))
            if b.route_run is None:
                break
        self.now = clock[0]
        return log

    def test_both_arms_move_together_and_reach_end(self):
        b = self.b
        r, end_l, end_r = self.build()
        b.load_route(r)
        self.assertIn('route', b.allowed_actions())
        log = self.run_route(b)
        self.assertIsNone(b.route_run)
        self.assertEqual(b.sim.mode, 'hold')
        self.assertTrue(b.last_action['ok'])
        np.testing.assert_allclose(np.array(log[-1][1]['left']), end_l, atol=math.radians(.5))
        np.testing.assert_allclose(np.array(log[-1][1]['right']), end_r, atol=math.radians(.5))
        both = sum(1 for a_, b_ in zip(log, log[1:])
                   if max(abs(np.array(b_[1]['left']) - np.array(a_[1]['left']))) > .02 * (b_[0] - a_[0])
                   and max(abs(np.array(b_[1]['right']) - np.array(a_[1]['right']))) > .02 * (b_[0] - a_[0]))
        self.assertGreater(both, 0)
        peak = max(max(max(abs(np.array(b_[1][s]) - np.array(a_[1][s]))) / (b_[0] - a_[0]) for s in ('left', 'right'))
                   for a_, b_ in zip(log, log[1:]))
        self.assertLessEqual(peak, b.ROUTE_SPEED * 1.1)

    def test_grippers_open_before_arms_move_and_end_in_gravity(self):
        b = self.b
        r, end_l, end_r = self.build()
        r['grip'] = {'left': [1] * len(r['grip']['left']), 'right': [1] * len(r['grip']['right'])}
        r['end_mode'] = 'gravity'
        b.load_route(r)
        start_q = {s: [b.sessions[s].bus.positions[i] for i in IDS] for s in ('left', 'right')}
        log = self.run_route(b)
        # arms did not move until both grippers had opened
        first_move = next(k for k, e in enumerate(log) if max(abs(np.array(e[1]['left']) - np.array(start_q['left']))) > .01)
        open_pos = log[-1][3]
        self.assertTrue(all(abs(e[3][i] - open_pos[i]) < .03 for e in log[first_move:] for i in (0, 1)),
                        'arms moved before grippers reached open')
        self.assertGreater(log[first_move][0] - log[0][0], .3)
        self.assertEqual(b.sim.mode, 'gravity')
        self.assertTrue(b.enabled)
        self.assertTrue(b.last_action['ok'])

    def test_route_back_opens_first_then_returns_to_start(self):
        b = self.b
        r, end_l, end_r = self.build()
        r['grip'] = {s: [1] * len(r['grip'][s]) for s in r['grip']}
        b.load_route(r)
        start = {s: np.array([b.sessions[s].bus.positions[i] for i in IDS]) for s in ('left', 'right')}
        self.run_route(b)
        log = self.run_route(b, action='route_back')
        self.assertEqual(b.sim.mode, 'hold')
        self.assertTrue(b.last_action['ok'], b.last_action)
        for s in ('left', 'right'):
            np.testing.assert_allclose(np.array(log[-1][1][s]), start[s], atol=math.radians(.6))
        open_pos = log[-1][3]
        first_move = next(k for k, e in enumerate(log) if max(abs(np.array(e[1]['left']) - np.array(log[0][1]['left']))) > .01)
        self.assertTrue(all(abs(e[3][i] - open_pos[i]) < .03 for e in log[first_move:] for i in (0, 1)))

    def test_stalled_gripper_does_not_block_arms(self):
        b = self.b
        r, end_l, end_r = self.build()
        r['grip'] = {s: [1] * len(r['grip'][s]) for s in r['grip']}
        b.load_route(r)
        bus = b.sessions['left'].bus
        orig = bus.positions[8]
        class Pin(dict):
            pass
        # freeze the left gripper where it is: emulate an obstruction
        step = b.sessions['left'].bus.__class__
        frozen = bus.positions[8]
        real_cycle = b.cycle
        def cycle(*a, **k):
            bus.positions[8] = frozen
            return real_cycle(*a, **k)
        b.cycle = cycle
        log = self.run_route(b)
        self.assertEqual(b.sim.mode, 'hold')
        self.assertTrue(b.last_action['ok'], b.last_action)
        np.testing.assert_allclose(np.array(log[-1][1]['left']), end_l, atol=math.radians(.6))

    def test_invalid_sync_route_rejected(self):
        b = self.b
        with self.assertRaises(ValueError):
            b.load_route({'schema': 2, 'sync': True, 'q': {'left': [[0] * 7], 'right': [[0] * 7]}, 'grip': {'left': [0], 'right': [0]}})
        with self.assertRaises(ValueError):
            b.load_route({'schema': 2, 'sync': True, 'q': {'left': [[0] * 7, [9] * 7], 'right': [[0] * 7, [0] * 7]}, 'grip': {'left': [0, 0], 'right': [0, 0]}})


if __name__ == '__main__':
    unittest.main()
