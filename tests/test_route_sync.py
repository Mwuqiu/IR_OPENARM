"""Sync route (schema 2): both arms advance on one shared progress; grippers open/close at the
progress where they did in the demonstration (arms stop there until the gripper arrived)."""
import math
import time
import unittest

import numpy as np

from tests.test_route import RouteTests, line
from ir_openarm.identification import IDS

SIDES = ('left', 'right')


class SyncRouteTests(unittest.TestCase):
    def setUp(self):
        self.t = RouteTests()
        self.b = self.t.backend()
        self.now = time.monotonic()

    def route(self, events=None, start_grip=(0, 0), end_mode='gravity'):
        b = self.b
        s = {sd: np.array([b.frames[sd][i]['q_rad'] for i in IDS]) for sd in SIDES}
        e = {'left': s['left'] + np.array([-.1, 0, 0, 0, .08, .12, 0]), 'right': s['right'] + np.array([.12, .05, 0, 0, 0, -.1, 0])}
        ev = events if events is not None else {'left': [{'u': .6, 'goal': 1}, {'u': .95, 'goal': 0}], 'right': [{'u': .4, 'goal': 1}, {'u': .95, 'goal': 0}]}
        return {'schema': 2, 'sync': True, 'name': 't', 'paths': {sd: line(s[sd], e[sd]) for sd in SIDES}, 'events': ev,
                'start_grip': {'left': start_grip[0], 'right': start_grip[1]}, 'end_mode': end_mode,
                'lift_raw_angle_rad_at_teach': None}, s, e

    def run_route(self, action='route', seconds=300, hz=60.):
        b = self.b
        b.action(action, now=self.now)
        self.assertTrue(b.last_action['ok'], b.last_action)
        log = []
        for _ in range(int(seconds * hz)):
            self.now += 1 / hz
            self.t.tick(b, self.now)
            log.append((self.now, {sd: np.array([b.sessions[sd].bus.positions[i] for i in IDS]) for sd in SIDES},
                        b.sim.mode, [b.sessions[sd].bus.positions[8] for sd in SIDES]))
            if b.route_run is None:
                break
        return log

    def test_both_arms_move_together_end_in_gravity(self):
        r, s, e = self.route()
        self.b.load_route(r)
        log = self.run_route()
        self.assertEqual(self.b.sim.mode, 'gravity')
        self.assertTrue(self.b.enabled)
        last_moving = [x for x in log if x[2] == 'moving_route'][-1]
        for sd in SIDES:
            np.testing.assert_allclose(last_moving[1][sd], e[sd], atol=math.radians(.6))
        both = sum(1 for a, c in zip(log, log[1:])
                   if all(np.abs(c[1][sd] - a[1][sd]).max() > .02 * (c[0] - a[0]) for sd in SIDES))
        self.assertGreater(both, 100)

    def test_gripper_moves_where_demonstrated_not_at_start(self):
        r, s, e = self.route()
        self.b.load_route(r)
        log = self.run_route()
        g = np.array([x[3][1] for x in log])
        arm = np.array([np.abs(x[1]['right'] - s['right']).max() / np.abs(e['right'] - s['right']).max() for x in log])
        closed = g[0]   # taught close; a free fake jaw squeezes past it (route_squeeze), so min() is not 'closed'
        # first time right gripper is opened after the arm started moving
        moved = int(np.argmax(arm > .02))
        k = moved + int(np.argmax(g[moved:] > closed + .1))
        self.assertGreater(arm[k], .3)       # opens near u=.4, not at the start
        self.assertLess(arm[k], .6)
        self.assertLess(np.abs(log[k + 20][1]['right'] - log[k][1]['right']).max(), math.radians(1.))

    def test_open_at_start_is_done_before_arms_move(self):
        r, s, e = self.route(events={'left': [], 'right': []}, start_grip=(1, 1))
        self.b.load_route(r)
        log = self.run_route()
        first = next(i for i, x in enumerate(log) if np.abs(x[1]['left'] - s['left']).max() > .01)
        op = log[-1][3]
        self.assertTrue(all(abs(x[3][i] - op[i]) < .03 for x in log[first:] for i in (0, 1)))

    def test_route_back_returns_to_start(self):
        r, s, e = self.route()
        self.b.load_route(r)
        self.run_route()
        self.b.action('hold', now=self.now)
        for _ in range(400):
            self.now += 1 / 60.
            self.t.tick(self.b, self.now)
        log = self.run_route('route_back')
        self.assertEqual(self.b.sim.mode, 'hold')
        for sd in SIDES:
            np.testing.assert_allclose(log[-1][1][sd], s[sd], atol=math.radians(.8))

    def test_console_route_survives_stale_controller_heartbeat(self):
        r, s, e = self.route()
        self.b.load_route(r)
        self.b.last_packet = self.now - 30.      # operator's controller stream went quiet long ago
        log = self.run_route()
        self.assertEqual(self.b.sim.mode, 'gravity')
        self.assertTrue(self.b.enabled)
        last_moving = [x for x in log if x[2] == 'moving_route'][-1]
        for sd in SIDES:
            np.testing.assert_allclose(last_moving[1][sd], e[sd], atol=math.radians(.6))

    def test_invalid_rejected(self):
        b = self.b
        z = [[0] * 7, [0] * 7]
        with self.assertRaises(ValueError):
            b.load_route({'schema': 2, 'sync': True, 'paths': {'left': [[0] * 7], 'right': z}, 'start_grip': {'left': 0, 'right': 0}})
        with self.assertRaises(ValueError):
            b.load_route({'schema': 2, 'sync': True, 'paths': {'left': [[0] * 7, [9] * 7], 'right': z}, 'start_grip': {'left': 0, 'right': 0}})
        with self.assertRaises(ValueError):
            b.load_route({'schema': 2, 'sync': True, 'paths': {'left': z, 'right': z}, 'start_grip': {'left': 0, 'right': 0},
                          'events': {'left': [{'u': 1.5, 'goal': 1}], 'right': []}})


if __name__ == '__main__':
    unittest.main()
