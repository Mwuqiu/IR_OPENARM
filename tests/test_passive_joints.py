"""Passive-joint policy tests; all buses here are synthetic and hardware-free."""
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ir_openarm.cli.gravity_drag import GravityDragSession
from ir_openarm.identification import settings
from tests.test_identification import SyntheticBus
import tests.test_vr_hardware as vr_tests

ROOT = Path(__file__).resolve().parents[1]


class PassiveJointTests(unittest.TestCase):
    def backend(self):
        return vr_tests.HardwareTests().create(passive=True)

    def enable(self, backend):
        backend.authorize()
        with patch('ir_openarm.controller.time.sleep'):
            backend.enable(time.monotonic())
        backend.enable_time -= 4
        backend.position_ramp -= 4

    def command_for(self, bus, joint=6):
        return [item for item in bus.commands if item[0][0] == joint][-1]

    def assert_limp(self, bus, measured):
        args, kw = self.command_for(bus)
        self.assertEqual(args[1:4], (0.0, 0.0, measured))
        self.assertEqual(kw['dq'], 0.0)
        self.assertEqual(kw['tau'], 0.0)

    def test_enable_excludes_j6_and_limp_frames_hold_gravity_route(self):
        b = self.backend()
        self.enable(b)
        expected = {1, 2, 3, 4, 5, 7}
        for s in b.sessions.values():
            self.assertEqual(s.bus.enabled, expected)
        measured = b.sessions['left'].bus.positions[6]
        b.cycle([])
        self.assert_limp(b.sessions['left'].bus, measured)
        b.action('gravity')
        b.cycle([])
        self.assert_limp(b.sessions['left'].bus, measured)
        start = np.array([b.frames['right'][i]['q_rad'] for i in range(1, 8)])
        route = {'schema': 1, 'name': 'passive', 'phases': [{
            'side': 'right', 'grip': {'left': 0, 'right': 0},
            'q_rad': [start.tolist(), (start + np.array([.01, 0, 0, 0, 0, 2., 0])).tolist()],
        }]}
        b.action('hold')
        b.position_ramp -= 4
        b.load_route(route)
        b.action('route')
        self.assertTrue(b.last_action['ok'], b.last_action)
        b.cycle([])
        self.assert_limp(b.sessions['right'].bus, b.sessions['right'].bus.positions[6])

    def test_passive_state_one_and_fault_are_tolerated_and_logged(self):
        for state in (1, 12):
            with self.subTest(state=state):
                b = self.backend()
                for s in b.sessions.values():
                    original = s.bus.status
                    def status(i, timeout=None, original=original, state=state):
                        row = original(i, timeout)
                        if i == 6:
                            row['state_code'] = state
                        return row
                    s.bus.status = status
                self.enable(b)
                b.cycle([])
                self.assertTrue(b.enabled)
                self.assertIsNone(b.fault)
                self.assertEqual(len([e for e in b.events if e['kind'] == 'passive_joint_state']), 2)

    def test_passive_feedback_loss_is_status_only_active_loss_still_latches(self):
        b = self.backend()
        self.enable(b)
        b.sessions['right'].bus.offline = 6
        b.cycle([])
        self.assertTrue(b.enabled)
        self.assertIsNone(b.fault)
        self.assertEqual(b.status()['control']['passive_feedback_stale'], {'right': [6]})
        self.assertEqual(sum(e['kind'] == 'passive_feedback_stale' for e in b.events), 1)

        b = self.backend()
        self.enable(b)
        b.sessions['right'].bus.offline = 7
        b.feedback_miss['right'] = time.monotonic() - b.config.get('feedback_loss_s', .4) - 1
        b.cycle([])
        self.assertFalse(b.enabled)
        self.assertIn('J7', b.fault)

    def test_passive_pose_and_route_gates_are_exempt(self):
        b = self.backend()
        b.sessions['left'].bus.positions[6] = 5.
        b.preflight()
        self.enable(b)
        b.cycle([])
        start = np.array([b.frames['left'][i]['q_rad'] for i in range(1, 8)])
        route = {'schema': 1, 'name': 'passive-gate', 'phases': [{
            'side': 'left', 'grip': {'left': 0, 'right': 0},
            'q_rad': [start.tolist(), (start + np.array([.01, 0, 0, 0, 0, 4., 0])).tolist()],
        }]}
        b.load_route(route)
        b.action('route')
        self.assertTrue(b.last_action['ok'], b.last_action)
        self.assertTrue(b.enabled)

    def test_drag_excludes_j6_and_tolerates_state_fault_with_limp_frame(self):
        config = settings(ROOT / 'config/gravity_drag_right.json')
        bus = SyntheticBus()
        session = GravityDragSession(bus, config)
        session.preflight()
        session.enable()
        self.assertEqual(bus.enabled, {1, 2, 3, 4, 5, 7})
        frame = session.read_frame(1)
        frame[6]['state_code'] = 12
        frame[6]['q_rad'] = 20.
        pending, rows = session.prepare_frame(frame, config['gravity_scale'])
        session.send_prepared(pending)
        self.assertEqual(rows['6']['kp'], 0.)
        self.assertEqual(rows['6']['kd'], 0.)
        self.assertEqual(rows['6']['feedforward_nm'], 0.)
        self.assertIsNone(rows['6']['limit_warning'])
        args, kw = [item for item in bus.commands if item[0][0] == 6][-1]
        self.assertEqual(args[0], 6)
        self.assertEqual(args[1:4], (0., 0., frame[6]['angle_rad']))
        self.assertEqual(kw['dq'], 0.)
        self.assertEqual(kw['tau'], 0.)

    def test_missing_passive_key_preserves_all_joint_behavior(self):
        config = settings(ROOT / 'config/gravity_drag_right.json')
        config.pop('passive_joints')
        bus = SyntheticBus()
        session = GravityDragSession(bus, config)
        session.preflight()
        session.enable()
        self.assertEqual(bus.enabled, set(range(1, 8)))


if __name__ == '__main__':
    unittest.main()
