"""Offline regression checks for interrupted VR/gripper commissioning work."""
import copy
import math
import time
import unittest
from unittest.mock import patch

import numpy as np
from tests import test_vr_hardware as hw
from tests.test_vr_sim import packet
from ir_openarm.vr_gripper import VRGrippers, validate_calibration
from ir_openarm.vr_hardware import coalesce_inputs
from ir_openarm.cli.teach_vr_grippers import rebind, teach
from ir_openarm.vr_core import rotation_step, rotation_vector


def calibration():
    return {'schema': 1, 'arms': {
        side: {'side': side, 'open_rad': op, 'closed_rad': cl,
               'usb_identity': {'vid': 1, 'pid': 2, 'serial_number': 'same', 'location': side}}
        for side, op, cl in [('left', 0., .5), ('right', .5, 0.)]}}


class GripperTests(unittest.TestCase):
    def create(self):
        b = hw.HardwareTests().create()
        for s in b.sessions.values():
            s.bus.positions[8] = .25
        b.grippers = VRGrippers(b.sessions, calibration())
        b.preflight()
        return b

    def enabled(self):
        b = self.create()
        b.authorize()
        with patch('ir_openarm.controller.time.sleep'):
            b.enable(time.monotonic())
        b.enable_time -= 4
        b.position_ramp -= 4
        return b

    def test_reject_unknown_side_endpoints_and_usb_identity(self):
        for bad in [None, {}, {'schema': 1, 'arms': []}]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_calibration(bad)
        for field, value in [('closed_rad', float('nan')), ('closed_rad', .01),
                             ('side', 'right'), ('usb_identity', {'serial_number': 'same'})]:
            c = calibration()
            c['arms']['left'][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_calibration(c)

    def test_preflight_and_teaching_never_write_control(self):
        b = self.create()
        buses = {side: s.bus for side, s in b.sessions.items()}
        ports = {side: row['usb_identity'] for side, row in calibration()['arms'].items()}
        endpoints = iter([('left', 0.), ('left', .5), ('right', .5), ('right', 0.)])
        def manual_move():
            side, q = next(endpoints)
            buses[side].positions[8] = q
            return ''
        with patch('ir_openarm.cli.teach_vr_grippers.time.sleep'):
            taught = teach(buses, ports, manual_move)
        self.assertEqual(taught['arms']['right']['closed_rad'], 0.)
        for bus in buses.values():
            self.assertFalse(bus.enabled)
            self.assertEqual(bus.commands, [])
            self.assertEqual(bus.disables, [])

    def test_teaching_rejects_enabled_or_moving_motor(self):
        b = self.create()
        buses = {side: s.bus for side, s in b.sessions.items()}
        buses['right'].enabled.add(4)
        with self.assertRaisesRegex(RuntimeError, '必须已失能'):
            teach(buses, {}, lambda: '')
        buses['right'].enabled.clear()
        status = buses['left'].status
        def moving(i, timeout=None):
            row = status(i, timeout)
            if i == 8: row['velocity_rad_s'] = .1
            return row
        buses['left'].status = moving
        ports = {side: row['usb_identity'] for side, row in calibration()['arms'].items()}
        with self.assertRaisesRegex(RuntimeError, '仍在运动'):
            teach(buses, ports, lambda: '')

    def test_rebind_keeps_endpoints_moves_usb_identity_and_checks_readings(self):
        b = self.create()
        buses = {side: s.bus for side, s in b.sessions.items()}
        ports = {side: {'vid': 1, 'pid': 2, 'serial_number': 'same', 'location': 'new-' + side} for side in buses}
        old = calibration()
        new = rebind(buses, ports, old)
        for side in ('left', 'right'):
            self.assertEqual(new['arms'][side]['usb_identity']['location'], 'new-' + side)
            self.assertEqual(new['arms'][side]['open_rad'], old['arms'][side]['open_rad'])
            self.assertEqual(new['arms'][side]['evidence']['rebind']['previous_usb_identity']['location'], side)
        self.assertTrue(all(not s.bus.commands and not s.bus.enabled for s in b.sessions.values()))
        buses['right'].positions[8] = 1.2              # outside the right taught interval [0, .5]
        with self.assertRaisesRegex(RuntimeError, '重新示教'):
            rebind(buses, ports, old)

    def test_trigger_must_release_then_opens_in_each_taught_direction(self):
        g = self.create().grippers
        for side, sign in [('left', -1), ('right', 1)]:
            arm = {'engaged': True, 'grip_target': 1.}
            for _ in range(10):
                cmd, _ = g.prepare(side, 'vr', arm, .03, 1.)
                self.assertEqual(cmd[3], .25)
            arm['grip_target'] = 0.
            g.prepare(side, 'vr', arm, .03, 1.)
            arm['grip_target'] = 1.
            previous = .25
            for _ in range(50):
                g.rows[side]['angle_rad'] = previous
                cmd, row = g.prepare(side, 'vr', arm, .03, 1.)
                self.assertGreaterEqual(sign*(cmd[3]-previous), 0.)
                self.assertLessEqual(abs(cmd[3]-previous), .2*.03+1e-9)
                self.assertLessEqual(abs(row['command_estimate_nm']), g.settings['torque_limit_nm']+1e-9)
                previous = cmd[3]
            arm['engaged'] = False
            cmd, _ = g.prepare(side, 'vr', arm, .03, 1.)
            self.assertEqual(cmd[3], previous)
            self.assertFalse(g.armed[side])

    def test_enable_disable_covers_all_sixteen_motors(self):
        b = self.enabled()
        self.assertTrue(b.status()['control']['gripper_enabled'])
        for s in b.sessions.values():
            self.assertEqual(s.bus.enabled, set(range(1, 9)))
        hw.HardwareTests().cycle(b)
        self.assertIsNone(b.fault)
        self.assertIn('8', b.last_rows['left'])
        self.assertTrue(b.disable())
        for s in b.sessions.values():
            self.assertFalse(s.bus.enabled)
            self.assertEqual(set(s.bus.disables), set(range(1, 9)))

    def test_partial_gripper_enable_failure_cleans_both_sides(self):
        b = self.create()
        b.authorize()
        b.sessions['right'].bus.fail_enable = 8
        with patch('ir_openarm.controller.time.sleep'):
            with self.assertRaisesRegex(RuntimeError, 'enable failed'):
                b.enable(time.monotonic())
        self.assertTrue(b.disable_confirmed)
        self.assertTrue(b.fault)
        self.assertTrue(all(not s.bus.enabled for s in b.sessions.values()))

    def test_gripper_feedback_loss_never_takes_the_arms_down(self):
        b = self.enabled()
        b.sessions['right'].bus.offline = 8
        b.grippers.missing['right'] = time.monotonic() - b.grippers.loss_s - 1
        hw.HardwareTests().cycle(b)
        # The arms keep running; only that gripper stops being commanded.
        self.assertTrue(b.enabled);self.assertIsNone(b.fault)
        self.assertTrue(b.grippers.lost['right']);self.assertFalse(b.grippers.lost['left'])
        self.assertIn('gripper_feedback_lost',[e['kind'] for e in b.events])
        b.sessions['right'].bus.commands.clear()
        hw.HardwareTests().cycle(b)
        self.assertTrue(all(c[0][0]!=8 for c in b.sessions['right'].bus.commands))
        # Recovery re-captures the target at the live angle (no stale replay).
        b.sessions['right'].bus.offline = None
        hw.HardwareTests().cycle(b)
        self.assertFalse(b.grippers.lost['right'])
        self.assertAlmostEqual(b.grippers.targets['right'],b.grippers.rows['right']['angle_rad'],places=6)

    def test_gripper_torque_budget_warns_without_disabling(self):
        b=self.enabled();g=b.grippers
        original=b.sessions['right'].bus.status
        def overloaded(i,**kwargs):
            row=original(i,**kwargs)
            if i==8:row['torque_feedback_nm']=g.settings['torque_limit_nm']+.25
            return row
        b.sessions['right'].bus.status=overloaded
        g.read_side('right',1)
        self.assertTrue(g.status(True)['right']['feedback_over_budget'])
        hw.HardwareTests().cycle(b)
        self.assertTrue(b.enabled);self.assertIsNone(b.fault)
        self.assertTrue(any(w['side']=='right' and w['motor']==8 and w['feedback_over_budget']
                            for w in b.status()['control']['effort_warnings']))
        self.assertAlmostEqual(g.rejected_feedback['right']['torque_feedback_nm'],1.05)
        self.assertAlmostEqual(g.rejected_feedback['right']['measured_torque_limit_nm'],1.)

    def test_disabled_coasting_gripper_does_not_invalidate_disable_ack(self):
        b=self.enabled()
        original=b.sessions['left'].bus.status
        def coasting(i,**kwargs):
            row=original(i,**kwargs)
            if i==8:
                row['velocity_rad_s']=.7
                row['angle_rad']=.6  # outside taught span, but state is off
            return row
        b.sessions['left'].bus.status=coasting
        self.assertTrue(b.disable('original torque fault',fault=True))
        self.assertEqual(b.fault,'original torque fault')
        self.assertFalse(b.last_disable_errors)

    def test_first_fault_survives_later_feedback_failure_without_disable_loop(self):
        b=self.enabled();events=[];b.log=events.append
        b.disable('left J1 torque cap',fault=True)
        n=len(events)
        b.sessions['left'].bus.offline=8
        for _ in range(3):hw.HardwareTests().cycle(b)
        self.assertEqual(len(events),n)
        self.assertEqual(b.fault,'left J1 torque cap')
        self.assertFalse(b.disable('later feedback issue',fault=True))
        self.assertEqual(b.fault,'left J1 torque cap')
        self.assertTrue(b.last_disable_errors)


class SmoothnessTests(unittest.TestCase):
    def test_coalesce_preserves_release_actions_disconnect_and_tracking_loss(self):
        a, c = packet(True), packet(True, [.01, 1.2, -.4])
        release = packet(False)
        action = {'session': 'test', 'action': 'hold'}
        bad = packet(True)
        bad['controllers']['left']['quaternion'] = [0, 0, 0, 0]
        packets = [(p, n) for n, p in enumerate([a, c, release, a, action, a, None, bad, a])]
        out = coalesce_inputs(packets)
        self.assertEqual([t for _, t in out], list(range(1, 9)))

    def test_old_pose_does_not_hold_when_fresh_pose_in_same_batch(self):
        helper = hw.HardwareTests()
        b = helper.enabled()
        b.action('vr')
        helper.cycle(b, [packet(False), packet(True)])
        now = time.monotonic()
        b.last_tick = now - .03
        b.cycle([(packet(False), now-1), (packet(True), now)], now)
        self.assertEqual(b.sim.mode, 'vr')
        self.assertTrue(b.sim.arms['left']['engaged'])
        b.last_tick = now
        b.cycle([(packet(True), now-1)], now+.03)
        self.assertEqual(b.sim.mode, 'hold')

    def test_telemetry_reports_unclipped_control_period(self):
        b = hw.HardwareTests().enabled()
        now = time.monotonic()
        b.last_tick = now-.08
        b.cycle([], now)
        self.assertIsNone(b.fault)
        self.assertAlmostEqual(b.timing['period_ms'], 80., places=1)

    def test_large_pose_jump_obeys_task_and_joint_rate_bounds(self):
        helper = hw.HardwareTests()
        b = helper.enabled()
        b.action('vr')
        helper.cycle(b, [packet(False), packet(True)])
        s = b.sim
        a = s.arms['left']
        p, r = s.tcp('left')
        a['raw_target'] = (p+np.ones(3), rotation_step(np.array([0., 0., 1.]), math.pi)@r)
        previous_q = a['command'].copy()
        previous_p, previous_r = copy.deepcopy(a['target'])
        for n in range(100):
            now = time.monotonic()
            s.last_receive = now
            s.update(now, .03)
            self.assertLessEqual(np.linalg.norm(a['target'][0]-previous_p), .15*.03+1e-9)
            self.assertLessEqual(np.linalg.norm(rotation_vector(a['target'][1]@previous_r.T)), .03+1e-9)
            self.assertLessEqual(np.max(np.abs(a['command']-previous_q)), .25*.03+1e-9)
            self.assertLess(np.max(np.abs(a['command']-s.data.qpos[a['q']])), .15)
            previous_q = a['command'].copy()
            previous_p, previous_r = copy.deepcopy(a['target'])


if __name__ == '__main__':
    unittest.main()
