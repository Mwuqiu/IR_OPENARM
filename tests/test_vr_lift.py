"""No hardware: lift button deadman, hold, stall, wrap and dual-CAN backend integration."""
import contextlib
import io
import json
import math
from pathlib import Path
import time
import unittest
from unittest.mock import patch

from ir_openarm.vr_lift import (DEFAULTS, PMAX, VRLift, lift_command, validate_lift_config, wrap_delta)

ROOT = Path(__file__).resolve().parents[1]
DT = 1 / 30


class LiftPlant:
    """DM4310 MIT law on the WRAPPED reading, driving a backdrivable lift.

    Tuned to the 2026-11-04 log: up command (kd=1.5, -67.5 deg/s) settles near
    -50 deg/s with ~0.47 Nm; disabled it slides down (positive velocity).
    """
    GRAVITY, COULOMB, VISCOUS, INERTIA = .30, .12, .05, .002

    def __init__(self, q=0., end_stop=None):
        self.q, self.v = q, 0.          # unwrapped truth
        self.end_stop = end_stop        # (low, high) unwrapped limits, or None
        self.known, self.enabled = {}, False
        self.command = (0., 0., 0., 0., 0.)
        self.commands, self.disables = [], []
        self.tau = 0.
        self.offline = False

    def angle(self):
        return wrap_delta(self.q)

    def advance(self, dt=DT, substeps=40):
        h = dt / substeps
        for _ in range(substeps):
            if self.enabled:
                kp, kd, q_des, dq_des, ff = self.command
                tau = kp * (q_des - self.angle()) + kd * (dq_des - self.v) + ff
                tau = max(-10., min(10., tau))
            else:
                tau = 0.
            self.tau = tau
            drive = tau + self.GRAVITY - self.VISCOUS * self.v
            if abs(self.v) < 1e-4 and abs(drive) <= self.COULOMB:
                self.v = 0.
                continue
            friction = self.COULOMB * (1 if self.v > 0 or (self.v == 0 and drive < 0) else -1)
            self.v += (drive - friction) / self.INERTIA * h
            self.q += self.v * h
            if self.end_stop and not self.end_stop[0] <= self.q <= self.end_stop[1]:
                self.q = min(max(self.q, self.end_stop[0]), self.end_stop[1]); self.v = 0.

    # bus API
    def inspect(self, i):
        self.known[i] = True
        return {'connected': True}

    def verify_model_limits(self, i):
        return [12.5, 30., 10.]

    def read_param(self, i, param):
        return 1

    def status(self, i, timeout=None):
        if self.offline:
            return None
        return {'angle_rad': self.angle(), 'velocity_rad_s': self.v, 'torque_feedback_nm': self.tau,
                'state_code': int(self.enabled), 'feedback_monotonic_s': time.monotonic()}

    def enable(self, i):
        self.enabled = True

    def disable(self, i):
        self.enabled = False
        self.disables.append(i)

    def control_mit(self, i, kp, kd, q, dq=0., tau=0.):
        self.command = (kp, kd, q, dq, tau)
        self.commands.append(self.command)


def settings(**overrides):
    return validate_lift_config({'schema': 1, 'usb_identity': {'vid': 1, 'pid': 2, 'location': 'x'},
                                 'settings': overrides})


def buttons(upper=False, lower=False, side='right'):
    controls = {s: {'position': [0, 1, 0], 'quaternion': [0, 0, 0, 1], 'grip': False} for s in ('left', 'right')}
    controls[side]['face_buttons'] = {'upper': upper, 'lower': lower}
    return {'session': 't', 'controllers': controls}


class Rig:
    """VRLift + plant stepped at the 30 Hz control period."""
    def __init__(self, plant=None, **overrides):
        self.plant = plant or LiftPlant()
        self.lift = VRLift(self.plant, settings(**overrides))
        self.lift.preflight()
        self.plant.enable(1)
        self.lift.read(1, validate_motion=False)
        self.lift.capture()
        self.t = 0.
        self.max_estimate = 0.
        self.step(None, n=90)   # settle: hold sag converges, support torque is learned

    def step(self, request=None, allowed=True, n=1, send=True):
        for _ in range(n):
            if send:
                self.lift.set_request(request, self.t)
            cmd, row = self.lift.prepare(self.t, DT, allowed)
            self.max_estimate = max(self.max_estimate, abs(row['estimated_torque_nm']))
            self.plant.control_mit(*cmd[:4], dq=cmd[4], tau=cmd[5])
            self.plant.advance()
            self.t += DT
            self.lift.read(1)
        return row


class CommandTests(unittest.TestCase):
    def test_either_hand_upper_up_lower_down_both_cancel(self):
        self.assertEqual(lift_command(buttons(upper=True)), 'up')
        self.assertEqual(lift_command(buttons(lower=True, side='left')), 'down')
        self.assertIsNone(lift_command(buttons(upper=True, lower=True)))
        both = buttons(upper=True)
        both['controllers']['left']['face_buttons'] = {'lower': True}
        self.assertIsNone(lift_command(both))
        self.assertIsNone(lift_command(buttons()))

    def test_malformed_or_truthy_values_fail_safe(self):
        self.assertIsNone(lift_command({'controllers': {'right': {'face_buttons': {'upper': 1}}}}))
        self.assertIsNone(lift_command({'controllers': {'right': {'face_buttons': 'upper'}}}))
        self.assertIsNone(lift_command({'controllers': 'x'}))
        self.assertIsNone(lift_command(None))

    def test_config_bounds_and_identity(self):
        with self.assertRaisesRegex(ValueError, 'usb_identity'):
            validate_lift_config({'schema': 1})
        with self.assertRaisesRegex(ValueError, 'up_speed_deg_s'):
            settings(up_speed_deg_s=1200.)
        with self.assertRaisesRegex(ValueError, '未知'):
            settings(turbo=True)
        with self.assertRaisesRegex(ValueError, '保持力矩'):
            settings(hold_kp=10., max_hold_error_rad=.2)
        self.assertEqual(settings()['up_sign'], -1)

    def test_example_config_validates_and_port_resolution_refuses_ambiguity(self):
        from types import SimpleNamespace
        from ir_openarm.ports import resolve_identity_port
        raw = json.loads((ROOT / 'config/vr_lift.example.json').read_text())
        validate_lift_config(raw)
        port = lambda dev, loc: SimpleNamespace(device=dev, vid=11912, pid=17923, serial_number='00000000050C', location=loc)
        ports = [port('/dev/a', '0-1.1'), port('/dev/b', '1-1'), port('/dev/c', '0-1.4')]
        identity = dict(raw['usb_identity'], location='0-1.4')
        self.assertEqual(resolve_identity_port('lift', identity, ports, taken={'/dev/a', '/dev/b'})['device'], '/dev/c')
        with self.assertRaisesRegex(ValueError, '已被其他设备占用'):
            resolve_identity_port('lift', dict(identity, location='1-1'), ports, taken={'/dev/b'})
        with self.assertRaisesRegex(ValueError, '匹配到0个'):
            resolve_identity_port('lift', raw['usb_identity'], ports)   # placeholder location
        with self.assertRaisesRegex(ValueError, '匹配到2个'):
            resolve_identity_port('lift', {'vid': 11912, 'pid': 17923, 'location': '0-1.1'}, ports + [port('/dev/d', '0-1.1')])

    def test_wrap_delta(self):
        self.assertAlmostEqual(wrap_delta(12.4 - (-12.4)), -.2)
        self.assertAlmostEqual(wrap_delta(-12.4 - 12.4), .2)


class LiftBehaviourTests(unittest.TestCase):
    def test_plant_matches_measured_log_under_the_validated_script_command(self):
        plant = LiftPlant()
        plant.enable(1)
        plant.control_mit(1, 0., 1.5, 0., dq=-math.radians(67.5), tau=0.)   # lift_velocity CLI command
        for _ in range(150):
            plant.advance()
        self.assertAlmostEqual(math.degrees(plant.v), -50, delta=8)        # log: about -50 deg/s
        self.assertAlmostEqual(plant.tau, -.47, delta=.08)                 # log: about -0.47 Nm
        plant.disable(1)
        for _ in range(30):
            plant.advance()
        self.assertGreater(plant.v, 0)                                      # backdrives down when disabled

    def test_feedforward_tracks_up_speed_closer_than_the_old_script(self):
        rig = Rig()
        rig.step('up', n=150)
        self.assertLess(math.degrees(rig.plant.v), -58)

    def test_enable_hold_resists_gravity_and_learns_support(self):
        rig = Rig()
        start = rig.lift.hold_position
        rig.step(None, n=90)
        self.assertEqual(rig.lift.state, 'hold')
        self.assertLess(abs(rig.lift.position - start), .1)
        self.assertLess(abs(rig.plant.v), .02)
        self.assertLess(rig.lift.support, -.1)       # learned gravity support (up = negative)

    def test_press_after_settling_does_not_dip_first(self):
        rig = Rig()
        before = rig.plant.q
        lowest = before
        for _ in range(15):
            rig.step('up')
            lowest = max(lowest, rig.plant.q)          # down = positive motor angle
        self.assertLess(lowest - before, .02)
        self.assertLess(rig.plant.q, before)

    def test_press_moves_release_decelerates_and_holds_within_torque_guard(self):
        rig = Rig()
        rig.step('up', n=90)
        self.assertEqual(rig.lift.state, 'up')
        self.assertLess(rig.plant.v, -.6)
        rig.step(None, n=60)
        self.assertEqual(rig.lift.state, 'hold')
        stopped = rig.plant.q
        rig.step(None, n=90)
        self.assertLess(abs(rig.plant.q - stopped), .15)
        self.assertLessEqual(rig.max_estimate, DEFAULTS['torque_estimate_limit_nm'])
        rig.step('down', n=60)
        self.assertEqual(rig.lift.state, 'down')
        self.assertGreater(rig.plant.v, .3)
        rig.step(None, n=60)
        self.assertEqual(rig.lift.state, 'hold')
        self.assertLessEqual(rig.max_estimate, DEFAULTS['torque_estimate_limit_nm'])

    def test_deadman_stale_input_and_disallowed_mode_stop(self):
        rig = Rig()
        rig.step('up', n=60)
        rig.step(n=40, send=False)                     # browser stops sending
        self.assertEqual(rig.lift.state, 'hold')
        rig.step('up', n=60)
        rig.step('up', allowed=False, n=60)            # e.g. a pose transition started
        self.assertEqual(rig.lift.state, 'hold')

    def test_stall_at_end_stop_latches_until_release_but_allows_reverse(self):
        rig = Rig(plant=LiftPlant(end_stop=(-1.5, 50.)))
        rig.step('up', n=200)
        self.assertEqual(rig.lift.state, 'stalled')
        self.assertIn('端点', rig.lift.message)
        rig.step('up', n=30)
        self.assertEqual(rig.lift.state, 'stalled')
        self.assertEqual(rig.plant.command[3], 0.)     # not pushing into the stop
        rig.step('down', n=30)
        self.assertEqual(rig.lift.state, 'down')

    def test_long_travel_across_position_wrap_stays_continuous(self):
        rig = Rig(plant=LiftPlant(q=-11.))            # wrap boundary within ~1.5 rad of travel
        rig.step('up', n=150)
        self.assertLess(rig.plant.q, -PMAX - 2)        # crossed the wrap
        self.assertAlmostEqual(rig.lift.position - rig.lift.start_position,
                               rig.plant.q - (-11.), delta=.05)
        rig.step(None, n=90)
        held = rig.plant.q
        rig.step(None, n=90)
        self.assertLess(abs(rig.plant.q - held), .1)
        self.assertLessEqual(rig.max_estimate, DEFAULTS['torque_estimate_limit_nm'])
        self.assertLess(max(abs(c[0] * (c[2] - wrap_delta(held))) for c in rig.plant.commands[-30:]), 1.)


class BackendTests(unittest.TestCase):
    def backend(self):
        from tests.test_identification import SyntheticBus
        from ir_openarm.cli.gravity_drag import GravityDragSession
        from ir_openarm.identification import settings as arm_settings
        from ir_openarm.vr_core import DualArmVR
        from ir_openarm.vr_hardware import DualHardwareVR
        sessions = {}
        for side in ('left', 'right'):
            bus = SyntheticBus(); bus.positions[2] = -.5 if side == 'left' else .5; bus.positions[7] = .09
            sessions[side] = GravityDragSession(bus, arm_settings(ROOT / f'config/gravity_drag_{side}.json'))
        events = []
        b = DualHardwareVR(sessions, DualArmVR(task='teleop'),
                           json.loads((ROOT / 'config/vr_hardware.json').read_text()), events.append)
        plant = LiftPlant()
        b.lift = VRLift(plant, settings())
        b.preflight()
        b.events = events
        return b, plant

    def enabled(self):
        b, plant = self.backend()
        b.authorize()
        with patch('ir_openarm.controller.time.sleep'):
            b.enable(time.monotonic())
        b.enable_time -= 4; b.position_ramp -= 4
        return b, plant

    def cycle(self, b, plant, packets=()):
        now = time.monotonic(); b.last_tick = now - DT
        with contextlib.redirect_stdout(io.StringIO()):
            b.cycle([(p, now) for p in packets], now)
        plant.advance()

    def test_preflight_and_enable_put_lift_into_immediate_hold(self):
        b, plant = self.backend()
        self.assertFalse(plant.enabled)
        self.assertEqual(b.status()['lift']['state'], 'disabled')
        b.authorize()
        with patch('ir_openarm.controller.time.sleep'):
            b.enable(time.monotonic())
        self.assertTrue(plant.enabled)
        # First frame after enable is the neutral damper that clears any stale
        # MIT setpoint; hold follows. Hold is host-side PD through the velocity
        # term, so the firmware kp stays 0 in every frame (no kp transitions).
        self.assertEqual(plant.commands[0][0], 0.)
        self.assertEqual(plant.commands[1][0], 0.)
        self.assertEqual(b.status()['lift']['state'], 'hold')

    def test_buttons_move_lift_in_hold_mode_and_release_holds(self):
        b, plant = self.enabled()
        for _ in range(45):
            self.cycle(b, plant, [buttons(upper=True)])
        self.assertIsNone(b.fault)
        self.assertEqual(b.status()['lift']['state'], 'up')
        self.assertLess(plant.v, -.4)
        for _ in range(45):
            self.cycle(b, plant, [buttons()])
        self.assertEqual(b.status()['lift']['state'], 'hold')
        self.assertIsNotNone(b.lift_row)

    def test_disconnect_and_disallowed_modes_stop(self):
        b, plant = self.enabled()
        for _ in range(30):
            self.cycle(b, plant, [buttons(upper=True)])
        self.cycle(b, plant, [None])                           # browser disconnected
        for _ in range(45):
            self.cycle(b, plant)
        self.assertEqual(b.lift.state, 'hold')
        b.action('gravity')
        for _ in range(30):
            self.cycle(b, plant, [buttons(upper=True)])
        self.assertEqual(b.lift.state, 'hold')

    def web(self, action):
        return {'session': 'console', 'action': action}

    def test_console_lift_buttons_move_while_held_and_stop_on_release(self):
        b, plant = self.enabled()
        self.assertIn('lift_up', b.status()['control']['allowed_actions'])
        for _ in range(45):
            self.cycle(b, plant, [self.web('lift_up')])
        self.assertIsNone(b.fault)
        self.assertEqual(b.status()['lift']['state'], 'up')
        self.assertLess(plant.v, -.4)
        self.cycle(b, plant, [self.web('lift_stop')])
        for _ in range(60):
            self.cycle(b, plant)
        self.assertEqual(b.status()['lift']['state'], 'hold')
        for _ in range(45):
            self.cycle(b, plant, [self.web('lift_down')])
        self.assertEqual(b.status()['lift']['state'], 'down')
        self.assertGreater(plant.v, .1)

    def test_console_lift_silence_is_the_deadman(self):
        b, plant = self.enabled()
        for _ in range(30):
            self.cycle(b, plant, [self.web('lift_up')])
        self.assertEqual(b.lift.state, 'up')
        b.lift.request_time -= 1.   # the page stopped repeating (closed tab / lost link)
        for _ in range(60):
            self.cycle(b, plant)
        self.assertEqual(b.lift.state, 'hold')
        self.assertIsNone(b.fault)

    def test_web_hold_wins_over_idle_pose_packets_and_gravity_locks_it(self):
        b, plant = self.enabled()
        for _ in range(45):
            self.cycle(b, plant, [self.web('lift_up'), buttons()])
        self.assertEqual(b.status()['lift']['state'], 'up')
        b.action('gravity')
        self.assertNotIn('lift_up', b.status()['control']['allowed_actions'])
        for _ in range(60):
            self.cycle(b, plant, [self.web('lift_up')])
        self.assertEqual(b.lift.state, 'hold')

    def test_disable_includes_lift_and_lift_fault_disables_everything(self):
        b, plant = self.enabled()
        self.assertTrue(b.disable('test'))
        self.assertFalse(plant.enabled)
        self.assertIn(1, plant.disables)
        # Lift feedback loss is on its own bus: the ARMS keep running, the lift
        # stops being commanded after the window and resumes holding on return.
        b, plant = self.enabled()
        plant.offline = True
        b.lift.missing_since = time.monotonic() - b.lift.LOSS_S - 1
        self.cycle(b, plant)
        self.assertTrue(b.enabled)
        self.assertIsNone(b.fault)
        self.assertTrue(b.lift.lost)
        self.assertTrue(all(s.bus.enabled for s in b.sessions.values()))
        plant.offline = False
        self.cycle(b, plant)
        self.assertFalse(b.lift.lost)
        self.assertEqual(b.lift.state, 'hold')


if __name__ == '__main__':
    unittest.main()
