"""No hardware: keyboard teleop keymap, parsing, sim closed loop and fake dual-CAN cycle."""
import contextlib
import io
import json
from pathlib import Path
import time
import unittest
from unittest.mock import patch

import numpy as np

from ir_openarm.keyboard_teleop import (KEYMAP, STEPS, SIDES, KeyboardTeleop, make_keyboard_sim,
                                        parse_keys)
from ir_openarm.vr_core import DualArmVR, rotation_vector

ROOT = Path(__file__).resolve().parents[1]
LEFT_HALF = set('qwertasdfgzxcvb')
RIGHT_HALF = set('yuiophjklnm')


class Driver:
    def __init__(self, sim, teleop):
        self.sim, self.kb = sim, teleop
        self.hz = sim.config['control_hz']
        self.steps = int(round(sim.config['physics_hz'] / self.hz))
        self.t = 0.

    def run(self, n, keys=None):
        keys = keys or {}
        for i in range(n):
            packets = []
            for key in ([keys[i]] if isinstance(keys.get(i), str) else keys.get(i, [])):
                packets += self.kb.handle(key, self.t)
            packets.append(self.kb.packet(self.t))
            for p in packets:
                self.sim.accept(p, self.t)
            self.sim.update(self.t, 1 / self.hz)
            self.sim.step(self.steps)
            self.t += 1 / self.hz

    def tcp(self):
        return {s: tuple(v.copy() for v in self.sim.tcp(s)) for s in SIDES}


class KeymapTests(unittest.TestCase):
    def test_twelve_keys_per_arm_cover_all_six_axes_both_signs(self):
        self.assertEqual(len(KEYMAP), 24)
        for side in SIDES:
            actions = {v[1:] for v in KEYMAP.values() if v[0] == side}
            expected = {(kind, axis, sign) for kind in ('translate', 'rotate')
                        for axis in range(3) for sign in (1, -1)}
            self.assertEqual(actions, expected)

    def test_each_hand_stays_on_its_own_keyboard_half_and_mirrors(self):
        for key, (side, *_rest) in KEYMAP.items():
            self.assertIn(key.lower(), LEFT_HALF if side == 'left' else RIGHT_HALF)
        for left, right in zip('wsadeq', 'ikjlou'):
            self.assertEqual(KEYMAP[left][1:], KEYMAP[right][1:])
            self.assertEqual(KEYMAP[left.upper()][1:], KEYMAP[right.upper()][1:])

    def test_shift_rotates_about_axis_matching_visual_direction(self):
        # W/S translate X and pitch about Y; A/D translate Y and roll about X;
        # Q/E translate Z and yaw about Z ("top/front moves toward the key").
        self.assertEqual(KEYMAP['W'][2:], (1, +1))
        self.assertEqual(KEYMAP['A'][2:], (0, -1))
        self.assertEqual(KEYMAP['Q'][2:], (2, +1))

    def test_terminal_parsing_drops_escape_sequences(self):
        self.assertEqual(parse_keys(b'wW \r\n1\x1b[A\x1bO\x03'),
                         ['w', 'W', 'space', 'enter', 'enter', '1', 'quit'])
        self.assertEqual(parse_keys(b'\x1b[1;2Cw\x1b[15~a'), ['w', 'a'])  # shift-arrow, F5
        self.assertEqual(parse_keys(b'\x1b'), ['quit'])

    def test_focus_reports_parse_and_do_not_count_as_keypresses(self):
        self.assertEqual(parse_keys(b'\x1b[Iw\x1b[O\x1bOP'), ['focus_in', 'w', 'focus_out'])
        kb = KeyboardTeleop(make_keyboard_sim(start_at_zero=False))
        self.assertIsNone(kb.terminal_focus)
        self.assertEqual(kb.handle('focus_out', 1.), [])
        self.assertIs(kb.terminal_focus, False)
        self.assertIsNone(kb.last_pressed[0])
        kb.handle('2', 2.)  # any real key proves this terminal has focus
        self.assertIs(kb.terminal_focus, True)
        self.assertEqual(kb.last_pressed, ('2', 2.))


class HudTests(unittest.TestCase):
    def setUp(self):
        try:
            from ir_openarm.keyboard_hud import KeyboardHud, focus_banner, key_labels
        except ImportError:
            self.skipTest('Pillow not installed')
        self.KeyboardHud, self.focus_banner, self.key_labels = KeyboardHud, focus_banner, key_labels
        self.kb = KeyboardTeleop(make_keyboard_sim(start_at_zero=False))

    def test_caps_label_both_meanings_and_mirror(self):
        self.assertEqual(self.key_labels('w'), ('前', '前倾'))
        self.assertEqual(self.key_labels('q'), ('下', '左转'))
        for left, right in zip('wsadeq', 'ikjlou'):
            self.assertEqual(self.key_labels(left), self.key_labels(right))

    def test_banner_states_and_wrong_window_priority(self):
        self.assertIn('终端窗口', self.focus_banner(self.kb, 0.)[0])
        self.kb.terminal_focus = True
        self.assertIn('可以按键', self.focus_banner(self.kb, 0.)[0])
        self.kb.terminal_focus = False
        self.assertIn('不在前台', self.focus_banner(self.kb, 0.)[0])
        self.kb.terminal_focus = True
        self.kb.wrong_window_at = 10.
        self.assertIn('仿真窗口', self.focus_banner(self.kb, 11.)[0])
        self.assertIn('可以按键', self.focus_banner(self.kb, 14.)[0])

    def test_render_scales_and_highlights_last_key(self):
        hud = self.KeyboardHud()
        self.kb.handle('W', 1.)
        small, big = hud.render(self.kb, 1.1, 460), hud.render(self.kb, 1.1, 760)
        self.assertEqual((small.width, big.width), (460, 760))
        self.assertGreater(big.height, small.height)
        stale = hud.render(self.kb, 5., 600)
        fresh = hud.render(self.kb, 1.1, 600)
        self.assertNotEqual(stale.tobytes(), fresh.tobytes())


class SimTests(unittest.TestCase):
    def setUp(self):
        self.sim = make_keyboard_sim(start_at_zero=False)
        self.kb = KeyboardTeleop(self.sim)
        self.d = Driver(self.sim, self.kb)
        self.d.run(30, {0: 'enter'})
        self.assertTrue(all(self.sim.arms[s]['engaged'] for s in SIDES))

    def test_requires_identity_reference(self):
        with self.assertRaisesRegex(ValueError, 'identity'):
            KeyboardTeleop(DualArmVR(task='teleop'))

    def test_translation_moves_only_selected_arm_along_base_axis(self):
        before = self.d.tcp()
        self.d.run(10 * 4 + 120, {i * 4: 'w' for i in range(10)})
        self.d.run(10 * 4 + 120, {i * 4: 'l' for i in range(10)})
        after = self.d.tcp()
        step = STEPS[2][0]
        np.testing.assert_allclose((after['left'][0] - before['left'][0]), [10 * step, 0, 0], atol=.002)
        np.testing.assert_allclose((after['right'][0] - before['right'][0]), [0, -10 * step, 0], atol=.002)

    def test_shift_rotates_about_world_axis_through_tcp(self):
        before = self.d.tcp()
        self.d.run(5 * 4 + 120, {i * 4: 'E' for i in range(5)})
        after = self.d.tcp()
        rv = rotation_vector(after['left'][1] @ before['left'][1].T)
        np.testing.assert_allclose(rv, [0, 0, -5 * STEPS[2][1]], atol=np.radians(.5))
        self.assertLess(np.linalg.norm(after['left'][0] - before['left'][0]), .002)
        self.assertLess(np.linalg.norm(rotation_vector(after['right'][1] @ before['right'][1].T)), 1e-3)

    def test_leash_prevents_windup_and_reverse_responds_immediately(self):
        self.kb.handle('3', self.d.t)
        for _ in range(30):
            self.kb.handle('e', self.d.t)
        target, _ = self.kb.target('left')
        actual, _ = self.sim.tcp('left')
        self.assertLessEqual(np.linalg.norm(target - actual), self.kb.leash_m + 1e-9)
        for _ in range(3):
            self.kb.handle('q', self.d.t)
        target, _ = self.kb.target('left')
        self.assertLess(target[2] - actual[2], self.kb.leash_m - .02)

    def test_space_holds_and_keys_do_nothing_until_enter(self):
        self.d.run(20, {0: 'space'})
        self.assertEqual(self.sim.mode, 'hold')
        self.assertFalse(any(self.sim.arms[s]['engaged'] for s in SIDES))
        before = self.d.tcp()
        self.d.run(60, {i: 'w' for i in range(0, 40, 4)})
        self.assertLess(np.linalg.norm(self.d.tcp()['left'][0] - before['left'][0]), .001)
        self.d.run(30, {0: 'enter'})
        self.assertEqual(self.sim.mode, 'vr')
        self.assertTrue(all(self.sim.arms[s]['engaged'] for s in SIDES))

    def test_idle_reanchor_recaptures_origin_without_jump(self):
        self.kb.reanchor_fraction = .02 / self.sim.config['max_translation_m']
        origin = self.sim.arms['left']['origin'][2].copy()
        self.d.run(8 * 4, {i * 4: 'w' for i in range(8)})
        self.d.run(80)
        moved = self.d.tcp()['left'][0]
        self.d.run(60)
        self.assertGreaterEqual(self.kb.reanchors, 1)
        self.assertFalse(np.allclose(self.sim.arms['left']['origin'][2], origin))
        self.assertTrue(self.sim.arms['left']['engaged'])
        self.assertLess(np.linalg.norm(self.d.tcp()['left'][0] - moved), .003)
        before = self.d.tcp()
        self.d.run(5 * 4 + 120, {i * 4: 'w' for i in range(5)})
        self.assertGreater(self.d.tcp()['left'][0][0] - before['left'][0][0], 4 * STEPS[2][0])

    def test_ready_requires_hold_first(self):
        self.assertEqual(self.kb.handle('0', self.d.t), [])
        self.kb.handle('space', self.d.t)
        self.assertEqual(self.kb.handle('0', self.d.t)[0]['action'], 'ready')


class HardwareTests(unittest.TestCase):
    def test_fake_dual_can_cycle_follows_keyboard_and_disables(self):
        from tests.test_identification import SyntheticBus
        from ir_openarm.cli.gravity_drag import GravityDragSession
        from ir_openarm.identification import settings
        from ir_openarm.vr_hardware import DualHardwareVR
        sessions = {}
        for side in SIDES:
            bus = SyntheticBus(); bus.positions[2] = -.5 if side == 'left' else .5; bus.positions[7] = .09
            sessions[side] = GravityDragSession(bus, settings(ROOT / f'config/gravity_drag_{side}.json'))
        b = DualHardwareVR(sessions, make_keyboard_sim(start_at_zero=False),
                           json.loads((ROOT / 'config/vr_hardware.json').read_text()), lambda row: None)
        b.preflight(); b.authorize()
        with patch('ir_openarm.controller.time.sleep'):
            b.enable(time.monotonic())
        b.enable_time -= 4; b.position_ramp -= 4
        kb = KeyboardTeleop(b.sim, last_action=lambda: b.last_action)

        def cycle(keys=()):
            now = time.monotonic(); b.last_tick = now - 1 / 30
            packets = []
            for k in keys:
                packets += kb.handle(k, now)
            packets.append(kb.packet(now))
            with contextlib.redirect_stdout(io.StringIO()):
                b.cycle([(p, now) for p in packets], now)
        cycle(['enter'])
        for _ in range(4):
            cycle()
        self.assertEqual(b.sim.mode, 'vr')
        self.assertTrue(all(b.sim.arms[s]['engaged'] for s in SIDES))
        start = kb.target('left')[0].copy()
        cycle(['w'])
        self.assertGreater(kb.target('left')[0][0] - start[0], 0)
        for _ in range(3):
            cycle()
        self.assertIsNone(b.fault); self.assertTrue(b.enabled)
        cycle(['space'])
        self.assertEqual(b.sim.mode, 'hold')
        self.assertTrue(b.disable('test exit'))
        self.assertTrue(all(not s.bus.enabled for s in sessions.values()))


if __name__ == '__main__':
    unittest.main()
