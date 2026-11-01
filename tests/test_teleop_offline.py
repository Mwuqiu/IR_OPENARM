"""Offline integration: TCP Jacobians, input continuity, native UDP, replay."""
import asyncio
import copy
import json
from pathlib import Path
import socket
import ssl
import sys
import tempfile
import time
import unittest

import mujoco
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'sim'))
from ir_openarm.vr_core import DualArmVR, rotation_vector
from vr_dual import tick
from native_input import QuestAdapter, NativeUDP
from ir_openarm.control_clock import PhysicsClock
from offline_teleop import ReplayBridge, canonical, replay, scenario, load_records
from teleop_recording import InputRecorder
from ir_openarm.input_batch import coalesce_inputs
from ir_openarm.vr_server import BrowserBridge


def native(stamp=1., grip=0.):
    pose = dict(x=0., y=1.2, z=.4, qx=0., qy=0., qz=0., qw=1.)
    return {'t': stamp, 'v': 0, 'vl': 0, 'vr': 0,
            'lc': pose, 'rc': dict(pose), 'lg': grip, 'rg': grip, 'lt': 0., 'rt': 0.}


class GeometryTests(unittest.TestCase):
    def sim(self):
        return DualArmVR(ROOT/'sim/vr_neck_config.json')

    def test_tool_point_jacobian_matches_finite_difference(self):
        s = self.sim()
        for side in ('left', 'right'):
            a = s.arms[side]
            a['tcp_offset'][:] = [.035, -.02, .09]
            jp, jr = s.tcp_jacobian(side)
            q = s.data.qpos.copy()
            p, r = s.tcp(side)
            for j in range(7):
                s.data.qpos[:] = q
                s.data.qpos[a['q'][j]] += 1e-6
                mujoco.mj_forward(s.model, s.data)
                p1, r1 = s.tcp(side)
                np.testing.assert_allclose((p1-p)/1e-6, jp[:, j], atol=2e-6)
                np.testing.assert_allclose(rotation_vector(r1@r.T)/1e-6, jr[:, j], atol=2e-6)
            s.data.qpos[:] = q
            mujoco.mj_forward(s.model, s.data)

    def test_offset_tool_ik_reaches_feasible_pose(self):
        s = self.sim()
        for side, a in s.arms.items():
            a['tcp_offset'][:] = [.03, -.02, .07]
            probe = mujoco.MjData(s.model)
            probe.qpos[:] = s.data.qpos
            probe.qpos[a['q']] += [.03, -.03, .02, .04, -.02, .01, .01]
            mujoco.mj_forward(s.model, probe)
            target = s.tcp(side, probe)
            s.solve(side, target, iterations=100)
            self.assertLess(a['diagnostics']['ik_error_m'], .002)

    def test_fixed_reference_works_without_head_and_ignores_head_motion(self):
        s = self.sim()
        for n, grip in enumerate([False, True, True]):
            p = canonical(n, n/60, grip, [.02, 0, 0] if n == 2 else None)
            p['head'] = None
            s.accept(p, n/60)
        before = s.arms['left']['raw_target'][0].copy()
        p = canonical(3, .05, True, [.02, 0, 0])
        p['head']['quaternion'] = [1, 0, 0, 0]
        s.accept(p, .05)
        np.testing.assert_allclose(s.arms['left']['raw_target'][0], before)
        self.assertTrue(s.arms['left']['engaged'])

    def test_reference_reset_holds_until_explicit_reentry(self):
        s = self.sim()
        s.accept(canonical(0, 0., False), 0.)
        s.accept(canonical(1, .01, True), .01)
        p = canonical(2, .02, True)
        p['reference_epoch'] = 1
        s.accept(p, .02)
        self.assertEqual(s.mode, 'hold')
        self.assertFalse(s.arms['left']['engaged'])
        s.accept(p, .03)
        self.assertFalse(s.arms['left']['engaged'])

    def test_duplicate_source_frame_does_not_refresh_timeout(self):
        s = self.sim()
        s.accept(canonical(0, 0., False), 0.)
        p = canonical(1, .01, True)
        s.accept(p, .01)
        s.accept(p, .25)
        self.assertEqual(s.last_receive, .01)
        s.update(.4, .03)
        self.assertFalse(s.arms['left']['engaged'])
        self.assertEqual(s.dropped_input, 1)

    def test_batch_does_not_hide_newer_pose_behind_out_of_order_packet(self):
        s = self.sim()
        s.accept(canonical(0, 0., False), 0.)
        s.accept(canonical(1, .01, True), .01)
        latest = canonical(3, .03, True, [.02, 0, 0])
        old = canonical(2, .02, True, [-.02, 0, 0])
        for packet, received in coalesce_inputs([(latest, .03), (old, .04)]):
            s.accept(packet, received)
        self.assertEqual(s.input_sequence, 3)
        self.assertEqual(s.dropped_input, 1)
        self.assertGreater(s.arms['left']['raw_target'][0][0]-s.tcp('left')[0][0], .019)

    def test_sim_disable_wins_later_enable_and_pose(self):
        s = self.sim()
        b = ReplayBridge()
        b.frames = [({'session': 'x', 'action': a}, 0.) for a in ('disable', 'enable')]
        b.frames += [(canonical(0, 0., False), 0.), (canonical(1, .01, True), 0.)]
        tick(s, b, 0., .02)
        self.assertEqual(s.mode, 'disabled')

    def test_physics_clock_reports_discarded_time(self):
        c = PhysicsClock(.001)
        self.assertEqual(c.advance(.08), 80)
        self.assertEqual(c.advance(.25), 100)
        self.assertAlmostEqual(c.status()['dropped_s'], .15)
        self.assertAlmostEqual(c.status()['realtime_ratio'], .18/.33)


class NativeTests(unittest.TestCase):
    def test_native_and_webxr_coordinate_mapping_agree(self):
        a = QuestAdapter()
        m = native()
        m['lc']['z'] += .02
        p = a.convert(m, 10.)
        self.assertAlmostEqual(p['controllers']['left']['position'][2], -.42)
        s = DualArmVR(ROOT/'sim/vr_neck_config.json')
        s.accept(a.convert(native(2., 0), 11.), 11.)
        s.accept(a.convert(native(3., 1), 12.), 12.)
        original = s.tcp('left')[0]
        m = native(4., 1)
        m['lc']['z'] += .02
        s.accept(a.convert(m, 13.), 13.)
        np.testing.assert_allclose(s.arms['left']['raw_target'][0], original+[.02, 0, 0])

    def test_stale_missing_validity_and_repeated_packets(self):
        a = QuestAdapter()
        self.assertIsNotNone(a.convert(native(), 1.))
        self.assertIsNone(a.convert(native(), 1.1))
        m = native(2.)
        m['vl'] = 1
        p = a.convert(m, 2.)
        self.assertNotIn('left', p['controllers'])
        self.assertIn('right', p['controllers'])
        m = native(3.)
        del m['v']
        self.assertEqual(a.convert(m, 3.)['controllers'], {})

    def test_delayed_queue_is_not_fresh_tracking(self):
        a = QuestAdapter()
        a.convert(native(1.), 10.)
        self.assertEqual(a.convert(native(1.1), 11.)['controllers'], {})

    def test_udp_loopback_rejects_second_sender_and_duplicates(self):
        receiver = NativeUDP(port=0)
        sender, other = socket.socket(socket.AF_INET, socket.SOCK_DGRAM), socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sender.sendto(json.dumps(native()).encode(), receiver.address)
            deadline = time.monotonic()+1
            frames = []
            while not frames and time.monotonic() < deadline:
                frames = receiver.drain()
            self.assertEqual(len(frames), 1)
            sender.sendto(json.dumps(native()).encode(), receiver.address)
            other.sendto(json.dumps(native(2.)).encode(), receiver.address)
            time.sleep(.01)
            self.assertEqual(receiver.drain(), [])
        finally:
            receiver.close();sender.close();other.close()


class IntegrationTests(unittest.TestCase):
    def test_recording_saves_initial_state_and_replays_without_devices(self):
        s = DualArmVR(ROOT/'sim/vr_neck_config.json')
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'input.jsonl'
            recorder = InputRecorder(path)
            records = scenario('translate_x_plus', 'left', duration=1.)
            try:
                recorder.capture(s, [(r['packet'], r['receive_s']+10) for r in records], 10.)
            finally:
                recorder.close()
            metadata = json.loads(path.read_text().splitlines()[0])
            self.assertEqual(metadata['config']['reference_mode'], 'fixed')
            loaded = load_records(path)
            self.assertAlmostEqual(loaded[0]['receive_s'], 0.)
            result = replay(loaded, ROOT/'sim/vr_config.json', Path(tmp)/'trace.jsonl', initial_state=metadata)
            self.assertGreater(result['physics_s'], 1.)

    def test_replay_is_deterministic_and_physically_tracks_small_translation(self):
        records = scenario('translate_x_plus', 'left', duration=3.)
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp)/f'{n}.jsonl' for n in range(2)]
            reports = [replay(records, ROOT/'sim/vr_neck_config.json', path, 3.) for path in paths]
            self.assertEqual(paths[0].read_bytes(), paths[1].read_bytes())
            self.assertLess(reports[0]['arms']['left']['steady_mm']['p95'], 5.)

    def test_readonly_observer_never_owns_or_controls_backend(self):
        from websockets.asyncio.client import connect
        with tempfile.TemporaryDirectory() as tmp:
            with socket.socket() as sock:
                sock.bind(('127.0.0.1', 0));port = sock.getsockname()[1]
            b = BrowserBridge('127.0.0.1', port, tmp, hardware=True, pairing_token='offline-test')
            b.status({'test': 42});b.start()
            ctx = ssl._create_unverified_context()
            async def exercise():
                url = f'wss://127.0.0.1:{port}'
                origin = f'https://127.0.0.1:{port}'
                async with connect(url+'/ws?pair=offline-test', ssl=ctx, origin=origin) as owner:
                    async with connect(url+'/observe?pair=offline-test', ssl=ctx, origin=origin) as observer:
                        await observer.send(json.dumps({'action': 'status'}))
                        self.assertEqual(json.loads(await observer.recv()), {'test': 42})
                        self.assertIsNotNone(b.owner)
                        self.assertEqual(b.drain(), [])
                        await observer.send(json.dumps({'action': 'enable'}))
                        with self.assertRaises(Exception): await observer.recv()
                        self.assertEqual(b.drain(), [])
                    await owner.send(json.dumps({'session': 'x', 'action': 'status'}))
                    await owner.recv()
                    self.assertEqual(len(b.drain()), 1)
            try: asyncio.run(exercise())
            finally: b.close()


if __name__ == '__main__':
    unittest.main()
