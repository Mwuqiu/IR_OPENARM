"""Behavioral checks for dual-arm VR clutch, IK, limits, physics and HTTPS bridge."""
import asyncio
import copy
import json
from pathlib import Path
import ssl
import sys
import tempfile
import time
import unittest
import urllib.request

if sys.version_info < (3, 12):
    raise unittest.SkipTest('VR simulation tests use the separate Python 3.12 .venv-sim environment')

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'sim'))
from ir_openarm.vr_core import DualArmVR, pose
from ir_openarm.vr_server import BrowserBridge


def packet(grip=False, position=None):
    control = {'position': position or [0, 1.2, -0.4], 'quaternion': [0, 0, 0, 1],
               'grip': grip, 'trigger': 0}
    return {'session': 'test', 'head': {'position': [0, 1.6, 0], 'quaternion': [0, 0, 0, 1]},
            'controllers': {'left': control, 'right': copy.deepcopy(control)}}


class VRTests(unittest.TestCase):
    def setUp(self):
        self.sim = DualArmVR()

    def test_initial_held_grip_cannot_arm_and_regrab_has_no_jump(self):
        sim = self.sim
        sim.accept(packet(True), 1)
        self.assertFalse(sim.arms['left']['engaged'])
        sim.accept(packet(False), 1.01)
        sim.accept(packet(True), 1.02)
        np.testing.assert_allclose(sim.arms['left']['raw_target'][0], sim.tcp('left')[0])
        sim.accept(packet(False), 1.03)
        sim.accept(packet(True, [0.5, 1.2, -0.6]), 1.04)
        np.testing.assert_allclose(sim.arms['left']['raw_target'][0], sim.tcp('left')[0])

    def test_basis_relative_pose_and_independent_arms(self):
        sim = self.sim
        sim.accept(packet(), 1)
        sim.accept(packet(True), 1.01)
        initial = sim.tcp('left')[0]
        p = packet(True)
        p['controllers']['left']['position'][2] -= 0.05
        sim.accept(p, 1.02)
        np.testing.assert_allclose(sim.arms['left']['raw_target'][0], initial + [0.05, 0, 0])
        np.testing.assert_allclose(sim.arms['right']['raw_target'][0], sim.tcp('right')[0])

    def test_timeout_disconnect_and_tracking_loss_require_release(self):
        sim = self.sim
        sim.accept(packet(), 1)
        sim.accept(packet(True), 1.01)
        sim.update(2, .016)
        self.assertFalse(sim.arms['left']['engaged'])
        sim.accept(packet(True), 2.01)
        self.assertFalse(sim.arms['left']['engaged'])
        sim.accept(packet(), 2.02)
        sim.accept(packet(True), 2.03)
        p = packet(True)
        del p['controllers']['left']
        sim.accept(p, 2.04)
        self.assertFalse(sim.arms['left']['engaged'])
        self.assertTrue(sim.arms['right']['engaged'])

    def test_reachable_ik_for_both_seven_axis_arms(self):
        sim = self.sim
        for side, a in sim.arms.items():
            probe = mujoco.MjData(sim.model)
            probe.qpos[:] = sim.data.qpos
            probe.qpos[a['q']] += [.08, -.07, .08, .1, .04, -.04, .06]
            mujoco.mj_forward(sim.model, probe)
            target = sim.tcp(side, probe)
            answer = sim.solve(side, target, iterations=100)
            sim.ik.qpos[a['q']] = answer
            mujoco.mj_forward(sim.model, sim.ik)
            p, _ = sim.tcp(side, sim.ik)
            self.assertLess(np.linalg.norm(p-target[0]), .002)
            self.assertTrue(np.all(answer >= a['limits'][:, 0]))
            self.assertTrue(np.all(answer <= a['limits'][:, 1]))

    def test_hold_and_moving_physics_stay_finite_and_bounded(self):
        sim = self.sim
        start = sim.data.qpos.copy()
        sim.step(2000)
        self.assertLess(np.max(np.abs(sim.data.qpos-start)), .02)
        sim.accept(packet(), 0)
        sim.accept(packet(True), .01)
        initial_tcp = sim.tcp('left')[0]
        peak_error = 0
        for i in range(180):
            now = .02 + i/60
            p = packet(True)
            p['controllers']['left']['position'][2] -= .04 * min(i/60, 1)
            p['controllers']['left']['trigger'] = 1
            sim.accept(p, now)
            before = sim.arms['left']['velocity'].copy()
            sim.update(now, 1/60)
            self.assertLessEqual(np.max(np.abs(sim.arms['left']['velocity']-before)), 2/60 + 1e-8)
            sim.step(17)
            peak_error = max(peak_error, sim.arms['left']['error_m'])
        self.assertLess(peak_error, .03)
        self.assertGreater(sim.tcp('left')[0][0]-initial_tcp[0], .025)
        self.assertGreater(sim.data.qpos[sim.arms['left']['fqa'][0]], .4)
        self.assertTrue(np.all(np.isfinite(sim.data.qvel)))

    def test_invalid_pose_rejected(self):
        for q in ([0, 0, 0, 0], [0, 0, float('nan'), 1]):
            with self.assertRaises(ValueError):
                pose({'position': [0, 0, 0], 'quaternion': q})

    def test_zero_clutch_and_soft_stop_recovery_do_not_jump_into_margin(self):
        for penetration in (0., -.003):
            sim = DualArmVR(start_at_zero=True)
            sim.control_action('hold')
            for a in sim.arms.values():
                sim.data.qpos[a['q'][3]] = penetration
            mujoco.mj_forward(sim.model, sim.data)
            sim.control_action('vr')
            sim.accept(packet(False), 1.)
            sim.accept(packet(True), 1.01)
            dt = 1/60
            for n in range(20):
                before = {s:a['command'].copy() for s,a in sim.arms.items()}
                sim.update(1.02+n*dt, dt)
                sim.accept(packet(True), 1.02+n*dt)
                for side,a in sim.arms.items():
                    delta = a['command']-before[side]
                    self.assertLessEqual(np.max(np.abs(delta)),
                        min(sim.config['max_joint_speed_rad_s'],
                            (n+1)*sim.config['max_joint_accel_rad_s2']*dt)*dt+1e-10)
                    self.assertGreaterEqual(a['command'][3], penetration)
                    self.assertLessEqual(a['command'][3], a['limits'][3,1])


class BridgeTests(unittest.TestCase):
    def test_https_page_health_and_websocket_delivery(self):
        from websockets.asyncio.client import connect
        import socket
        with tempfile.TemporaryDirectory() as tmp:
            with socket.socket() as sock:
                sock.bind(('127.0.0.1', 0))
                port = sock.getsockname()[1]
            bridge = BrowserBridge('127.0.0.1', port, tmp)
            bridge.start()
            ctx = ssl._create_unverified_context()
            try:
                with urllib.request.urlopen(f'https://127.0.0.1:{port}/health', context=ctx) as response:
                    self.assertTrue(json.load(response)['simulation_only'])
                with urllib.request.urlopen(f'https://127.0.0.1:{port}/', context=ctx) as response:
                    self.assertEqual(response.headers.get_content_type(), 'text/html')
                    self.assertIn('/vr.js', response.read().decode())
                with urllib.request.urlopen(f'https://127.0.0.1:{port}/vr.js', context=ctx) as response:
                    self.assertEqual(response.headers.get_content_type(), 'text/javascript')
                    self.assertIn('immersive-vr', response.read().decode())
                with urllib.request.urlopen(f'https://127.0.0.1:{port}/vr_panel.js', context=ctx) as response:
                    self.assertIn('rayHit', response.read().decode())
                async def exchange():
                    async with connect(f'wss://127.0.0.1:{port}/ws', ssl=ctx) as client:
                        await client.send(json.dumps(packet()))
                        await client.recv()
                        async with connect(f'wss://127.0.0.1:{port}/ws', ssl=ctx) as second:
                            with self.assertRaises(Exception):
                                await second.recv()
                asyncio.run(exchange())
                frames = bridge.drain()
                self.assertEqual(frames[0][0]['session'], 'test')
            finally:
                bridge.close()


if __name__ == '__main__':
    unittest.main()
