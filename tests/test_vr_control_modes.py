"""Control actions exercise actual torque output, mode gating and smooth return."""
import contextlib
import io
from pathlib import Path
import sys
import unittest

if sys.version_info < (3, 12):
    raise unittest.SkipTest('Use .venv-sim Python 3.12')
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'sim'))
from ir_openarm.vr_core import DualArmVR
from tests.test_vr_sim import packet


class ControlTests(unittest.TestCase):
    def action(self, sim, name, request_id=None):
        with contextlib.redirect_stdout(io.StringIO()):
            sim.accept({'session': 'operator', 'action': name, 'request_id': request_id}, sim.data.time)

    def test_disable_clears_all_torque_and_pose_packets_cannot_enable(self):
        sim=DualArmVR();sim.step(100)
        self.action(sim,'disable','disable-once')
        sim.accept(packet(False), 1.);sim.accept(packet(True), 1.01)
        sim.step(10)
        self.assertEqual(sim.mode,'disabled')
        np.testing.assert_array_equal(sim.data.ctrl,np.zeros(sim.model.nu))
        self.action(sim,'vr')
        self.assertFalse(sim.last_action['ok'])
        self.assertFalse(sim.enabled)
        self.action(sim,'enable')
        self.assertTrue(sim.enabled)
        self.assertEqual(sim.mode,'hold')
        # Late duplicated commands do not disable the newly enabled controller.
        self.action(sim,'disable','disable-once')
        self.assertTrue(sim.enabled)

    def test_gravity_removes_position_stiffness_but_hold_restores_it(self):
        sim=DualArmVR();self.action(sim,'gravity')
        a=sim.arms['left'];a['command']+=.2
        sim.step()
        g=sim.gravity.qfrc_bias[a['dof']]
        np.testing.assert_allclose(sim.data.ctrl[a['act']],g,atol=1e-9)
        sim.accept(packet(False),1.);sim.accept(packet(True),1.01)
        self.assertFalse(a['engaged'])
        self.action(sim,'hold')
        start=sim.data.qpos[a['q']].copy()
        sim.step(500)
        np.testing.assert_allclose(sim.data.qpos[a['q']],start,atol=.001)

    def test_zero_trajectory_returns_home_without_resetting_simulation(self):
        sim=DualArmVR();initial=sim.data.qpos.copy()
        self.action(sim,'zero')
        self.assertEqual(sim.mode,'moving_zero')
        np.testing.assert_array_equal(sim.data.qpos,initial)
        peak=0.
        while sim.startup:
            sim.step(20)
            peak=max(peak,*(np.max(np.abs(sim.data.qvel[a['dof']])) for a in sim.arms.values()))
            self.assertLess(sim.data.time,18.)
        self.assertEqual(sim.mode,'hold')
        self.assertLess(peak,.2)
        for a in sim.arms.values():np.testing.assert_allclose(sim.data.qpos[a['q']],np.zeros(7),atol=.001)
        self.action(sim,'ready')
        self.assertEqual(sim.mode,'moving_ready')
        self.action(sim,'disable')
        self.assertIsNone(sim.startup)
        self.assertFalse(sim.enabled)

    def test_table_rejects_zero_and_unknown_actions(self):
        sim=DualArmVR(task='pick-place')
        for action in ['zero','real_enable','unrecognized']:
            self.action(sim,action)
            self.assertFalse(sim.last_action['ok'])
            self.assertIsNone(sim.startup)
        self.assertEqual(sim.mode,'vr')

    def test_disconnect_cancels_movement_and_gravity_without_reenabling(self):
        sim=DualArmVR();self.action(sim,'gravity');sim.connection_lost()
        self.assertEqual(sim.mode,'hold')
        self.action(sim,'ready');sim.connection_lost()
        self.assertIsNone(sim.startup)
        self.assertEqual(sim.mode,'hold')
        self.action(sim,'disable');sim.connection_lost()
        self.assertFalse(sim.enabled)

    def test_vr_mode_requires_fresh_clutch_and_preserves_current_pose(self):
        sim=DualArmVR();self.action(sim,'hold')
        sim.accept(packet(False),1.);sim.accept(packet(True),1.01)
        self.assertFalse(sim.arms['left']['engaged'])
        self.action(sim,'vr')
        sim.accept(packet(True),1.02)
        self.assertFalse(sim.arms['left']['engaged'])
        sim.accept(packet(False),1.03);sim.accept(packet(True),1.04)
        for side,a in sim.arms.items():
            self.assertTrue(a['engaged'])
            np.testing.assert_allclose(a['raw_target'][0],sim.tcp(side)[0])

    def test_reenable_after_falling_can_return_from_soft_joint_stop(self):
        sim=DualArmVR();self.action(sim,'disable');sim.step(3000)
        self.action(sim,'enable');sim.step(2000);self.action(sim,'ready')
        self.assertTrue(sim.last_action['ok'])
        self.assertEqual(sim.mode,'moving_ready')


if __name__=='__main__':unittest.main()
