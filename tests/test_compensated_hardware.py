import contextlib
import io
from pathlib import Path
import sys
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'sim'))
from tests.test_vr_hardware import HardwareTests
from ir_openarm.compensated_hardware import CompensatedHardwareVR

class CompensatedHardwareTests(unittest.TestCase):
    def test_return_from_gravity_does_not_restore_dormant_compensation(self):
        b=self.enabled();b.compensation_strength=1.
        for c in b.compensators.values():c.value[:]=.4
        b.action('gravity');self.assertEqual(b.sim.mode,'gravity')
        b.action('hold');self.assertEqual(b.sim.mode,'hold')
        for c in b.compensators.values():np.testing.assert_array_equal(c.value,0.)
        self.assertLess(b.ramp(time.monotonic(),b.position_ramp),.001)

    def transfer_backend(self):
        b=self.enabled();b.continuous_velocity_feedforward=True
        for session in b.sessions.values():
            session.bus.controller=SimpleNamespace(Limit_Param=[[12.5,45.,54.]])
            session.bus._motor=lambda i:SimpleNamespace(MotorType=0)
        return b

    def test_velocity_transfer_keeps_sent_velocity_constant_and_logs_correction(self):
        b=self.transfer_backend()
        for a in b.sim.arms.values():a['velocity'][0]=.006
        HardwareTests().cycle(b)
        self.assertTrue(b.enabled);self.assertIsNone(b.fault)
        for side in ('left','right'):
            row=b.last_rows[side]['1']
            self.assertEqual(row['target_velocity_rad_s'],.006)
            self.assertEqual(row['wire_target_velocity_motor_rad_s'],0.)
            self.assertNotEqual(row['velocity_transfer_nm'],0.)

    def test_strong_route_keeps_full_torque_cap(self):
        b=self.enabled()
        HardwareTests().cycle(b)
        self.assertEqual(b.last_rows['right']['1']['torque_limit_nm'],b.sessions['right'].config['torque_limit_nm'][0])
        b.route={'strong_pd':True};b.route_run={'raw':True}
        with patch.object(b,'advance_raw_replay'):HardwareTests().cycle(b)
        for side in ('left','right'):
            self.assertEqual([b.last_rows[side][str(i)]['torque_limit_nm'] for i in (1,2,3,4,5,7)],
                             [b.STRONG_CAP[i-1] for i in (1,2,3,4,5,7)])

    def test_velocity_transfer_saturates_combined_effort_without_disabling(self):
        b=self.transfer_backend()
        for s in b.sessions.values():s.config['torque_limit_nm']=[.00001]*7
        HardwareTests().cycle(b)
        self.assertTrue(b.enabled);self.assertIsNone(b.fault)
        self.assertTrue(b.status()['control']['effort_warnings'])
        for side in ('left','right'):
            for r in b.last_rows[side].values():
                self.assertLessEqual(abs(r['feedforward_nm']),.00001+1e-9)
                self.assertLessEqual(abs(r['command_estimate_nm']),.00001+1e-9)

    def test_parking_damping_reduction_is_checked_and_logged(self):
        b=self.transfer_backend();b.parking_damping_scale[:]=.5
        HardwareTests().cycle(b)
        self.assertTrue(b.enabled)
        self.assertAlmostEqual(b.last_rows['left']['1']['kd'],b.config['kd'][0]*.5)
        b.parking_damping_scale[0]=0.
        HardwareTests().cycle(b)
        self.assertFalse(b.enabled);self.assertTrue(b.fault)

    def enabled(self):
        with patch('tests.test_vr_hardware.DualHardwareVR',side_effect=lambda *a,**k:CompensatedHardwareVR(*a,**k,bands_nm={s:[1.,1.,1.,1.,.2,.2,.1] for s in ('left','right')})):
            return HardwareTests().enabled()
    def test_zero_strength_is_identical_to_original(self):
        b=self.enabled();HardwareTests().cycle(b)
        self.assertTrue(b.enabled);self.assertFalse(b.fault)
        for side in ('left','right'):
            for row in b.last_rows[side].values():
                self.assertEqual(row['compensation_nm'],0.)
                self.assertEqual(row['feedforward_nm'],row['base_feedforward_nm'])
    def test_compensation_obeys_rate_and_is_included_in_packet_and_budget(self):
        b=self.enabled();b.compensation_strength=.5
        for side,a in b.sim.arms.items():a['command'][0]+=.0005
        HardwareTests().cycle(b)
        self.assertTrue(b.enabled);self.assertFalse(b.fault)
        for s in ('left','right'):
            r=b.last_rows[s]['1'];self.assertGreater(r['compensation_nm'],0);self.assertLessEqual(r['compensation_nm'],.05)
            self.assertAlmostEqual(r['feedforward_nm'],r['base_feedforward_nm']+r['compensation_nm'])
    def test_invalid_compensated_frame_sends_no_command_to_either_arm(self):
        b=self.enabled();b.compensation_strength=1.
        for s in ('left','right'):b.compensators[s].value[:]=.1
        # Saturation must not swallow unrelated frame-validation failures.
        original=b.position_frame
        def bad(side,now,dt):
            if side=='right':raise RuntimeError('right: invalid compensated frame')
            return original(side,now,dt)
        b.position_frame=bad
        HardwareTests().cycle(b)
        self.assertFalse(b.enabled);self.assertTrue(b.fault)
        self.assertTrue(all(not s.bus.commands for s in b.sessions.values()))
        for c in b.compensators.values():np.testing.assert_array_equal(c.value,0)

if __name__=='__main__':unittest.main()
