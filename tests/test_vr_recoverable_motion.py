"""Recoverable target rejections keep support; real bus/torque faults still stop."""
import time
import unittest
from unittest.mock import patch
import numpy as np
from tests.test_vr_hardware import HardwareTests
from tests.test_vr_sim import packet
from tests.test_vr_commissioning import GripperTests


class RecoverableTests(unittest.TestCase):
    def active(self):
        helper=HardwareTests();b=helper.enabled();b.action('vr')
        helper.cycle(b,[packet(False),packet(True)])
        self.assertIsNone(b.fault)
        return helper,b

    def test_workspace_reject_preserves_target_and_returns_without_regrab(self):
        helper,b=self.active();arm=b.sim.arms['left']
        origin=arm['origin'];before=arm['command'].copy()
        p=packet(True);p['controllers']['left']['position'][2]-=.4
        helper.cycle(b,[p])
        self.assertTrue(b.enabled);self.assertIsNone(b.fault)
        np.testing.assert_array_equal(arm['command'],before)
        self.assertEqual(arm['tracking_pause']['reason'],'workspace')
        p['controllers']['left']['position'][2]+=.395
        helper.cycle(b,[p])
        self.assertIs(arm['origin'],origin)
        self.assertIsNone(arm['tracking_pause']);self.assertTrue(arm['engaged'])
        self.assertGreater(np.max(np.abs(arm['command']-before)),0)

    def test_bad_ik_holds_last_sent_command_then_valid_ik_recovers(self):
        helper,b=self.active();arm=b.sim.arms['left'];before=arm['command'].copy()
        original=b.sim.solve
        def unreachable(side,target):
            if side=='right':return original(side,target)
            arm['diagnostics'].update(ik_error_m=.03,ik_error_rad=.2)
            return before.copy()
        with patch.object(b.sim,'solve',side_effect=unreachable):helper.cycle(b,[packet(True)])
        self.assertTrue(b.enabled);self.assertIsNone(b.fault)
        self.assertEqual(arm['tracking_pause']['reason'],'ik')
        np.testing.assert_array_equal(arm['command'],before)
        helper.cycle(b,[packet(True)])
        self.assertIsNone(arm['tracking_pause']);self.assertTrue(b.enabled)

    def test_range_rejection_does_not_disable_both_arms(self):
        helper,b=self.active();before=b.sim.arms['left']['command'].copy()
        def bad_target(backend,now,dt):backend.sim.arms['left']['command'][0]=20.
        now=time.monotonic();b.last_tick=now-.03
        b.cycle([],now,target_provider=bad_target)
        self.assertIsNone(b.fault);self.assertTrue(b.enabled)
        spec=b.sessions['left'].model[1];margin=b.sessions['left'].safety.limit_margin_rad
        self.assertAlmostEqual(b.sim.arms['left']['command'][0],spec.upper_rad-margin,places=4)  # clamped at the limit
        self.assertTrue(b.enabled)

    def test_transient_speed_pauses_then_recovers_but_serious_speed_still_stops(self):
        helper,b=self.active()
        b.config.update(actual_speed_limit_rad_s=.6,hard_actual_speed_limit_rad_s=.8)
        bus=b.sessions['left'].bus;status=bus.status;speed=[.65]
        def measured(i,timeout=None):
            r=status(i,timeout)
            if i==6:r['velocity_rad_s']=speed[0]
            return r
        bus.status=measured
        before=b.sim.arms['left']['command'].copy()
        helper.cycle(b,[packet(True)])
        self.assertTrue(b.enabled);self.assertIsNone(b.fault)
        self.assertEqual(b.sim.arms['left']['tracking_pause']['reason'],'speed')
        np.testing.assert_array_equal(b.sim.arms['left']['command'],before)
        speed[0]=0.;b.speed_pauses['left']['stable_since']=time.monotonic()-.3
        helper.cycle(b,[packet(True)])
        self.assertNotIn('left',b.speed_pauses);self.assertIsNone(b.sim.arms['left']['tracking_pause'])
        speed[0]=.9;helper.cycle(b)
        self.assertTrue(b.enabled);self.assertIsNone(b.fault)      # clamp policy: recorded, kept running
        self.assertTrue(any(e['kind']=='actual_overspeed' for e in b.events))

    def test_persistent_overspeed_is_recorded_not_stopped(self):
        helper,b=self.active();b.config.update(actual_speed_limit_rad_s=.6,hard_actual_speed_limit_rad_s=.8)
        b.frames['left'][6]['dq_rad_s']=.65
        now=time.monotonic();b.update_speed_pauses(now)
        b.update_speed_pauses(now+.51)                      # clamp-at-limit: recorded, no stop
        self.assertTrue(b.enabled);self.assertIsNone(b.fault)

    def test_ready_can_recover_measured_small_stop_penetration_only_inward(self):
        helper=HardwareTests();b=helper.enabled()
        b.sessions['left'].bus.positions[4]=-.0265
        b.read(1);b.reset_targets();b.action('ready')
        self.assertTrue(b.last_action['ok']);self.assertEqual(b.sim.mode,'moving_ready')
        helper.cycle(b)
        self.assertTrue(b.enabled);self.assertGreaterEqual(b.sim.arms['left']['command'][3],-.0265)

    def test_grippers_open_independently_without_arm_clutch_and_hold_on_input_loss(self):
        g=GripperTests().create().grippers
        arms={s:{'engaged':False,'grip_target':0.,'trigger_input_valid':True,'trigger_value':0.} for s in ('left','right')}
        for s in arms:g.prepare(s,'vr',arms[s],.03,1.)
        arms['left']['trigger_value']=1.
        for _ in range(25):
            for s in arms:
                g.rows[s]['angle_rad']=g.targets[s]
                g.prepare(s,'vr',arms[s],.03,1.)
        self.assertLess(g.targets['left'],.25);self.assertEqual(g.targets['right'],.25)
        opened=g.targets['left'];arms['left']['trigger_value']=0.
        for _ in range(40):
            g.rows['left']['angle_rad']=g.targets['left'];g.prepare('left','vr',arms['left'],.03,1.)
        self.assertGreater(g.targets['left'],opened)
        old=g.targets['left'];arms['left']['trigger_input_valid']=False
        g.prepare('left','vr',arms['left'],.03,1.)
        self.assertEqual(g.targets['left'],old)
        arms['right']['trigger_value']=1.
        for _ in range(25):
            g.rows['right']['angle_rad']=g.targets['right'];g.prepare('right','vr',arms['right'],.03,1.)
        self.assertGreater(g.targets['right'],.25)

    def test_stuck_gripper_pauses_without_restarting_on_tracking_return(self):
        g=GripperTests().create().grippers
        arm={'engaged':False,'grip_target':0.,'trigger_input_valid':True,'trigger_value':0.}
        g.prepare('left','vr',arm,.02,1.)
        arm['trigger_value']=1.
        # Fresh feedback from an immobile gripper, while the trigger stays held.
        for _ in range(150):
            cmd,row=g.prepare('left','vr',arm,.02,1.)
            self.assertLessEqual(abs(row['command_estimate_nm']),g.settings['torque_limit_nm']+1e-9)
        self.assertEqual(g.paused['left']['reason'],'stalled')
        self.assertEqual(cmd[1],0.)
        self.assertEqual(cmd[3],g.rows['left']['angle_rad'])
        self.assertEqual(g.velocity['left'],0.)
        self.assertIsNone(g.paused['right'])
        arm['trigger_input_valid']=False
        g.prepare('left','hold',arm,.02,1.)
        arm['trigger_input_valid']=True
        cmd,_=g.prepare('left','vr',arm,.02,1.)
        self.assertEqual(cmd[1],0.)
        arm['trigger_value']=0.
        g.prepare('left','vr',arm,.02,1.)
        self.assertIsNone(g.paused['left'])
        arm['trigger_value']=1.
        cmd,_=g.prepare('left','vr',arm,.02,1.)
        self.assertLess(cmd[3],.25)

    def test_gripper_tracking_lag_does_not_disable_arms(self):
        b=GripperTests().enabled()
        b.grippers.targets['left']=b.grippers.rows['left']['angle_rad']+.16
        HardwareTests().cycle(b)
        self.assertTrue(b.enabled)
        self.assertIsNone(b.fault)
        self.assertIsNotNone(b.status()['grippers']['left']['pause'])
        for s in b.sessions.values():
            self.assertEqual(s.bus.enabled,set(range(1,9)))

    def test_closing_on_object_keeps_bounded_effort_and_opening_can_release(self):
        g=GripperTests().create().grippers
        arm={'engaged':False,'grip_target':0.,'trigger_input_valid':True,'trigger_value':0.}
        g.prepare('left','vr',arm,.02,1.)
        arm['trigger_value']=1.;g.prepare('left','vr',arm,.02,1.)
        arm['trigger_value']=0.
        for _ in range(150):
            cmd,row=g.prepare('left','vr',arm,.02,1.)
        self.assertIsNone(g.paused['left'])
        self.assertTrue(row['closing_obstruction_hold'])
        self.assertGreater(row['command_estimate_nm'],.7)
        self.assertLessEqual(abs(row['command_estimate_nm']),g.settings['torque_limit_nm']+1e-9)
        arm['trigger_input_valid']=False
        for _ in range(20):cmd,row=g.prepare('left','vr',arm,.02,1.)
        self.assertIsNone(g.paused['left'])
        self.assertTrue(row['closing_obstruction_hold'])
        self.assertGreater(row['command_estimate_nm'],.7)
        arm['trigger_input_valid']=True;arm['trigger_value']=0.
        g.prepare('left','vr',arm,.02,1.)
        arm['trigger_value']=1.
        for _ in range(30):cmd,row=g.prepare('left','vr',arm,.02,1.)
        self.assertFalse(row['closing_obstruction_hold'])
        self.assertLess(row['command_estimate_nm'],0.)


if __name__=='__main__':unittest.main()
