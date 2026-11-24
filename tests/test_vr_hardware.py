"""No hardware. Exercise real bridge lifecycle, mapping, faults and CAN packets."""
import contextlib
import io
import json
from pathlib import Path
import sys
import threading
import time
import unittest
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'sim'))
from ir_openarm.vr_core import DualArmVR
from ir_openarm.cli.gravity_drag import GravityDragSession
from ir_openarm.identification import settings
from ir_openarm.vr_hardware import DualHardwareVR
from tests.test_identification import SyntheticBus
from tests.test_vr_sim import packet


class HardwareTests(unittest.TestCase):
    def create(self, passive=False):
        sessions={}
        for side in ('left','right'):
            bus=SyntheticBus();bus.positions[2]=-.5 if side=='left' else .5;bus.positions[7]=.09
            config=settings(ROOT/f'config/gravity_drag_{side}.json')
            if not passive:config.pop('passive_joints',None)
            sessions[side]=GravityDragSession(bus,config)
        events=[]
        config=json.loads((ROOT/'config/vr_hardware.json').read_text())
        if not passive:config.pop('passive_joints',None)
        b=DualHardwareVR(sessions,DualArmVR(task='teleop'),config,events.append)
        b.preflight();b.events=events
        return b

    def enabled(self):
        b=self.create();b.authorize()
        with patch('ir_openarm.controller.time.sleep'):b.enable(time.monotonic())
        b.enable_time-=4;b.position_ramp-=4
        return b

    def cycle(self,b,packets=(),interrupt=lambda:False):
        now=time.monotonic();b.last_tick=now-1/30
        with contextlib.redirect_stdout(io.StringIO()):b.cycle([(p,now) for p in packets],now,interrupt)

    def lose_feedback_long_ago(self,b,side='right'):
        b.feedback_miss[side]=time.monotonic()-b.config.get('feedback_loss_s',.4)-1

    def assert_disabled(self,b,confirmed=True):
        self.assertFalse(b.enabled)
        self.assertEqual(b.disable_confirmed,confirmed)
        for s in b.sessions.values():self.assertFalse(s.bus.enabled)

    def test_tracking_error_leashes_to_limit_and_keeps_running(self):
        import numpy as np
        b=self.enabled()
        for s_ in b.sessions.values():s_.bus.positions[4]+=.3   # arm falls 0.3 rad behind
        self.cycle(b)
        self.assertTrue(b.enabled);self.assertIsNone(b.fault);self.assertIsNone(b.soft_fault)
        limit=b.config['tracking_error_rad']
        for side,s_ in b.sessions.items():
            actual=s_.bus.positions[4]
            sent=[c[0][3] for c in s_.bus.commands if c[0][0]==4][-1]
            self.assertAlmostEqual(sent,actual-limit,places=5)   # leashed toward the measured pose
            row=b.last_rows[side]['4']
            self.assertTrue(row['leash_clamped'])

    def test_feedback_loss_still_disables_without_fallback(self):
        b=self.enabled()
        b.sessions['right'].bus.offline=7;self.lose_feedback_long_ago(b)
        self.cycle(b)
        self.assert_disabled(b,confirmed=False);self.assertIn('J7',b.fault)

    def test_feedback_loss_disables_even_with_gravity_fallback(self):
        b=self.enabled();b.gravity_fallback=True
        b.sessions['right'].bus.offline=7;self.lose_feedback_long_ago(b)
        self.cycle(b)
        self.assertFalse(b.enabled);self.assertIn('J7',b.fault);self.assertIsNone(b.soft_fault)

    def test_pose_moves_can_be_withheld_for_a_constrained_start(self):
        b=self.enabled();self.assertIn('ready',b.allowed_actions())
        b.pose_moves=False
        self.assertEqual({'ready','zero'}&set(b.allowed_actions()),set())
        self.assertIn('vr',b.allowed_actions())
        b.action('ready')
        self.assertFalse(b.last_action['ok']);self.assertIsNone(b.transition);self.assertEqual(b.sim.mode,'hold')
        b.disable('test')

    def test_no_enable_without_local_authorization(self):
        b=self.create();self.cycle(b,[{'session':'t','action':'enable'}])
        self.assertFalse(b.last_action['ok']);self.assertFalse(b.enabled)
        self.assertTrue(all(not s.bus.commands and not s.bus.enabled for s in b.sessions.values()))

    def test_software_torque_saturation_keeps_output_and_manual_disable(self):
        b=self.enabled()
        for s in b.sessions.values():s.config['torque_limit_nm']=[.01]*7
        self.cycle(b)
        self.assertTrue(b.enabled);self.assertIsNone(b.fault)
        self.assertTrue(b.effort_warnings)
        for side,s in b.sessions.items():
            for args,kw in s.bus.commands:
                i,kp,kd,q=args;spec=s.model[i];r=b.last_rows[side][str(i)]
                total=kp*(spec.motor_to_joint(q)-r['q_rad'])+kd*(kw['dq']*spec.direction-r['dq_rad_s'])+kw['tau']*spec.direction
                self.assertLessEqual(abs(total),.01+1e-9)
                self.assertLessEqual(abs(kw['tau']),.01+1e-9)
        b.effort_started={key:time.monotonic()-2 for key in b.effort_started}
        self.cycle(b)
        self.assertGreater(b.effort_warnings[0]['duration_s'],1.9)
        for s in b.sessions.values():s.config['torque_limit_nm']=[20.,20.,12.,12.,4.,4.,4.]
        self.cycle(b)
        self.assertFalse(b.effort_warnings)
        self.cycle(b,[{'session':'t','action':'disable'}])
        self.assert_disabled(b)
        self.assertFalse(b.effort_warnings)
    def test_partial_enable_cleans_both_and_latches_fault(self):
        b=self.create();b.authorize();b.sessions['right'].bus.fail_enable=4
        with patch('ir_openarm.controller.time.sleep'):
            with self.assertRaisesRegex(RuntimeError,'enable failed'):b.enable(time.monotonic())
        self.assert_disabled(b);self.assertTrue(b.fault)
        b.action('enable');self.assertFalse(b.last_action['ok'])

    def test_stop_during_enable_never_enables_second_arm(self):
        b=self.create();b.authorize()
        def stop():return bool(b.sessions['left'].bus.enabled)
        with patch('ir_openarm.controller.time.sleep'):
            self.assertFalse(b.enable(time.monotonic(),interrupt=stop))
        self.assert_disabled(b);self.assertIsNone(b.fault)
        self.assertFalse(b.sessions['right'].bus.enabled)
        self.assertFalse(any(e['kind']=='enable' for e in b.events))

    def test_ready_from_encoder_quantization_below_zero_has_no_jump(self):
        b=self.enabled()
        for s in b.sessions.values():s.bus.positions[4]=-.00019
        b.read(1);b.reset_targets();b.action('ready')
        self.assertTrue(b.last_action['ok'])
        self.cycle(b)
        self.assertTrue(b.enabled);self.assertIsNone(b.fault)
        self.assertLess(abs(b.last_rows['left']['4']['target_rad']+.00019),.001)

    def test_new_xr_session_recaptures_actual_pose_before_output(self):
        b=self.enabled();b.action('vr')
        b.sessions['left'].bus.positions[1]+=.02
        self.cycle(b,[packet(False)])
        self.assertTrue(b.enabled);self.assertIsNone(b.fault)
        self.assertAlmostEqual(b.last_rows['left']['1']['target_rad'],.02)

    def test_sample_logs_finite_vr_command_only_for_engaged_vr_arms(self):
        b=self.enabled()
        self.cycle(b)
        sample=[event for event in b.events if event['kind']=='sample'][-1]
        self.assertEqual(sample['vr_command'], {'left':None, 'right':None})

        b.action('vr')
        self.cycle(b,[packet(False),packet(True)])
        sample=[event for event in b.events if event['kind']=='sample'][-1]
        self.assertEqual(set(sample['vr_command']), {'left','right'})
        for side, pose in sample['vr_command'].items():
            self.assertIsNotNone(pose)
            self.assertEqual(len(pose['p']), 3)
            self.assertEqual(len(pose['r']), 9)
            self.assertIn('target_p', pose)
            self.assertIn('target_r', pose)
            self.assertTrue(np.isfinite(pose['p'] + pose['r'] + pose['target_p'] + pose['target_r']).all())
            self.assertEqual(pose['p'], [round(float(v), 4) for v in pose['p']])
        json.dumps(sample, allow_nan=False)

        b.action('gravity')
        self.cycle(b)
        sample=[event for event in b.events if event['kind']=='sample'][-1]
        self.assertEqual(sample['mode'], 'gravity')
        self.assertEqual(sample['vr_command'], {'left':None, 'right':None})

    def test_actual_feedback_is_mirrored_not_physics_stepped(self):
        b=self.enabled();b.sessions['left'].bus.positions[1]=.02
        b.action('hold');b.read(1);b.reset_targets();self.cycle(b)
        self.assertEqual(b.sim.data.time,0)
        self.assertAlmostEqual(b.status()['left']['joint_deg'][0],round(np.rad2deg(.02),1))
        self.assertEqual(b.status()['control']['backend'],'hardware')
        for s in b.sessions.values():
            self.assertEqual(len(s.bus.commands),7)
            self.assertEqual(set(cmd[0][0] for cmd in s.bus.commands),set(range(1,8)))

    def test_disable_wins_entire_batch(self):
        b=self.enabled()
        self.cycle(b,[{'session':'t','action':a,'request_id':a} for a in ['vr','disable','enable']])
        self.assert_disabled(b)
        self.assertTrue(all(not s.bus.commands for s in b.sessions.values()))
        self.assertEqual(b.last_action['id'],'disable')

    def test_disable_interrupt_between_packets_cleans_both(self):
        b=self.enabled();calls=[0]
        def interrupt():calls[0]+=1;return calls[0]>4
        self.cycle(b,interrupt=interrupt)
        self.assert_disabled(b);self.assertFalse(b.fault)
        count=sum(len(s.bus.commands) for s in b.sessions.values())
        self.assertGreater(count,0);self.assertLess(count,14)

    def test_right_feedback_loss_sends_no_left_frame(self):
        b=self.enabled();b.sessions['right'].bus.offline=7;self.lose_feedback_long_ago(b)
        self.cycle(b)
        self.assert_disabled(b,confirmed=False);self.assertTrue(b.fault)
        self.assertTrue(all(not s.bus.commands for s in b.sessions.values()))

    def test_feedback_loss_disables_peer_and_reports_unconfirmed(self):
        b=self.enabled();b.sessions['right'].bus.offline=7;self.lose_feedback_long_ago(b)
        self.cycle(b)
        self.assert_disabled(b,confirmed=False);self.assertTrue(b.fault)
        self.assertIn('right: 反馈连续丢失',b.fault);self.assertIn('J7: no fresh feedback',b.fault)
        self.assertTrue(all(not s.bus.commands for s in b.sessions.values()))

    def test_gravity_keeps_warning_and_speed_observation_policy(self):
        b=self.enabled()
        b.sessions['left'].bus.positions[7]=1.7   # outside the re-taught J7 range
        b.action('gravity');bus=b.sessions['left'].bus
        bus.positions[7]=-1.7;status=bus.status   # outside the re-taught range
        def speed(i,timeout=None):
            row=status(i,timeout)
            if i==1:row['velocity_rad_s']=1.5
            return row
        bus.status=speed
        self.cycle(b)
        self.assertTrue(b.enabled);self.assertIsNone(b.fault)
        self.assertEqual(len(bus.commands),7)
        self.assertTrue(b.last_rows['left']['7']['limit_warning']['outside_soft_limits'])
        self.assertTrue(all(cmd[0][1]==0 for cmd in bus.commands))
        bus.positions[7]=.1                       # back inside the taught range
        b.action('vr');self.assertTrue(b.last_action['ok']);self.assertEqual(b.sim.mode,'vr')

    def test_disconnect_holds_and_requires_explicit_vr_and_release(self):
        b=self.enabled();b.action('vr')
        self.cycle(b,[packet(False),packet(True)])
        self.assertTrue(b.sim.arms['left']['engaged'])
        self.cycle(b,[None])
        self.assertEqual(b.sim.mode,'hold');self.assertTrue(b.enabled)
        self.cycle(b,[packet(True)])
        self.assertFalse(b.sim.arms['left']['engaged'])
        b.action('vr');self.cycle(b,[packet(True)])
        self.assertFalse(b.sim.arms['left']['engaged'])
        self.cycle(b,[packet(False),packet(True)])
        self.assertTrue(b.sim.arms['left']['engaged'])

    def test_pose_timeout_is_not_masked_by_status_heartbeat(self):
        b=self.enabled();b.action('vr');self.cycle(b,[packet(False),packet(True)])
        b.sim.last_receive-=1
        self.cycle(b,[{'session':'test','action':'status'}])
        self.assertEqual(b.sim.mode,'hold');self.assertFalse(b.sim.arms['left']['engaged'])
        self.assertTrue(b.enabled)

    def test_hold_captures_measured_pose_without_old_command_jump_fault(self):
        b=self.enabled();b.sim.arms['left']['command'][0]+=.08
        b.previous['left'][0]+=.08
        self.cycle(b,[{'session':'t','action':'hold'}])
        self.assertTrue(b.enabled);self.assertIsNone(b.fault)
        self.assertAlmostEqual(b.last_rows['left']['1']['target_rad'],b.frames['left'][1]['q_rad'])

    def test_ready_and_zero_are_smooth_and_zero_never_sets_encoder(self):
        b=self.enabled();b.action('zero');self.assertTrue(b.last_action['ok'])
        self.assertIsNotNone(b.transition)
        self.cycle(b)
        self.assertTrue(b.enabled)
        for side,s in b.sessions.items():
            for cmd in s.bus.commands:
                i=cmd[0][0]
                self.assertLess(abs(cmd[0][3]-s.bus.positions[i]),.001)
        b.action('hold');b.action('ready');self.assertTrue(b.last_action['ok'])
        b.action('disable');self.assert_disabled(b)

    def test_motor_coordinate_conversion_and_gravity_scales(self):
        b=self.enabled();s=b.sessions['right'];spec=s.model[1]
        spec.direction=-1;spec.offset_rad=.1
        b.read(1);b.reset_targets();self.cycle(b)
        self.assertTrue(b.enabled)
        cmd=s.bus.commands[0];row=b.last_rows['right']['1']
        self.assertAlmostEqual(cmd[0][3],s.bus.positions[1])
        self.assertAlmostEqual(cmd[1]['tau'],-row['feedforward_nm'])
        self.assertAlmostEqual(row['feedforward_nm'],row['gravity_model_nm'])
        row2=b.last_rows['right']['2']
        self.assertAlmostEqual(row2['feedforward_nm'],row2['gravity_model_nm'])

    def test_legacy_position_gravity_and_drag_remain_partial(self):
        b=self.enabled();b.config.pop('position_gravity_scales')
        self.cycle(b)
        row=b.last_rows['right']['2']
        self.assertAlmostEqual(row['feedforward_nm'],.8*row['gravity_model_nm'])
        b.action('gravity');self.cycle(b)
        row=b.last_rows['right']['2']
        self.assertAlmostEqual(row['feedforward_nm'],.8*row['gravity_model_nm'])

    def test_gravity_to_position_blends_feedforward(self):
        b=self.enabled();b.action('gravity');self.cycle(b)
        b.action('hold')
        now=b.position_ramp
        _,rows=b.position_frame('right',now,1/30)
        self.assertAlmostEqual(rows['2']['feedforward_scale'],.8)
        _,rows=b.position_frame('right',now+b.config['ramp_s']/2,1/30)
        self.assertAlmostEqual(rows['2']['feedforward_scale'],.9)
        _,rows=b.position_frame('right',now+b.config['ramp_s'],1/30)
        self.assertAlmostEqual(rows['2']['feedforward_scale'],1.)

    def test_control_cycle_gap_is_recorded_and_never_disables(self):
        b=self.enabled();b.last_tick=time.monotonic()-1
        b.cycle([])
        self.assertTrue(b.enabled);self.assertIsNone(b.fault)
        self.assertIn('cycle_gap',[e['kind'] for e in b.events])

    def test_sustained_feedback_loss_disables_in_real_time_without_injected_clock(self):
        b=self.enabled();b.sessions['right'].bus.offline=7
        window=b.config.get('feedback_loss_s',.4)
        start=time.monotonic();cycles=0
        while b.enabled and time.monotonic()-start<window+1.:
            self.cycle(b);cycles+=1;time.sleep(.02)
        self.assertFalse(b.enabled,'sustained feedback loss must disable')
        self.assertGreater(cycles,3)                         # it carried the frame first
        self.assertGreaterEqual(time.monotonic()-start,window)   # and not before the window

    def test_short_feedback_gap_is_carried_not_disabled(self):
        b=self.enabled();b.sessions['right'].bus.offline=7
        self.cycle(b)
        self.assertTrue(b.enabled);self.assertIsNone(b.fault)
        self.assertIn('feedback_carried',[e['kind'] for e in b.events])
        b.sessions['right'].bus.offline=None
        self.cycle(b)
        self.assertTrue(b.enabled);self.assertNotIn('right',b.feedback_miss)

    def test_web_enable_handoff_uses_fresh_clock_and_discards_queued_motion(self):
        b=self.create();b.authorize();clock=[time.monotonic()]
        original=b.enable
        def slow_enable(now):
            clock[0]+=.25  # Serial enable/readback exceeds streaming deadline.
            return original(now)
        packets=[({'session':'t','action':a},clock[0]) for a in ('enable','gravity')]
        with patch('ir_openarm.vr_hardware.time.monotonic',side_effect=lambda:clock[0]), \
             patch('ir_openarm.controller.time.sleep'),patch.object(b,'enable',side_effect=slow_enable):
            b.cycle(packets,now=clock[0])
        self.assertTrue(b.enabled);self.assertIsNone(b.fault)
        self.assertEqual(b.sim.mode,'hold')
        self.assertAlmostEqual(b.last_tick,clock[0])
        self.assertEqual(b.timing['enable_handoff_ms'],250.)
        for side in ('left','right'):
            self.assertEqual(len(b.sessions[side].bus.commands),7)
            self.assertEqual(b.last_rows[side]['1']['feedforward_nm'],0.)
            self.assertGreaterEqual(b.frames[side][1]['feedback_monotonic_s'],clock[0])

    def test_web_enable_handoff_still_faults_on_slow_first_frame(self):
        b=self.create();b.authorize();clock=[time.monotonic()];original=b.read;reads=[0]
        def delayed_read(expected):
            result=original(expected);reads[0]+=1
            if reads[0]==4:clock[0]+=.25  # Fresh handoff read, after enable's own checks.
            return result
        with patch('ir_openarm.vr_hardware.time.monotonic',side_effect=lambda:clock[0]), \
             patch('ir_openarm.controller.time.sleep'),patch.object(b,'read',side_effect=delayed_read):
            b.cycle([({'session':'t','action':'enable'},clock[0])],now=clock[0])
        self.assert_disabled(b);self.assertTrue(b.fault)
        self.assertTrue(all(not s.bus.commands for s in b.sessions.values()))

    def ready_at_settle_deadline(self, expired=True):
        """Stationary wrist residual like the 2026-10-27 ready incident."""
        b=self.enabled();b.action('ready');tr=b.transition
        b.position_ramp-=30
        for side,s in b.sessions.items():
            for i in range(1,8):s.bus.positions[i]=float(tr['after'][side][i-1])
            s.bus.positions[6]+=.06 if side=='left' else -.068
        b.read(1)
        b.previous={s:tr['after'][s].copy() for s in b.sessions}
        tr['start']=time.monotonic()-tr['duration']-b.config['settle_timeout_s']+(-1 if expired else 1)
        return b

    def test_ready_timeout_keeps_torque_and_target_without_disabling(self):
        b=self.ready_at_settle_deadline(expired=False)
        self.cycle(b)
        before=b.last_rows;target={s:a['command'].copy() for s,a in b.sim.arms.items()}
        b.transition['start']-=2
        self.cycle(b)
        self.assertTrue(b.enabled);self.assertIsNone(b.fault)
        self.assertEqual(b.sim.mode,'hold');self.assertIsNone(b.transition)
        self.assertFalse(b.last_action['ok'])
        self.assertEqual(b.status()['control']['motion_inhibit']['reason'],'transition_not_settled')
        for s,a in b.sim.arms.items():
            np.testing.assert_array_equal(a['command'],target[s])
            np.testing.assert_array_equal(a['velocity'],np.zeros(7))
            self.assertFalse(b.sessions[s].bus.disables)
            for i in range(1,8):
                self.assertAlmostEqual(before[s][str(i)]['command_estimate_nm'],b.last_rows[s][str(i)]['command_estimate_nm'])
        self.cycle(b)
        self.assertTrue(b.enabled)
        self.assertEqual(sum(e['kind']=='transition_not_settled' for e in b.events),1)

    def test_timeout_blocks_motion_and_cannot_be_cleared_by_web_reenable(self):
        b=self.ready_at_settle_deadline();self.cycle(b)
        for action in ('ready','zero','vr','enable'):
            b.action(action);self.assertFalse(b.last_action['ok'])
            self.assertEqual(b.sim.mode,'hold')
        self.cycle(b,[packet(False),packet(True)])
        self.assertFalse(b.sim.arms['left']['engaged'])
        b.action('gravity');self.assertTrue(b.last_action['ok']);self.cycle(b)
        self.assertTrue(b.enabled);self.assertIsNotNone(b.motion_inhibit)
        b.action('hold');self.cycle(b);self.assertTrue(b.enabled)
        b.action('disable');self.assert_disabled(b)
        b.action('enable');self.assertFalse(b.last_action['ok'])
        with self.assertRaisesRegex(ValueError,'姿态到位失败'):b.enable(time.monotonic())

    def test_timeout_does_not_mask_feedback_fault(self):
        b=self.ready_at_settle_deadline()
        b.sessions['right'].bus.offline=7;self.lose_feedback_long_ago(b)
        self.cycle(b)
        self.assert_disabled(b,confirmed=False);self.assertTrue(b.fault)
        self.assertTrue(all(not s.bus.commands for s in b.sessions.values()))

    def test_tracking_or_speed_deviation_no_longer_stops_output(self):
        b=self.ready_at_settle_deadline()
        b.sessions['right'].bus.positions[1]-=.25                 # big tracking error
        bus=b.sessions['right'].bus;status=bus.status
        def fast(i,timeout=None):
            row=status(i,timeout);row['velocity_rad_s']=2.;return row
        bus.status=fast                                          # and overspeed feedback
        self.cycle(b)
        self.assertTrue(b.enabled);self.assertIsNone(b.fault)    # leashed + recorded, kept running
        self.assertTrue(b.sessions['right'].bus.commands)
        self.assertTrue(any(r.get('leash_clamped') for r in b.last_rows['right'].values()))
        self.assertTrue(any(r.get('actual_overspeed') for r in b.last_rows['right'].values()))

    def test_disable_wins_over_expired_transition(self):
        b=self.ready_at_settle_deadline()
        self.cycle(b,[{'session':'t','action':'disable'}])
        self.assert_disabled(b);self.assertIsNone(b.motion_inhibit)
        self.assertTrue(all(not s.bus.commands for s in b.sessions.values()))

    def test_successful_settle_does_not_inhibit_motion(self):
        b=self.ready_at_settle_deadline()
        for side,s in b.sessions.items():s.bus.positions[6]=float(b.transition['after'][side][5])
        self.cycle(b)
        self.assertTrue(b.enabled);self.assertIsNone(b.motion_inhibit)
        self.assertIsNone(b.transition);self.assertEqual(b.sim.mode,'hold')
        self.assertIn('ready',b.allowed_actions())

    def test_web_disable_repeated_id_still_stops_after_reenable(self):
        b=self.enabled();b.action('disable','stop');self.assert_disabled(b)
        with patch('ir_openarm.controller.time.sleep'):b.action('enable','enable')
        self.assertTrue(b.enabled);b.action('disable','stop');self.assert_disabled(b)


if __name__=='__main__':unittest.main()
