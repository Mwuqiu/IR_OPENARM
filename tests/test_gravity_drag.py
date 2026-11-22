import unittest
import math
from pathlib import Path
from ir_openarm.cli.gravity_drag import GravityDragSession
from ir_openarm.identification import settings,PosePreparationError
from tests.test_identification import SyntheticBus

class DragTests(unittest.TestCase):
    def create(self):
        c=settings(Path(__file__).resolve().parents[1]/'config/gravity_drag_right.json')
        c.pop('passive_joints',None)
        bus=SyntheticBus();bus.positions[2]=.3
        s=GravityDragSession(bus,c);s.preflight();s.enable()
        return bus,s

    def test_displaced_pose_has_no_spring_and_uses_gravity_and_damping(self):
        bus,s=self.create();frame=s.read_frame(1)
        old={i:r['q_rad'] for i,r in frame.items()}
        # Simulate manual motion larger than the holding error limit, in small steps.
        for _ in range(5):
            bus.positions[1]+=.04
            frame=s.read_frame(1);frame[1]['dq_rad_s']=.4
            rows=s.command_frame(frame,old,dict.fromkeys(old,99.),.8)
        self.assertEqual(rows['1']['kp'],0)
        self.assertEqual(rows['1']['target_rad'],frame[1]['q_rad'])
        self.assertAlmostEqual(rows['1']['pd_nm'],-s.kd[1]*.4)
        scales=s.config.get('gravity_scales',[s.config['gravity_scale']]*7)
        for i in range(1,8):
            self.assertAlmostEqual(rows[str(i)]['feedforward_nm'],
                                   .8/s.config['gravity_scale']*scales[i-1]*rows[str(i)]['gravity_model_nm'])
        self.assertTrue(all(cmd[0][1]==0 for cmd in bus.commands))

    def test_limit_warning_continues_compensation_without_clamping(self):
        bus,s=self.create();frame=s.read_frame(1)
        frame[2]['q_rad']=-.3  # Beyond the model's -10deg limit.
        rows=s.command_frame(frame,{}, {},.8)
        self.assertTrue(rows['2']['limit_warning']['outside_soft_limits'])
        self.assertEqual(rows['2']['q_rad'],-.3)
        self.assertEqual(len(bus.commands),7)
        self.assertTrue(all(cmd[0][1]==0 and cmd[0][3]==0 for cmd in bus.commands))

    def test_margin_warning_and_large_manual_displacement_do_not_stop(self):
        bus,s=self.create();frame=s.read_frame(1)
        frame[2]['q_rad']=s.model[2].lower_rad+s.safety.limit_margin_rad*.5  # inside the 2deg margin by construction
        frame[1]['q_rad']+=.2  # More than the position-servo 5deg jump threshold.
        rows=s.command_frame(frame,{}, {},.8)
        self.assertIsNotNone(rows['2']['limit_warning'])
        self.assertFalse(rows['2']['limit_warning']['outside_soft_limits'])
        self.assertTrue(bus.commands)

    def test_fault_and_stale_feedback_still_send_no_partial_frame(self):
        bus,s=self.create();frame=s.read_frame(1)
        frame[7]['state_code']=0
        with self.assertRaisesRegex(RuntimeError,'unexpected motor state'):
            s.command_frame(frame,{}, {},.8)
        self.assertFalse(bus.commands)
        frame[7]['state_code']=1;frame[7]['feedback_monotonic_s']-=1
        with self.assertRaisesRegex(RuntimeError,'stale'):
            s.command_frame(frame,{}, {},.8)
        self.assertFalse(bus.commands)

    def test_warning_policy_can_start_in_margin_without_position_servo_seed(self):
        c=settings(Path(__file__).resolve().parents[1]/'config/gravity_drag_right.json')
        c.pop('passive_joints',None)
        bus=SyntheticBus();bus.positions[2]=math.radians(-30)   # below the re-taught J2 lower stop
        s=GravityDragSession(bus,c);s.preflight();s.enable()
        self.assertEqual(len(bus.enabled),7)
        self.assertFalse(bus.commands)

    def test_stop_policy_still_rejects_pose_outside_margin(self):
        c=settings(Path(__file__).resolve().parents[1]/'config/gravity_drag_right.json');c.pop('passive_joints',None);c['limit_policy']='stop'
        bus=SyntheticBus();bus.positions[2]=math.radians(-30)   # below the re-taught J2 lower stop
        s=GravityDragSession(bus,c)
        with self.assertRaises(PosePreparationError):s.preflight()
        self.assertFalse(bus.enabled)

    def test_manual_speed_is_recorded_without_speed_trip(self):
        bus,s=self.create();status=bus.status
        def fast(i,timeout=None):
            row=status(i,timeout)
            if i==1:row['velocity_rad_s']=1.2
            return row
        bus.status=fast
        frame=s.read_frame(1)
        self.assertEqual(frame[1]['dq_rad_s'],1.2)
        rows=s.command_frame(frame,{}, {},.8)
        self.assertEqual(rows['1']['dq_rad_s'],1.2)
        self.assertEqual(rows['1']['kp'],0)


if __name__=='__main__':unittest.main()
