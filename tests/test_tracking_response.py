"""Behavior regressions for moving targets and position-mode gravity separation."""
from pathlib import Path
import sys
import unittest
import mujoco
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'sim'))
from ir_openarm.tracking_probe import make_sim,build_case,sample,packet,plant_step,set_q,SIDES
from ir_openarm.vr_hardware import validate_config


class TrackingResponseTests(unittest.TestCase):
    def test_tracking_arm_can_reach_requested_speed_and_brakes_if_feedback_stops(self):
        s=make_sim();case=build_case(s,'wide','right','reach')
        q0=np.asarray(case['nodes_rad'][0]);dt=1/30;remainder=0.;frozen=False;freeze_count=0
        greatest_lead=0.
        for n in range(420):
            t=n*dt;q,_=sample(case,max(0,t-2*dt))
            if frozen:s.data.qvel[:]=0
            s.accept(packet(s,q,q0,n,t),t);s.update(t,dt)
            arm=s.arms['right']
            if frozen:
                greatest_lead=max(greatest_lead,float(np.max(np.abs(arm['command']-s.data.qpos[arm['q']]))))
                freeze_count+=1
                if freeze_count>=30:break
            else:
                remainder+=dt;steps=int((remainder+1e-10)/s.model.opt.timestep)
                remainder-=steps*s.model.opt.timestep
                self.assertFalse(plant_step(s,steps))
                if np.max(np.abs(arm['velocity']))>.42 and np.max(np.abs(s.data.qvel[arm['dof']]))>.4:
                    frozen=True
        self.assertTrue(frozen,'following arm never reached normal requested joint speed')
        self.assertEqual(freeze_count,30)
        self.assertLess(greatest_lead,.15)
        # J4 is the commanded sweep axis. Redundant joints may still move
        # inside their lead budget as IK compensates the frozen arm.
        self.assertLess(abs(arm['velocity'][3]),.03)

    def test_moving_dual_target_lag_improves_without_relaxing_limits(self):
        errors=[]
        for enabled in (False,True):
            s=make_sim();s.config['joint_velocity_feedforward']=enabled
            case=build_case(s,'normal','both','diagonal')
            q0=np.asarray(case['nodes_rad'][0]);d=mujoco.MjData(s.model)
            d.qpos[:]=s.data.qpos
            row=[];remainder=0.;dt=1/30
            previous=np.zeros((2,7))
            for n in range(240):
                t=n*dt;q,_=sample(case,max(0,t-2*dt))
                s.accept(packet(s,q,q0,n,t),t);s.update(t,dt)
                v=np.array([s.arms[k]['velocity'] for k in SIDES])
                self.assertLessEqual(float(np.max(np.abs(v))),.45+1e-10)
                self.assertLessEqual(float(np.max(np.abs(v-previous)))/dt,.8+1e-9)
                previous=v.copy()
                remainder+=dt;steps=int((remainder+1e-10)/s.model.opt.timestep)
                remainder-=steps*s.model.opt.timestep
                self.assertFalse(plant_step(s,steps))
                set_q(s,q,d)
                row.extend(float(np.linalg.norm(s.tcp(k)[0]-s.tcp(k,d)[0])) for k in SIDES)
            errors.append(float(np.percentile(row,95)))
            p=packet(s,q0,q0,240,8.)
            for c in p['controllers'].values():c['grip']=False
            s.accept(p,8.)
            for a in s.arms.values():
                self.assertIsNone(a['ik_target'])
                np.testing.assert_allclose(a['velocity'],0)
        self.assertLess(errors[1],.01)
        self.assertLess(errors[1],.5*errors[0])

    def test_position_gravity_config_rejects_bad_values(self):
        import json,copy
        good=json.loads((ROOT/'config/vr_hardware.json').read_text())
        for value in ([1.]*6,[1.3]*7,[float('nan')]*7,[-1.]*7):
            c=copy.deepcopy(good);c['position_gravity_scales']['left']=value
            with self.assertRaises(ValueError):validate_config(c)
        c=copy.deepcopy(good);c['joint_velocity_feedforward']='true'
        with self.assertRaises(ValueError):validate_config(c)
