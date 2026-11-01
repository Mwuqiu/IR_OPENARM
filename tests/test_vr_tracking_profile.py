import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from tests.test_vr_hardware import HardwareTests
from ir_openarm.vr_tracking_profile import load_tracking_profile,tracking_backend
from ir_openarm.compensated_hardware import CompensatedHardwareVR

ROOT=Path(__file__).resolve().parents[1]


class TrackingProfileTests(unittest.TestCase):
    def setUp(self):
        self.base=json.loads((ROOT/'config/vr_hardware.json').read_text())
        self.path=ROOT/'config/vr_tracking_tuned.json'

    def test_load_does_not_mutate_base_or_enable_any_hardware(self):
        before=copy.deepcopy(self.base);c,p=load_tracking_profile(self.base,self.path)
        self.assertEqual(self.base,before)
        self.assertEqual(c['requested_hz'],60)
        self.assertEqual(c['target_speed_rad_s'],.08)
        self.assertEqual(c['tracking_error_rad'],self.base['tracking_error_rad'])
        self.assertNotIn('bias_nm',p)

    def test_rejects_invalid_bands_and_introductory_speed_override(self):
        profile=json.loads(self.path.read_text())
        for field in ('speed','band','poll'):
            p=copy.deepcopy(profile)
            if field=='speed':p['hardware_overrides']['target_speed_rad_s']=.2
            if field=='band':p['bands_nm']['left'][0]=1.51
            if field=='poll':p['status_poll_interval_s']=float('nan')
            with tempfile.TemporaryDirectory() as d:
                path=Path(d)/'bad.json';path.write_text(json.dumps(p))
                with self.assertRaises(ValueError):load_tracking_profile(self.base,path)

    def test_profile_backend_enable_hold_and_disable_preserve_targets(self):
        config,profile=load_tracking_profile(self.base,self.path)
        def create(sessions,sim,c,log):
            for session in sessions.values():
                session.bus.controller=SimpleNamespace(Limit_Param=[[12.5,45.,54.]])
                session.bus._motor=lambda i:SimpleNamespace(MotorType=0)
            return tracking_backend(sessions,sim,config,log,profile)
        with patch('tests.test_vr_hardware.DualHardwareVR',side_effect=create):b=HardwareTests().enabled()
        self.assertIsInstance(b,CompensatedHardwareVR)
        self.assertEqual(b.compensation_strength,1.)
        self.assertEqual(b.sim.mode,'hold')
        before={s:a['command'].copy() for s,a in b.sim.arms.items()}
        HardwareTests().cycle(b)
        self.assertTrue(b.enabled);self.assertIsNone(b.fault)
        for s,a in b.sim.arms.items():np.testing.assert_array_equal(a['command'],before[s])
        self.assertTrue(b.disable());self.assertTrue(b.disable_confirmed)

    def test_responsive_candidate_keeps_hard_guards_and_requires_explicit_profile(self):
        path=ROOT/'config/vr_tracking_responsive_sim.json'
        c,p=load_tracking_profile(self.base,path)
        old,_=load_tracking_profile(self.base,self.path)
        self.assertEqual(c['kp'],old['kp']);self.assertEqual(c['kd'],old['kd'])
        for key in ('tracking_error_rad','command_lead_rad','max_target_position_error_m',
                    'input_timeout_s','connection_timeout_s','ramp_s'):
            self.assertEqual(c[key],self.base[key])
        self.assertEqual(p['validation'],'simulation_only')
        for field,value in (('target_speed_rad_s',.4),('target_accel_rad_s2',.9),
                            ('target_filter_tau_s',float('nan')),('command_lead_rad',.09)):
            bad=copy.deepcopy(p);bad['hardware_overrides'][field]=value
            with tempfile.TemporaryDirectory() as d:
                target=Path(d)/'bad.json';target.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):load_tracking_profile(self.base,target)
        # A fake, unenabled backend proves the filter reaches the shared IK path.
        with patch('tests.test_vr_hardware.DualHardwareVR',
                   side_effect=lambda sessions,sim,config,log:tracking_backend(sessions,sim,c,log,p)):
            b=HardwareTests().create()
        self.assertFalse(b.enabled)
        self.assertEqual(b.sim.config['target_filter_tau_s'],.03)
        self.assertEqual(b.sim.config['joint_limit_braking_margin_rad'],.015)

    def test_responsive_delayed_physics_improves_yaw_and_timeout_clears_motion(self):
        from tune_vr_response import run,simulation
        from ir_openarm.tracking_probe import packet,SIDES
        old,_=load_tracking_profile(self.base,self.path)
        new,_=load_tracking_profile(self.base,ROOT/'config/vr_tracking_responsive_sim.json')
        before,_=run(old,pattern='yaw',duration=6.,delay_frames=2)
        after,_=run(new,pattern='yaw',duration=6.,delay_frames=2)
        self.assertLess(after['error_p95_mm'],.4*before['error_p95_mm'])
        self.assertLess(after['max_actual_speed_rad_s'],new['actual_speed_limit_rad_s'])
        self.assertEqual(after['torque_saturated_steps'],0)
        self.assertEqual(after['joint_outside_steps'],0)
        sim=simulation(new)
        q=np.array([sim.arms[s]['home'] for s in SIDES])
        sim.accept(packet(sim,q,q,0,0.),0.)
        sim.accept(packet(sim,q,q,1,.01),.01)
        sim.update(.01,.01)
        sim.update(1.,.02)
        for arm in sim.arms.values():
            self.assertFalse(arm['engaged'])
            np.testing.assert_array_equal(arm['velocity'],0.)
            self.assertIsNone(arm['ik_target'])

    def test_candidate_brakes_at_joint_edge_without_outward_velocity_at_clip(self):
        from tune_vr_response import simulation
        import mujoco
        c,_=load_tracking_profile(self.base,ROOT/'config/vr_tracking_responsive_sim.json')
        sim=simulation(c)
        arm=sim.arms['right'];initial=arm['command'].copy()
        arm['engaged']=True;arm['target']=arm['raw_target']=sim.tcp('right')
        desired=initial.copy();desired[3]=arm['limits'][3,0]+.015
        min_command=initial[3];last_v=0.
        with patch.object(sim,'solve',return_value=desired):
            for n in range(420):
                now=n/60;sim.last_receive=now
                sim.data.qpos[arm['q']]=arm['command']
                sim.data.qvel[arm['dof']]=arm['velocity']
                mujoco.mj_forward(sim.model,sim.data)
                sim.update(now,1/60)
                min_command=min(min_command,float(arm['command'][3]))
                self.assertLessEqual(abs(arm['velocity'][3]-last_v),.8/60+1e-10)
                last_v=arm['velocity'][3]
        self.assertGreaterEqual(min_command,arm['limits'][3,0]+.015-1e-7)
        self.assertLess(abs(last_v),1e-6)
