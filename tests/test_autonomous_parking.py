import unittest
from types import SimpleNamespace
import numpy as np
from unittest.mock import patch
from ir_openarm.cli.autonomous_friction_tune import parking_entry,drive_path,taper_support,profile


class AutonomousParkingTests(unittest.TestCase):
    def taper_backend(self,speed=0.):
        b=self.backend(np.zeros((2,7)),np.zeros((2,7)))
        b.sim.data.qvel=np.full(14,speed)
        for n,s in enumerate(('left','right')):
            b.sim.arms[s].update(dof=np.arange(n*7,(n+1)*7),velocity=np.zeros(7))
        b.config=dict(requested_hz=60,kd=np.array(profile()['kd'])*2)
        b.enabled=True;b.fault=None;b.samples=[]
        b.cycle=lambda *args:b.samples.append((b.support_scale,b.parking_damping_scale.copy()))
        return b

    def test_taper_lowers_damping_without_removing_rest_envelope(self):
        b=self.taper_backend();clock=iter(np.arange(0,100,.1));events=[]
        with patch('ir_openarm.cli.autonomous_friction_tune.time.monotonic',side_effect=lambda:float(next(clock))),patch('ir_openarm.cli.autonomous_friction_tune.time.sleep'):
            self.assertTrue(taper_support(b,np.zeros((2,7)),lambda:False,events.append))
        self.assertEqual(b.samples[0][0]<1.,True)
        self.assertEqual(b.samples[-1][0],0.)
        np.testing.assert_allclose(b.samples[-1][1],.5)
        self.assertEqual(events[-1]['kind'],'parking_zero_support_stable')

    def test_taper_still_aborts_on_speed_excursion(self):
        b=self.taper_backend(.26);events=[]
        with patch('ir_openarm.cli.autonomous_friction_tune.time.sleep'):
            self.assertFalse(taper_support(b,np.zeros((2,7)),lambda:False,events.append))
        self.assertEqual(events[-1]['kind'],'parking_taper_drift')

    def backend(self,q,command):
        return SimpleNamespace(sim=SimpleNamespace(data=SimpleNamespace(qpos=np.asarray(q).reshape(-1)),arms={
            s:dict(q=np.arange(n*7,(n+1)*7),command=np.array(command[n])) for n,s in enumerate(('left','right'))}))

    def test_rejected_preparation_near_rest_tapers_without_ready_jump(self):
        park=np.zeros((2,7));ready=np.ones((2,7));q=park.copy();q[1,3]=-.05
        b=self.backend(q,park+.003)
        self.assertEqual(parking_entry(b,dict(nodes_rad=[ready.tolist(),park.tolist()]),park),'taper')

    def test_ready_return_requires_current_command_continuity(self):
        park=np.zeros((2,7));ready=np.ones((2,7));plan=dict(nodes_rad=[ready,park])
        self.assertEqual(parking_entry(self.backend(ready-.02,ready),plan,park),'path')
        self.assertEqual(parking_entry(self.backend(ready*.5,ready*.5),plan,park),'hold')
        self.assertEqual(parking_entry(self.backend(ready-.02,ready+.002),plan,park),'hold')

    def test_stale_drive_path_rejected_before_cycle_or_mode_change(self):
        b=self.backend(np.zeros((2,7)),np.zeros((2,7)));events=[]
        self.assertFalse(drive_path(b,dict(nodes_rad=[np.ones((2,7))]),None,lambda:False,events.append))
        self.assertEqual(events[0]['kind'],'parking_path_rejected')
        self.assertFalse(hasattr(b.sim,'mode'))

    def test_nonfinite_pose_does_not_select_motion_or_taper(self):
        park=np.zeros((2,7));q=park.copy();q[0,0]=np.nan
        self.assertEqual(parking_entry(self.backend(q,park),dict(nodes_rad=[park]),park),'hold')


if __name__=='__main__':unittest.main()
