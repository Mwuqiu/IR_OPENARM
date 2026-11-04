"""No hardware: approach geometry, exact start, handoff and soft failure."""
import contextlib
import io
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import mujoco
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'sim'))
from ir_openarm.tracking_probe import make_sim,build_case,Clearance,set_q,SIDES,sample
from ir_openarm.probe_approach import (RECOVERY_MAX_RAD, plan_approach, plan_recovery,
                                       run_approach, run_recovery)


class ApproachTests(unittest.TestCase):
    def setup_path(self):
        sim=make_sim();case=build_case(sim,'check','left','yaw')
        q=np.array(case['nodes_rad'][0]);q[0,0]-=.05;q[1,0]+=.03
        set_q(sim,q);sim.release()
        return sim,case

    def test_plan_exact_endpoint_and_smooth_bounds_without_mutating_feedback(self):
        sim,case=self.setup_path();before=sim.data.qpos.copy()
        p=plan_approach(sim,case,Clearance(sim))
        np.testing.assert_array_equal(p['nodes_rad'][-1],case['nodes_rad'][0])
        np.testing.assert_array_equal(sim.data.qpos,before)
        self.assertGreaterEqual(p['min_clearance_m'],.02)
        self.assertGreaterEqual(p['times_s'][-1],12)
        ts=np.linspace(0,p['times_s'][-1],2001)
        velocity=np.array([sample(p,t)[1] for t in ts])
        self.assertLessEqual(np.max(np.abs(velocity)),.25)
        self.assertLessEqual(np.max(np.abs(np.diff(velocity,axis=0)/(ts[1]-ts[0]))),.5)
        np.testing.assert_allclose(velocity[[0,-1]],0,atol=1e-12)

    def test_invalid_or_colliding_approach_is_rejected_before_motion(self):
        sim,case=self.setup_path()
        with self.assertRaisesRegex(ValueError,'clearance'):
            plan_approach(sim,case,SimpleNamespace(minimum=lambda d:.019))
        sim.data.qpos[sim.arms['left']['q'][3]]=-.1
        with self.assertRaisesRegex(ValueError,'working interval'):plan_approach(sim,case,Clearance(sim))
        sim.data.qpos[sim.arms['left']['q'][3]]=float('nan')
        with self.assertRaisesRegex(ValueError,'invalid'):plan_approach(sim,case,Clearance(sim))

    def run_fake(self, bias=0., moved=False, stop=False):
        sim,case=self.setup_path();clear=Clearance(sim)
        plan=plan_approach(sim,case,clear);clock=[0.];events=[];records=[];calls=[]
        backend=SimpleNamespace(sim=sim,config={'requested_hz':30},fault=None,enabled=True,
            motion_inhibit=None,event=lambda kind,**kw:events.append({'kind':kind,**kw}))
        def cycle(packets,now,interrupt,target_provider=None):
            calls.append(now)
            if target_provider:target_provider(backend,now,1/30)
            q=np.array([sim.arms[s]['command'] for s in SIDES]);q[0,5]+=bias
            set_q(sim,q)
        backend.cycle=cycle
        shutdown=SimpleNamespace(is_set=lambda:stop,wait=lambda dt:clock.__setitem__(0,clock[0]+max(dt,1/30)))
        if moved:sim.arms['left']['command'][0]+=.01
        with patch('ir_openarm.probe_approach.time.monotonic',side_effect=lambda:clock[0]),contextlib.redirect_stdout(io.StringIO()):
            result=run_approach(backend,case,plan,clear,shutdown,records.append)
        return result,backend,case,events,records,calls

    def test_success_reaches_exact_start_and_waits_before_handoff(self):
        ok,b,case,events,rows,calls=self.run_fake()
        self.assertTrue(ok);self.assertEqual(b.sim.mode,'hold')
        self.assertEqual(events[-1]['kind'],'approach_complete')
        self.assertGreaterEqual(events[-1]['duration_s'],12.5)
        for n,s in enumerate(SIDES):np.testing.assert_array_equal(b.sim.arms[s]['command'],case['nodes_rad'][0][n])
        self.assertGreater(len(rows),300)

    def test_steady_residual_keeps_final_target_and_blocks_test(self):
        ok,b,case,events,rows,calls=self.run_fake(bias=.06)
        self.assertFalse(ok);self.assertTrue(b.enabled);self.assertIsNone(b.fault)
        self.assertEqual(b.sim.mode,'hold');self.assertIsNotNone(b.motion_inhibit)
        self.assertEqual(events[-1]['kind'],'approach_blocked')
        self.assertFalse(any(e['kind']=='approach_complete' for e in events))
        for n,s in enumerate(SIDES):
            np.testing.assert_array_equal(b.sim.arms[s]['command'],case['nodes_rad'][0][n])
            np.testing.assert_array_equal(b.sim.arms[s]['velocity'],0)

    def test_movement_during_enable_does_not_execute_old_approach(self):
        ok,b,case,events,rows,calls=self.run_fake(moved=True)
        self.assertFalse(ok);self.assertEqual(calls,[]);self.assertTrue(b.enabled)
        self.assertEqual(b.sim.mode,'hold')

    def test_local_stop_does_not_start_approach(self):
        with self.assertRaisesRegex(RuntimeError,'operator stopped'):self.run_fake(stop=True)


class RecoveryTests(unittest.TestCase):
    def setup_out_of_range(self, j4=-0.1):
        sim=make_sim();case=build_case(sim,'check','left','yaw')
        q=np.array(case['nodes_rad'][0])
        set_q(sim,q);sim.release()
        sim.data.qpos[sim.arms['left']['q'][3]]=j4
        mujoco.mj_forward(sim.model,sim.data)
        return sim,case

    def test_none_when_already_inside_interval(self):
        sim,case=self.setup_out_of_range()
        q=np.array(case['nodes_rad'][0]);set_q(sim,q)
        self.assertIsNone(plan_recovery(sim,Clearance(sim)))

    def test_plan_clamps_only_out_of_range_joints_monotone_inward(self):
        sim,case=self.setup_out_of_range(j4=-.1)
        plan=plan_recovery(sim,Clearance(sim))
        self.assertEqual([(m['side'],m['joint']) for m in plan['moves']],[('left',4)])
        lo,hi=sim.arms['left']['limits'][3]
        target=plan['nodes_rad'][1]
        self.assertGreaterEqual(target[0][3],lo)
        self.assertLessEqual(target[0][3],hi)
        self.assertGreaterEqual(plan['times_s'][-1],4.)
        self.assertGreaterEqual(plan['min_clearance_m'],.02)
        ts=np.linspace(0,plan['times_s'][-1],501)
        excursion=[max(0.,lo-sample(plan,t)[0][0][3]) for t in ts]
        self.assertTrue(np.all(np.diff(excursion)<=1e-12))  # monotone inward
        self.assertAlmostEqual(excursion[-1],0.,places=6)

    def test_large_excursion_still_requires_human(self):
        sim,case=self.setup_out_of_range(j4=-.6)
        lo=sim.arms['left']['limits'][0+3][0]
        self.assertGreater(lo-(-.6),RECOVERY_MAX_RAD)
        with self.assertRaisesRegex(ValueError,'by hand'):plan_recovery(sim,Clearance(sim))

    def test_colliding_current_pose_is_rejected(self):
        sim,case=self.setup_out_of_range()
        with self.assertRaisesRegex(ValueError,'clearance'):
            plan_recovery(sim,SimpleNamespace(minimum=lambda d:.019))

    def test_moving_arm_is_rejected(self):
        sim,case=self.setup_out_of_range()
        sim.data.qvel[sim.arms['left']['dof'][3]]=.1
        with self.assertRaisesRegex(ValueError,'hold still'):plan_recovery(sim,Clearance(sim))

    def fake_backend(self,sim,inhibit=False):
        events=[]
        backend=SimpleNamespace(sim=sim,config={'requested_hz':30},fault=None,enabled=True,
            motion_inhibit=None,transition=None,
            frames={s:{i:{'q_rad':float(sim.data.qpos[sim.arms[s]['q'][i-1]])} for i in range(1,8)} for s in SIDES})
        def reset_targets():
            for s in SIDES:sim.arms[s]['command']=sim.data.qpos[sim.arms[s]['q']].copy()
        backend.reset_targets=reset_targets
        backend.event=lambda kind,**kw:events.append({'kind':kind,**kw})
        def cycle(packets,now,interrupt,target_provider=None):
            tr=backend.transition
            if tr is None:return
            u=min(1.,(now-tr['start'])/tr['duration'])
            h=10*u**3-15*u**4+6*u**5
            for s in SIDES:
                q=tr['before'][s]+h*(tr['after'][s]-tr['before'][s])
                sim.data.qpos[sim.arms[s]['q']]=q
                sim.arms[s]['command']=q.copy()
            if u>=1:
                backend.transition=None;sim.mode='hold'
                if inhibit:backend.motion_inhibit={'message':'not settled','action':'recover'}
        backend.cycle=cycle
        return backend,events

    def test_run_recovery_moves_into_interval_and_recaptures(self):
        sim,case=self.setup_out_of_range(j4=-.1)
        plan=plan_recovery(sim,Clearance(sim))
        backend,events=self.fake_backend(sim)
        clock=[0.]
        shutdown=SimpleNamespace(is_set=lambda:False,wait=lambda dt:clock.__setitem__(0,clock[0]+max(dt,1/30)))
        with patch('ir_openarm.probe_approach.time.monotonic',side_effect=lambda:clock[0]):
            run_recovery(backend,plan,shutdown)
        self.assertIsNone(backend.transition)
        self.assertIsNone(backend.motion_inhibit)
        self.assertEqual(sim.mode,'hold')
        lo,hi=sim.arms['left']['limits'][3]
        q=sim.data.qpos[sim.arms['left']['q'][3]]
        self.assertGreaterEqual(q,lo);self.assertLessEqual(q,hi)
        np.testing.assert_array_equal(sim.arms['left']['command'],sim.data.qpos[sim.arms['left']['q']])
        self.assertEqual(events[0]['kind'],'recovery_start')
        self.assertEqual(events[-1]['kind'],'recovery_complete')

    def test_run_recovery_skips_when_already_inside(self):
        sim,case=self.setup_out_of_range()
        q=np.array(case['nodes_rad'][0]);set_q(sim,q)
        backend,events=self.fake_backend(sim)
        clock=[0.]
        shutdown=SimpleNamespace(is_set=lambda:False,wait=lambda dt:None)
        with patch('ir_openarm.probe_approach.time.monotonic',side_effect=lambda:clock[0]):
            run_recovery(backend,None,shutdown)
        self.assertIsNone(backend.transition)
        self.assertEqual(events[0]['kind'],'recovery_skipped')

    def test_unsettled_recovery_raises(self):
        sim,case=self.setup_out_of_range(j4=-.1)
        plan=plan_recovery(sim,Clearance(sim))
        backend,events=self.fake_backend(sim,inhibit=True)
        clock=[0.]
        shutdown=SimpleNamespace(is_set=lambda:False,wait=lambda dt:clock.__setitem__(0,clock[0]+max(dt,1/30)))
        with (patch('ir_openarm.probe_approach.time.monotonic',side_effect=lambda:clock[0]),
              self.assertRaisesRegex(RuntimeError,'did not settle')):
            run_recovery(backend,plan,shutdown)


if __name__=='__main__':unittest.main()
