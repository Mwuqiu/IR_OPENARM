"""No hardware: approach geometry, exact start, handoff and soft failure."""
import contextlib
import io
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'sim'))
from ir_openarm.tracking_probe import make_sim,build_case,Clearance,set_q,SIDES,sample
from ir_openarm.probe_approach import plan_approach,run_approach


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


if __name__=='__main__':unittest.main()
