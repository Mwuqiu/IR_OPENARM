"""No serial access: enabled-hold planning, continuous approach and settled handoff."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'sim'))
from ir_openarm.tracking_probe import SIDES,make_sim,set_q,Clearance,sample
from ir_openarm.enabled_probe_start import build_enabled_approach,approach_from_enabled_hold,START_TOLERANCE_RAD
from ir_openarm.probe_validation import check_start


class EnabledStartTests(unittest.TestCase):
    def test_worker_uses_enabled_command_and_screens_exact_endpoint(self):
        sim=make_sim();target=np.array([sim.arms[s]['home'] for s in SIDES]);command=target.copy();command[:,0]-=.05
        actual=command.copy();actual[:,5]+=.003
        plan=build_enabled_approach(dict(command_rad=command.tolist(),actual_rad=actual.tolist(),target_rad=target.tolist()))
        np.testing.assert_array_equal(plan['nodes_rad'][0],command)
        np.testing.assert_array_equal(plan['nodes_rad'][-1],target)
        self.assertGreaterEqual(plan['times_s'][-1],12.)
        self.assertGreaterEqual(plan['min_clearance_m'],.02)
        self.assertEqual(plan['settle_s'],10.)
        np.testing.assert_allclose(sample(plan,0)[1],0,atol=1e-12)
        np.testing.assert_allclose(sample(plan,plan['times_s'][-1])[1],0,atol=1e-12)

    def test_worker_rejects_bad_measured_start_even_when_command_path_is_legal(self):
        sim=make_sim();q=np.array([sim.arms[s]['home'] for s in SIDES]);actual=q.copy();actual[0,0]+=.09
        with self.assertRaisesRegex(ValueError,'holding error'):
            build_enabled_approach(dict(command_rad=q,actual_rad=actual,target_rad=q))
        actual=q.copy();actual[0,3]=sim.arms['left']['limits'][3,0]-.01
        with self.assertRaises(ValueError):build_enabled_approach(dict(command_rad=actual,actual_rad=actual,target_rad=q))
        actual=q.copy();actual[0,0]=np.nan
        with self.assertRaisesRegex(ValueError,'invalid'):build_enabled_approach(dict(command_rad=q,actual_rad=actual,target_rad=q))

    def fake_run(self,bias=.026,worker_error=False,cancel=False,changed=False):
        sim=make_sim();target=np.array([sim.arms[s]['home'] for s in SIDES]);start=target.copy();start[:,0]-=.05
        set_q(sim,start);sim.release();clock=[0.];events=[];cycles=[];rows=[];worker_cycles=[];processes=[]
        b=SimpleNamespace(sim=sim,config={'requested_hz':30},enabled=True,fault=None,motion_inhibit=None,
                          event=lambda kind,**kw:events.append(dict(kind=kind,**kw)))
        def cycle(packets,now,interrupt,target_provider=None):
            if target_provider:target_provider(b,now,1/30)
            q=np.array([sim.arms[s]['command'] for s in SIDES]);q[:,5]+=bias
            set_q(sim,q);cycles.append((now,q.copy(),target_provider is not None))
        b.cycle=cycle
        stop=lambda:cancel and clock[0]>.7
        shutdown=SimpleNamespace(is_set=stop,wait=lambda dt:clock.__setitem__(0,clock[0]+max(dt,1/30)))
        class Process:
            def __init__(self,args,**kwargs):
                self.returncode=None;self.polls=0;processes.append(self)
                request=json.loads(Path(args[-2]).read_text());worker_cycles.append(len(cycles))
                plan=dict(nodes_rad=[request['command_rad'],request['target_rad']],times_s=[0.,12.],settle_s=1.)
                if not worker_error:Path(args[-1]).write_text(json.dumps(plan))
                if changed:sim.arms['left']['command'][0]+=.005
            def poll(self):
                self.polls+=1
                if self.polls>8:self.returncode=2 if worker_error else 0
                return self.returncode
            def terminate(self):self.returncode=-15
            def kill(self):self.returncode=-9
            def wait(self,timeout):return self.returncode
        with tempfile.TemporaryDirectory() as tmp,contextlib.ExitStack() as stack:
            stack.enter_context(patch('ir_openarm.enabled_probe_start.subprocess.Popen',Process))
            stack.enter_context(patch('ir_openarm.enabled_probe_start.time.monotonic',side_effect=lambda:clock[0]))
            stack.enter_context(patch('ir_openarm.probe_approach.time.monotonic',side_effect=lambda:clock[0]))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            ok=approach_from_enabled_hold(b,dict(nodes_rad=[target.tolist()]),Clearance(sim),shutdown,rows.append,Path(tmp)/'approach')
        return ok,b,target,events,cycles,rows,worker_cycles,processes

    def test_hold_cycles_continue_during_planning_then_slow_approach_and_settle(self):
        ok,b,target,events,cycles,rows,worker,processes=self.fake_run()
        self.assertTrue(ok);self.assertTrue(b.enabled);self.assertIsNone(b.motion_inhibit)
        first_motion=next(i for i,x in enumerate(cycles) if x[2])
        self.assertGreater(first_motion,worker[0]+3)
        self.assertLessEqual(max(np.diff([x[0] for x in cycles])),1/30+1e-9)
        self.assertEqual(events[-1]['kind'],'approach_complete')
        self.assertGreaterEqual(events[-1]['duration_s'],12.5)
        for n,s in enumerate(SIDES):np.testing.assert_array_equal(b.sim.arms[s]['command'],target[n])
        # The new autonomous gate accepts 1.49deg; formal default stays 1.15deg.
        check_start(b.sim,dict(nodes_rad=[target]),tolerance_rad=START_TOLERANCE_RAD)
        with self.assertRaises(ValueError):check_start(b.sim,dict(nodes_rad=[target]))
        self.assertGreater(len(rows),300)

    def test_unsettled_endpoint_keeps_support_and_does_not_handoff(self):
        ok,b,target,events,cycles,rows,worker,processes=self.fake_run(bias=.04)
        self.assertFalse(ok);self.assertTrue(b.enabled);self.assertIsNone(b.fault)
        self.assertEqual(b.sim.mode,'hold');self.assertEqual(events[-1]['kind'],'approach_blocked')
        self.assertFalse(any(e['kind']=='approach_complete' for e in events))

    def test_failed_worker_or_changed_command_never_starts_motion(self):
        for kwargs in [dict(worker_error=True),dict(changed=True),dict(cancel=True)]:
            with self.subTest(kwargs=kwargs):
                ok,b,target,events,cycles,rows,worker,processes=self.fake_run(**kwargs)
                self.assertFalse(ok);self.assertTrue(b.enabled);self.assertFalse(rows)
                self.assertFalse(any(c[2] for c in cycles))

    def test_tolerance_cannot_be_unbounded(self):
        sim=make_sim();target=[sim.arms[s]['home'] for s in SIDES]
        for tolerance in (0.,.051,float('nan')):
            with self.assertRaises(ValueError):check_start(sim,dict(nodes_rad=[target]),tolerance_rad=tolerance)
        sim.data.qvel[sim.arms['left']['dof'][0]]=np.nan
        with self.assertRaisesRegex(ValueError,'settled'):check_start(sim,dict(nodes_rad=[target]))


if __name__=='__main__':unittest.main()
