"""Device-free diagnostic checks: bounds, isolation and no motion after rejection."""
import contextlib
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'sim'))
from ir_openarm.tracking_probe import SIDES,Clearance,make_sim,set_q,sample
from ir_openarm.friction_probe import build_plan,baseline_ready
from ir_openarm.cli.friction_probe_real import run_diagnostic


class FrictionProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sim=make_sim();cls.clear=Clearance(cls.sim);cls.plan=build_plan(cls.sim,cls.clear)

    def test_all_14_axes_have_bounded_bidirectional_excitation_and_other_axes_hold(self):
        p=self.plan;center=np.array(p['center_rad'])
        self.assertEqual(len(p['phases']),44)
        for j in range(7):
            phases=[x for x in p['phases'] if x['joint']==j+1]
            self.assertEqual([x['name'] for x in phases],['positive','positive_dwell','negative','negative_dwell','return','center_dwell'])
            for phase in phases:
                q,v=sample(p,phase['end_s']);other=[k for k in range(7) if k!=j]
                np.testing.assert_allclose(q[:,other],center[:,other],atol=1e-12)
                np.testing.assert_allclose(v,0,atol=1e-12)
            plus=sample(p,phases[0]['end_s'])[0];minus=sample(p,phases[2]['end_s'])[0]
            self.assertTrue(np.all(plus[:,j]>center[:,j]));self.assertTrue(np.all(minus[:,j]<center[:,j]))
        self.assertGreaterEqual(p['screen']['min_clearance_m'],.02)
        self.assertLessEqual(p['screen']['peak_joint_speed_rad_s'],.25)
        self.assertLessEqual(p['screen']['peak_tcp_speed_m_s'],.08)
        self.assertTrue(p['diagnostic_only'])

    def test_limits_and_true_obstacle_refuse_before_motion(self):
        sim=make_sim();sim.data.qpos[sim.arms['left']['q'][3]]=-.1
        with self.assertRaisesRegex(ValueError,'working interval'):build_plan(sim,SimpleNamespace(minimum=lambda d:.25))
        sim=make_sim()
        with self.assertRaisesRegex(ValueError,'clearance'):build_plan(sim,SimpleNamespace(minimum=lambda d:.01))

    def fake_run(self,bias=0.,moved=False,stop=False):
        sim=make_sim();center=np.array([sim.arms[s]['home'] for s in SIDES]);plus=center.copy();plus[:,0]+=.005
        plan=dict(nodes_rad=[center.tolist(),center.tolist(),center.tolist(),plus.tolist(),center.tolist()],
            times_s=[0.,.1,1.,1.3,1.6],settle_s=.1,center_rad=center.tolist(),phases=[
             dict(name='prepare',joint=None,start_s=0.,end_s=.1),dict(name='baseline',joint=None,start_s=.1,end_s=1.),
             dict(name='positive',joint=1,start_s=1.,end_s=1.3),dict(name='return',joint=1,start_s=1.3,end_s=1.6)])
        clock=[0.];events=[];records=[];calls=[]
        backend=SimpleNamespace(sim=sim,config={'requested_hz':30},fault=None,enabled=True,motion_inhibit=None,
            event=lambda kind,**kw:events.append(dict(kind=kind,**kw)))
        def cycle(packets,now,interrupt,target_provider=None):
            calls.append(now)
            if target_provider:target_provider(backend,now,1/30)
            q=np.array([sim.arms[s]['command'] for s in SIDES]);q[0,5]+=bias;set_q(sim,q)
        backend.cycle=cycle
        shutdown=SimpleNamespace(is_set=lambda:stop,wait=lambda dt:clock.__setitem__(0,clock[0]+max(dt,1/30)))
        if moved:sim.arms['left']['command'][0]+=.01
        with patch('ir_openarm.cli.friction_probe_real.time.monotonic',side_effect=lambda:clock[0]),contextlib.redirect_stdout(io.StringIO()):
            ok=run_diagnostic(backend,plan,Clearance(sim),shutdown,records.append)
        return ok,backend,plan,events,records,calls

    def test_success_keeps_exact_endpoint_and_collects_both_arms(self):
        ok,b,p,events,rows,calls=self.fake_run()
        self.assertTrue(ok);self.assertEqual(b.sim.mode,'hold');self.assertTrue(b.enabled)
        self.assertTrue(any(e['kind']=='diagnostic_complete' for e in events))
        self.assertTrue(all(set(r['arms'])==set(SIDES) for r in rows))
        for n,s in enumerate(SIDES):np.testing.assert_allclose(b.sim.arms[s]['command'],p['nodes_rad'][-1][n])

    def test_bad_baseline_holds_same_center_without_sweeping_or_disabling(self):
        ok,b,p,events,rows,calls=self.fake_run(bias=.09)
        self.assertFalse(ok);self.assertTrue(b.enabled);self.assertIsNotNone(b.motion_inhibit)
        self.assertLess(max(calls),1.1)
        for n,s in enumerate(SIDES):
            np.testing.assert_allclose(b.sim.arms[s]['command'],p['center_rad'][n]);np.testing.assert_allclose(b.sim.arms[s]['velocity'],0)

    def test_enable_movement_rejected_and_cancellation_issues_no_commands(self):
        ok,b,p,events,rows,calls=self.fake_run(moved=True)
        self.assertFalse(ok);self.assertTrue(b.enabled);self.assertFalse(calls)
        ok,b,p,events,rows,calls=self.fake_run(stop=True)
        self.assertFalse(ok);self.assertFalse(calls)

    def test_hard_guard_propagates_and_baseline_does_not_change_formal_gate(self):
        with patch('ir_openarm.cli.friction_probe_real.stop_reason',return_value='overspeed'):
            with self.assertRaisesRegex(RuntimeError,'overspeed'):self.fake_run()
        from ir_openarm.probe_validation import check_start
        sim=make_sim();center=np.array([sim.arms[s]['home'] for s in SIDES]);sim.data.qpos[sim.arms['left']['q'][5]]+=.05
        self.assertTrue(baseline_ready(sim,dict(center_rad=center.tolist())))
        with self.assertRaises(ValueError):check_start(sim,dict(nodes_rad=[center.tolist()]))

if __name__=='__main__':unittest.main()

class FrictionCliTests(unittest.TestCase):
    def run_cli(self,answer='cancel',prepare_error=False,enable_error=False):
        import tempfile
        import ir_openarm.cli.friction_probe_real as cli
        from unittest.mock import MagicMock
        temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup);root=Path(temp.name)
        (root/'config').mkdir();(root/'config/dual_arm_ports.json').write_text('{}')
        sim=make_sim();plan=dict(nodes_rad=[[sim.arms[s]['home'].tolist() for s in SIDES]],times_s=[0.,12.],settle_s=3.)
        backend=SimpleNamespace(disable_confirmed=True,fault=None,preflight=MagicMock(),read=MagicMock(),authorize=MagicMock(),
            enable=MagicMock(side_effect=RuntimeError('fake partial enable') if enable_error else None),disable=MagicMock())
        event=SimpleNamespace(wait=lambda t:False,is_set=lambda:False,set=lambda:None)
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(cli,'config_dir',lambda:root/'config'))
            stack.enter_context(patch.object(cli,'logs_dir',lambda:root/'logs'))
            for name,value in [('validate_artifact',MagicMock()),('make_sim',lambda:sim),('Clearance',MagicMock()),
                               ('build_plan',MagicMock(side_effect=ValueError('screen refused') if prepare_error else None,return_value=plan))]:
                stack.enter_context(patch.object(cli,name,value))
            stack.enter_context(patch('sys.argv',['friction_probe_real.py','--no-mirror']))
            stack.enter_context(patch('builtins.input',return_value=answer))
            stack.enter_context(patch('ir_openarm.cli.friction_probe_real.threading.Event',return_value=event))
            stack.enter_context(patch('ir_openarm.cli.friction_probe_real.threading.Thread'))
            stack.enter_context(patch('ir_openarm.ports.resolve_dual_ports',return_value={s:{'device':'FAKE'} for s in SIDES}))
            stack.enter_context(patch('ir_openarm.bus.OpenArmBus'))
            stack.enter_context(patch('ir_openarm.drag_session.GravityDragSession'))
            stack.enter_context(patch('ir_openarm.identification.settings',return_value={}))
            stack.enter_context(patch('ir_openarm.vr_hardware.DualHardwareVR',return_value=backend))
            stack.enter_context(patch('ir_openarm.mirror_process.start_mirror',return_value=None))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            code=cli.main()
        result=json.loads(next((root/'logs/friction_probe_real').glob('*/result.json')).read_text())
        return code,backend,result

    def test_cancel_never_authorizes_or_enables(self):
        code,b,r=self.run_cli()
        self.assertEqual(code,1);b.enable.assert_not_called();b.authorize.assert_not_called();b.disable.assert_not_called()
        self.assertTrue(r['cancelled'])

    def test_preflight_failure_never_enables(self):
        code,b,r=self.run_cli(prepare_error=True)
        self.assertEqual(code,2);b.enable.assert_not_called();b.authorize.assert_not_called()
        self.assertIn('screen refused',r['error'])

    def test_partial_enable_failure_always_runs_disable_and_preserves_error(self):
        code,b,r=self.run_cli(answer='',enable_error=True)
        self.assertEqual(code,2);b.authorize.assert_called_once();b.enable.assert_called_once();b.disable.assert_called_once()
        self.assertIn('fake partial enable',r['error']);self.assertFalse(r['passed'])
