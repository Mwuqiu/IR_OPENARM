"""No hardware IO: trajectory bounds, geometry and physical progression gates."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import mujoco
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'sim'))
from ir_openarm.tracking_probe import (STAGES,SIDES,Clearance,build_case,make_sim,measurements,
                            packet,sample,set_q,stop_reason)
from ir_openarm.commissioning.evidence import context
from ir_openarm.probe_validation import check_evidence,check_start,requirements,load_case
from ir_openarm.tracking_probe import digest,profile,probe_baseline
from tests import test_vr_hardware as hw


class ProbeTests(unittest.TestCase):
    def test_artifact_binding_rejects_changed_report(self):
        s=make_sim();case=build_case(s,'check','left','yaw')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            plan=root/'plan.json';report=root/'report.json'
            plan.write_text(json.dumps(dict(schema=1,profile=probe_baseline(),files={},cases=[case])))
            report.write_text(json.dumps({'cases':{case['id']:{'joint':{'completed':True,'torque_saturated':False}}}}))
            (root/'deployment_manifest.json').write_text(json.dumps(dict(plan_sha256=digest(plan),report_sha256=digest(report),runtime_files={})))
            with patch('ir_openarm.probe_validation.preflight',return_value={'accepted':True}):
                load_case(plan,case['id'],'joint')
            report.write_text('{}')
            with self.assertRaisesRegex(ValueError,'changed after validation'):
                load_case(plan,case['id'],'joint')

    def test_quintic_bounds_closed_path_and_large_excursion(self):
        s=make_sim()
        for stage in STAGES:
            case=build_case(s,stage,'both','yaw')
            ts=np.linspace(0,case['times_s'][-1],2001)
            qv=[sample(case,t) for t in ts]
            qs,vs=map(np.array,zip(*qv))
            np.testing.assert_allclose(qs[0],qs[-1])
            self.assertLess(np.max(np.abs(vs)),STAGES[stage]['joint_speed']+1e-6)
            acc=np.diff(vs,axis=0)/(ts[1]-ts[0])
            self.assertLess(np.max(np.abs(acc)),STAGES[stage]['accel']+1e-3)
            self.assertLess(np.max(np.abs(np.diff(acc,axis=0)/(ts[1]-ts[0]))),4.01)
            for n,side in enumerate(SIDES):
                lim=s.arms[side]['limits']
                self.assertTrue(np.all(qs[:,n]>=lim[:,0]) and np.all(qs[:,n]<=lim[:,1]))
            self.assertGreater(np.ptp(qs[:,0,0]),.3)
            for t in case['times_s']:
                _,v=sample(case,t)
                np.testing.assert_allclose(v,0,atol=1e-9)

    def test_broadphase_matches_exhaustive_geometry(self):
        s=make_sim();c=Clearance(s)
        for offset in (0,.12,-.12):
            q=np.array([a['home'] for a in s.arms.values()]);q[:,0]+=offset
            set_q(s,q)
            actual=c.minimum()
            parts=c.body_parts
            expected=min([mujoco.mj_geomDistance(s.model,s.data,i,j,.25,None) for i,j in c.unsplit_pairs]+
                         [mujoco.mj_geomDistance(parts.model,parts.data,i,j,.25,None) for i,j in parts.pairs])
            self.assertAlmostEqual(actual,expected,places=8)

    def test_cartesian_packet_reconstructs_fk_position_and_orientation(self):
        s=make_sim();q0=np.array([s.arms[k]['home'] for k in SIDES])
        s.accept(packet(s,q0,q0,0,0),0)
        s.accept(packet(s,q0,q0,1,.03),.03)
        q=q0.copy();q[0,0]+=.1
        s.accept(packet(s,q,q0,2,.06),.06)
        d=mujoco.MjData(s.model);d.qpos[:]=s.data.qpos;set_q(s,q,d)
        for side in SIDES:
            p,r=s.tcp(side,d)
            np.testing.assert_allclose(s.arms[side]['intent_target'][0],p,atol=1e-10)
            np.testing.assert_allclose(s.arms[side]['intent_target'][1],r,atol=1e-10)

    def test_start_mismatch_and_stop_thresholds(self):
        s=make_sim();c=build_case(s,'check','left','yaw');check_start(s,c)
        s.data.qpos[s.arms['left']['q'][0]]+=.03
        with self.assertRaisesRegex(ValueError,'planned start'):check_start(s,c)
        set_q(s,np.array(c['nodes_rad'][0]))
        row=measurements(s,np.array(c['nodes_rad'][0]),Clearance(s))
        self.assertIsNone(stop_reason(row))
        for key,value,reason in [('clearance_m',.014,'clearance'),('actual_joint_speed_rad_s',1.3,'overspeed'),
                                 ('joint_margin_rad',-.001,'limit')]:
            changed=dict(row);changed[key]=value
            self.assertIn(reason,stop_reason(changed))
        row['arms']['left']['joint_error_rad']=.16
        self.assertIn('tracking',stop_reason(row))
        row['arms']['left']['joint_error_rad']=float('nan')
        self.assertIn('non-finite',stop_reason(row))

    def test_no_automatic_escalation_or_simulation_as_physical_evidence(self):
        s=make_sim();case=build_case(s,'normal','both','yaw')
        req=requirements(case,'cartesian')
        self.assertEqual(len(req),4)
        with self.assertRaises(ValueError):check_evidence(case,'cartesian',[],'abc')
        with tempfile.TemporaryDirectory() as tmp:
            paths=[]
            for n,(case_id,layer) in enumerate(req):
                path=Path(tmp)/f'{n}.json';paths.append(path)
                path.write_text(json.dumps(dict(backend='hardware',case_id=case_id,layer=layer,
                    plan_sha256='abc',passed=True,disabled_confirmed=True,context=context())))
            check_evidence(case,'cartesian',paths,'abc')
            with self.assertRaises(ValueError):check_evidence(case,'cartesian',paths,'changed')
            p=json.loads(paths[0].read_text());p['context']={}
            paths[0].write_text(json.dumps(p))
            with self.assertRaises(ValueError):check_evidence(case,'cartesian',paths,'abc')
            p['context']=context();p['backend']='simulation';paths[0].write_text(json.dumps(p))
            with self.assertRaises(ValueError):check_evidence(case,'cartesian',paths,'abc')

    def test_provider_fault_runs_existing_dual_disable(self):
        helper=hw.HardwareTests();b=helper.enabled();b.sim.mode='probe'
        def fail(*args):raise RuntimeError('probe clearance trip')
        import time
        now=time.monotonic();b.last_tick=now-1/30
        b.cycle([],now,target_provider=fail)
        helper.assert_disabled(b)
        self.assertIn('probe clearance trip',b.fault)

    def test_provider_cannot_run_from_hold(self):
        helper=hw.HardwareTests();b=helper.enabled();called=[]
        import time
        now=time.monotonic();b.last_tick=now-1/30
        b.cycle([],now,target_provider=lambda *args:called.append(True))
        self.assertEqual(called,[])
        helper.assert_disabled(b)

    def test_provider_targets_still_pass_motor_velocity_guard(self):
        helper=hw.HardwareTests();b=helper.enabled();b.sim.mode='probe'
        def too_fast(*args):
            b.sim.arms['left']['velocity'][0]=.8
        import time
        now=time.monotonic();b.last_tick=now-1/30
        b.cycle([],now,target_provider=too_fast)
        # Clamp-at-limit: the target velocity saturates at the configured cap.
        self.assertTrue(b.enabled);self.assertIsNone(b.fault)
        sent=b.last_rows['left']['1']['target_velocity_rad_s']
        self.assertLessEqual(abs(sent),b.config['target_speed_rad_s']+1e-9)
