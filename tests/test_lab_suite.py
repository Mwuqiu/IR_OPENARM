"""Offline lab suite tests: metrology, evidence integrity, observation and native auth."""
import base64
import copy
import hashlib
import hmac
import json
from pathlib import Path
import socket
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'sim'))
from ir_openarm.commissioning import evidence
from ir_openarm.commissioning.metrology import pivot_fit,zero_check,tcp_accuracy
from ir_openarm.commissioning.runtime import hold_metrics
from ir_openarm.commissioning.observer import analyze,stationary_pose
from secure_native import Authenticator,SecureNativeReceiver,encode,credential
from native_input import QuestAdapter
from ir_openarm.real_cameras import validate as camera_config
from ir_openarm.vr_core import rotation_step
from tests.test_teleop_offline import native


class MetrologyTests(unittest.TestCase):
    def test_pivot_recovers_known_offset_and_uses_holdout(self):
        rng=np.random.default_rng(8);tcp=np.array([.03,-.02,.12]);pivot=np.array([.4,0,.3]);samples=[]
        for _ in range(16):
            r=rotation_step(rng.normal(size=3),rng.uniform(-1.2,1.2));p=pivot-r@tcp
            samples.append(dict(flange_rotation=r.tolist(),flange_position_m=p.tolist(),stationary=True))
        result=pivot_fit(samples)
        self.assertTrue(result['passed']);self.assertFalse(result['orientation_calibrated'])
        self.assertFalse(result['calibrated'])
        np.testing.assert_allclose(result['position_m'],tcp,atol=1e-10)
        damaged=copy.deepcopy(samples);damaged[0]['flange_position_m'][0]+=.02
        self.assertFalse(pivot_fit(damaged)['passed'])

    def test_pivot_rejects_degenerate_and_moving_samples(self):
        sample=dict(flange_rotation=np.eye(3).tolist(),flange_position_m=[0,0,0],stationary=True)
        with self.assertRaisesRegex(ValueError,'constrain'):pivot_fit([sample]*12)
        sample['stationary']=False
        with self.assertRaisesRegex(ValueError,'stationary'):pivot_fit([sample]*12)

    def test_zero_direction_and_offset_are_not_silently_applied(self):
        rows=[]
        for x in (-.2,0,.2):
            measured=np.full(7,x);encoded=measured.copy();encoded[1]=-encoded[1];encoded[3]-=.04
            rows.append(dict(encoder_joint_rad=encoded.tolist(),measured_joint_rad=measured.tolist(),
                             independent_measurement=True,measurement_method='external angle fixture'))
        r=zero_check(rows);self.assertFalse(r['passed'])
        self.assertEqual(r['joints'][1]['proposed_direction_multiplier'],-1)
        self.assertAlmostEqual(r['joints'][3]['proposed_offset_rad'],.04)
        self.assertTrue(r['joints'][0]['passed'])

    def test_external_tcp_requires_coverage_and_independent_frame(self):
        rows=[dict(fk_tcp_m=[i*.02,(i%2)*.05,0],measured_tcp_m=[i*.02+.002,(i%2)*.05,0],
                   coordinate_frame='robot_base',independent_measurement=True) for i in range(6)]
        self.assertTrue(tcp_accuracy(rows)['passed'])
        rows[1]['measured_tcp_m'][2]=.05;self.assertFalse(tcp_accuracy(rows)['passed'])
        rows[1]['coordinate_frame']='camera'
        with self.assertRaises(ValueError):tcp_accuracy(rows)


class EvidenceTests(unittest.TestCase):
    def test_synthetic_and_wrong_step_do_not_complete_physical_ledger(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=evidence.initialize(Path(tmp)/'session');p=Path(tmp)/'result.json'
            row=dict(backend='synthetic',acceptance_step='static_hold',passed=True,context=evidence.context())
            p.write_text(json.dumps(row))
            with self.assertRaises(ValueError):evidence.record(root,'static_hold',p)
            row['backend']='hardware';p.write_text(json.dumps(row))
            evidence.record(root,'static_hold',p)
            self.assertEqual(evidence.status(root)['steps']['static_hold']['status'],'passed')
            self.assertFalse(evidence.status(root)['complete'])
            with self.assertRaises(ValueError):evidence.record(root,'real_cameras',p)
            p.write_text('{}')
            self.assertEqual(evidence.status(root)['steps']['static_hold']['status'],'evidence_changed')
            self.assertTrue(evidence.export_html(root).exists())

    def test_configuration_change_rejects_old_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=evidence.initialize(Path(tmp)/'session');p=Path(tmp)/'r.json'
            p.write_text(json.dumps(dict(backend='hardware',acceptance_step='static_hold',passed=True,context={})))
            with self.assertRaisesRegex(ValueError,'configuration changed'):evidence.record(root,'static_hold',p)


class NativeTests(unittest.TestCase):
    key='ab'*32;nonce='cd'*16
    def test_signature_replay_and_boot_nonce(self):
        a=Authenticator(self.key,self.nonce);peer=('127.0.0.1',123)
        packet=encode(self.key,self.nonce,'client',1,native())
        kind,p=a.accept(packet,peer,1.);self.assertEqual(kind,'packet');self.assertEqual(p['source'],'native')
        self.assertEqual(a.accept(packet,peer,1.1)[0],'ignored')
        self.assertEqual(Authenticator(self.key,'ee'*16).accept(packet,peer,1)[0],'ignored')
        changed=json.loads(packet);changed['sequence']=2
        self.assertEqual(a.accept(json.dumps(changed).encode(),peer,2)[0],'ignored')
        self.assertEqual(a.last_sequence,1)

    def test_native_client_mac_contract_is_explicit(self):
        data=json.loads(encode(self.key,self.nonce,'abc',17,native()))
        signed='\n'.join([self.nonce,'abc','17',data['payload']]).encode('utf8')
        self.assertEqual(data['mac'],hmac.new(bytes.fromhex(self.key),signed,hashlib.sha256).hexdigest())
        self.assertEqual(json.loads(base64.b64decode(data['payload']))['v'],0)

    def test_bad_authenticated_payload_releases_and_other_peer_cannot_take_over(self):
        a=Authenticator(self.key,self.nonce);peer=('127.0.0.1',1)
        self.assertEqual(a.accept(encode(self.key,self.nonce,'a',1,native()),peer,1)[0],'packet')
        bad=native(2);bad['lc']['x']=None
        self.assertEqual(a.accept(encode(self.key,self.nonce,'a',2,bad),peer,2)[0],'loss')
        self.assertEqual(a.accept(encode(self.key,self.nonce,'b',3,native(3)),('127.0.0.1',2),3)[0],'ignored')

    def test_boolean_tracking_flag_is_not_valid(self):
        p=native();p['vl']=False
        self.assertNotIn('left',QuestAdapter().convert(p,1)['controllers'])

    def test_loopback_native_transport_has_fresh_boot_and_private_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            key=credential(Path(tmp)/'key.json',create=True)
            self.assertEqual((Path(tmp)/'key.json').stat().st_mode&0o777,0o600)
            r=SecureNativeReceiver(key,port=0);sender=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
            try:
                sender.sendto(encode(key,r.nonce,'client',1,native()),r.address)
                import select
                self.assertTrue(select.select([r.socket],[],[],1)[0])
                frames=r.drain();self.assertEqual(len(frames),1)
                self.assertTrue(r.status()['connected'])
                self.assertTrue(all(r.status()['tracking_valid'].values()))
            finally:sender.close();r.close()


class HoldAndObserverTests(unittest.TestCase):
    def telemetry(self,enabled=True):
        return dict(control=dict(backend='hardware',mode='vr',enabled=enabled,disabled_confirmed=not enabled,fault=None),
                    left={'engaged':True},right={'engaged':False},server_monotonic_s=100.,
                    metrology={s:dict(feedback_monotonic_s=99.99,dq_rad_s=[0.]*7,q_rad=[0.]*7,
                        flange_position_m=[.1,0,.3],flange_rotation=np.eye(3).tolist()) for s in ('left','right')},
                    configuration_context=evidence.context())

    def test_release_needs_baseline_and_operator_witness(self):
        rows=[]
        for n in range(200):
            s=self.telemetry();s['server_monotonic_s']=100+n*.05
            for a in s['metrology'].values():a['feedback_monotonic_s']=100+n*.05-.01
            if n>=100:s['left']['engaged']=False
            rows.append(dict(time_s=n*.05,status=s))
        self.assertTrue(analyze(rows,'vr_release',True)['passed'])
        self.assertFalse(analyze(rows,'vr_release',False)['passed'])
        rows[-1]['status']['metrology']['left']['feedback_monotonic_s']=90
        self.assertFalse(analyze(rows,'vr_release',True)['passed'])

    def test_pivot_capture_rejects_repeated_feedback(self):
        rows=[dict(time_s=n*.05,status=self.telemetry()) for n in range(30)]
        with self.assertRaisesRegex(ValueError,'repeated'):stationary_pose(rows,'left')
        for n,r in enumerate(rows):
            r['status']['metrology']['left']['feedback_monotonic_s']=100+n*.05
            r['status']['server_monotonic_s']=100+n*.05+.01
        self.assertTrue(stationary_pose(rows,'left')['stationary'])

    def test_hold_metrics_reject_drift_and_short_tests(self):
        rows=[dict(time_s=n*.05,targets={s:[0.]*7 for s in ('left','right')},
              arms={s:dict(q_rad=[0.]*7,dq_rad_s=[0.]*7,tcp_position_m=[0,0,.3]) for s in ('left','right')}) for n in range(220)]
        self.assertTrue(hold_metrics(rows)['passed'])
        self.assertFalse(hold_metrics(rows[:30])['passed'])
        rows[-1]['arms']['left']['tcp_position_m'][0]=.02
        self.assertFalse(hold_metrics(rows)['passed'])

    def test_hardware_cameras_cannot_use_synthetic_or_duplicate_sources(self):
        c=dict(cameras={s:dict(kind='testsrc',source=s) for s in ('chest','left_wrist','right_wrist')})
        with self.assertRaises(ValueError):camera_config(c)
        camera_config(c,True)
        for r in c['cameras'].values():r.update(kind='v4l2',source='/dev/video0')
        with self.assertRaisesRegex(ValueError,'distinct'):camera_config(c)

class AdditionalMetrologyTests(unittest.TestCase):
    def test_orientation_recovers_frame_and_rejects_inconsistent_measurement(self):
        from ir_openarm.commissioning.metrology import tool_orientation
        rng=np.random.default_rng(17);offset=rotation_step([1,2,3],.7);rows=[]
        for _ in range(12):
            r=rotation_step(rng.normal(size=3),rng.uniform(-1,1))
            rows.append(dict(flange_rotation=r.tolist(),measured_tool_rotation=(r@offset).tolist(),
                             coordinate_frame='robot_base',independent_measurement=True))
        result=tool_orientation(rows);self.assertTrue(result['passed'])
        np.testing.assert_allclose(result['rotation'],offset,atol=1e-10)
        rows[2]['measured_tool_rotation']=np.eye(3).tolist()
        self.assertFalse(tool_orientation(rows)['passed'])
        with self.assertRaisesRegex(ValueError,'diversity'):tool_orientation([rows[0]]*6)

    def test_external_registration_holdout_and_degeneracy(self):
        from ir_openarm.commissioning.metrology import frame_registration
        rng=np.random.default_rng(19);rot=rotation_step([2,1,3],.4);shift=np.array([.2,-.1,.5]);rows=[]
        for p in rng.uniform(-.3,.3,(12,3)):
            rows.append(dict(external_point_m=p.tolist(),robot_base_point_m=(rot@p+shift).tolist(),independent_measurement=True))
        result=frame_registration(rows);self.assertTrue(result['passed'])
        np.testing.assert_allclose(result['rotation'],rot,atol=1e-10)
        np.testing.assert_allclose(result['translation_m'],shift,atol=1e-10)
        rows[0]['robot_base_point_m'][0]+=.02
        self.assertFalse(frame_registration(rows)['passed'])
        with self.assertRaises(ValueError):frame_registration([rows[0]]*8)

    def test_install_rejects_stale_context_tool_mismatch_and_bad_quaternion(self):
        import ir_openarm.cli.lab_check as lab_check
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'sim').mkdir()
            for name in ('vr_config.json','vr_neck_config.json'):(root/'sim'/name).write_text('{}')
            args=['lab_check','install-tcp'];docs={}
            for side in ('left','right'):
                pivot=dict(backend='hardware',side=side,kind='tcp_pivot',passed=True,context=evidence.context(),tool_id=side+'-probe',position_m=[0,0,.1])
                orientation=dict(pivot,kind='tcp_orientation',rotation=np.eye(3).tolist(),quaternion_xyzw=[0,0,0,1])
                for kind,doc in [('pivot',pivot),('orientation',orientation)]:
                    path=root/(side+'-'+kind+'.json');path.write_text(json.dumps(doc));docs[side,kind]=(path,doc)
                    args+=['--'+side+('-orientation' if kind=='orientation' else ''),str(path)]
            for field,value,pattern in [('context',{},'physical'),('tool_id','other','different tools'),('quaternion_xyzw',[1,0,0,0],'mismatch')]:
                path,original=docs['left','orientation'];doc=dict(original);doc[field]=value;path.write_text(json.dumps(doc))
                with patch.object(lab_check,'_sim_dir',lambda:root/'sim'),patch.object(sys,'argv',args):
                    with self.assertRaisesRegex(ValueError,pattern):lab_check.main()
                self.assertEqual((root/'sim/vr_config.json').read_text(),'{}')
                path.write_text(json.dumps(original))
            with patch.object(lab_check,'_sim_dir',lambda:root/'sim'),patch.object(sys,'argv',args):lab_check.main()
            config=json.loads((root/'sim/vr_config.json').read_text())
            self.assertTrue(config['tcp_frames']['left']['calibrated'])


class HardwareRoutingTests(unittest.TestCase):
    def helper(self):
        from tests.test_vr_hardware import HardwareTests
        return HardwareTests()

    def test_native_filters_browser_pose_but_keeps_local_panel_stop(self):
        from ir_openarm.commissioning.routing import route
        p=route([(None,1),({'session':'browser','controllers':{}},2),({'session':'browser','action':'disable'},3)],
                [({'session':'native','controllers':{}},2.5)],'vr',True,4)
        self.assertEqual([x[0]['session'] for x in p],['native','browser'])
        h=self.helper();b=h.enabled();h.cycle(b,[x[0] for x in p]);h.assert_disabled(b)

    def test_camera_loss_barrier_holds_before_write_and_does_not_auto_resume(self):
        from ir_openarm.commissioning.routing import route
        from tests.test_vr_sim import packet
        h=self.helper();b=h.enabled();b.action('vr');h.cycle(b,[packet(False)]);h.cycle(b,[packet(True)])
        self.assertTrue(b.sim.arms['left']['engaged'])
        now=time.monotonic();packets=route([(packet(True),now)],None,'vr',False,now)
        h.cycle(b,[p for p,t in packets]);self.assertEqual(b.sim.mode,'hold')
        self.assertTrue(b.enabled);self.assertFalse(any(a['engaged'] for a in b.sim.arms.values()))
        h.cycle(b,[p for p,t in route([(packet(True),now)],None,'hold',True,now)])
        self.assertEqual(b.sim.mode,'hold');b.disable('test cleanup')

    def test_camera_loss_blocks_vr_request_in_same_cycle(self):
        from ir_openarm.commissioning.routing import route
        h=self.helper();b=h.enabled();now=time.monotonic()
        rows=route([({'session':'browser','action':'vr'},now)],None,'hold',False,now)
        h.cycle(b,[p for p,t in rows]);self.assertEqual(b.sim.mode,'hold');b.disable('test cleanup')

    def test_hold_cancellation_and_partial_enable_cleanup(self):
        from ir_openarm.cli.hold_check import run_hold
        class Stop:
            def __init__(self,cancel=False):self.cancel=cancel
            def wait(self,seconds):return self.cancel
            def is_set(self):return self.cancel
        h=self.helper();b=h.create()
        result=run_hold(b,10,Stop(True),lambda r:None)
        self.assertFalse(result['enable_attempted']);self.assertFalse(result['passed'])
        self.assertTrue(all(not s.bus.commands and not s.bus.enabled for s in b.sessions.values()))
        b=h.create();b.sessions['right'].bus.fail_enable=4
        with patch('ir_openarm.controller.time.sleep'):
            result=run_hold(b,10,Stop(),lambda r:None)
        self.assertFalse(result['passed']);self.assertTrue(result['disabled_confirmed']);h.assert_disabled(b)

    def test_hold_cycle_fault_disables_both(self):
        from ir_openarm.cli.hold_check import run_hold
        class Stop:
            def wait(self,seconds):return False
            def is_set(self):return False
        h=self.helper();b=h.create()
        with patch('ir_openarm.controller.time.sleep'),patch.object(b,'cycle',side_effect=RuntimeError('feedback lost')):
            result=run_hold(b,10,Stop(),lambda r:None)
        self.assertFalse(result['passed']);self.assertIn('feedback lost',result['error']);h.assert_disabled(b)

class TransportIntegrationTests(unittest.TestCase):
    def test_tls_observer_and_physical_camera_auth_and_expiry(self):
        import asyncio,ssl,threading,urllib.request,urllib.error
        from ir_openarm.vr_server import BrowserBridge
        from ir_openarm.commissioning.observer import capture
        from ir_openarm.commissioning.runtime import metrology
        from tests.test_vr_hardware import HardwareTests
        b=HardwareTests().create()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
            bridge=BrowserBridge('127.0.0.1',port,root,hardware=True,pairing_token='lab-observer-test')
            def publish():
                b.read(0);row=b.status();row.update(metrology=metrology(b),server_monotonic_s=time.monotonic(),configuration_context=evidence.context());bridge.status(row)
            publish();bridge.start();stop=threading.Event()
            def run():
                while not stop.wait(.02):publish()
            thread=threading.Thread(target=run);thread.start()
            token=root/'pair';token.write_text('lab-observer-test')
            try:
                rows=asyncio.run(capture(1.2,'127.0.0.1',port,root/'cert.pem',token,event_after=2))
                self.assertGreaterEqual(len(rows),20);self.assertIsNone(bridge.owner)
                self.assertTrue(stationary_pose(rows,'left')['stationary'])
                # The observer never sends any hardware enable/control command.
                self.assertTrue(all(not s.bus.enabled and not s.bus.commands for s in b.sessions.values()))
                ctx=ssl.create_default_context(cafile=str(root/'cert.pem'))
                opener=urllib.request.build_opener(urllib.request.ProxyHandler({}),urllib.request.HTTPSHandler(context=ctx))
                url=f'https://127.0.0.1:{port}/cameras/chest.jpg'
                with bridge.lock:bridge.camera_frames={'chest':b'jpeg-test'};bridge.camera_timestamps={'chest':time.monotonic()}
                with self.assertRaises(urllib.error.HTTPError) as e:opener.open(url)
                self.assertEqual(e.exception.code,403)
                with opener.open(url+'?pair=lab-observer-test') as response:
                    self.assertEqual(response.read(),b'jpeg-test');self.assertGreaterEqual(float(response.headers['X-Frame-Age-Ms']),0)
                with bridge.lock:bridge.camera_timestamps['chest']-=1
                with self.assertRaises(urllib.error.HTTPError) as e:opener.open(url+'?pair=lab-observer-test')
                self.assertEqual(e.exception.code,503)
            finally:stop.set();thread.join(2);bridge.close()

    def test_frozen_feedback_and_native_reconnect_fail_closed(self):
        helper=HoldAndObserverTests();rows=[]
        for n in range(200):
            s=helper.telemetry();s['left']['engaged']=False;s['control']['mode']='hold'
            s['native']={'connected':n>=100};s['input_owner_connected']=False
            s['server_monotonic_s']=100+n*.05
            for a in s['metrology'].values():a['feedback_monotonic_s']=100+n*.05-.01
            rows.append(dict(time_s=n*.05,status=s))
        self.assertTrue(analyze(rows,'vr_reconnect',True)['passed'])
        for row in rows:
            row['status']['server_monotonic_s']=100
            for a in row['status']['metrology'].values():a['feedback_monotonic_s']=99.99
        self.assertFalse(analyze(rows,'vr_reconnect',True)['passed'])

    def test_incomplete_measurement_template_cannot_pass(self):
        from ir_openarm.commissioning.templates import template
        t=template('zero-check','left','empty-fixture')
        with self.assertRaises(ValueError):zero_check(t['samples'])

    def test_single_arm_result_cannot_complete_dual_trajectory_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=evidence.initialize(Path(tmp)/'session');p=Path(tmp)/'r.json'
            p.write_text(json.dumps(dict(backend='hardware',acceptance_step='joint_trajectory',side='left',
                                        passed=True,disabled_confirmed=True,context=evidence.context())))
            with self.assertRaisesRegex(ValueError,'dual-arm'):evidence.record(root,'joint_trajectory',p)

class NativeShapeTests(unittest.TestCase):
    def test_authenticated_corrupt_pose_clears_transport_freshness(self):
        key='12'*32;nonce='34'*16;peer=('127.0.0.1',7)
        for mutate in (lambda p:p['lc'].update(qw=0),lambda p:p.update(reference_epoch=True)):
            a=Authenticator(key,nonce)
            self.assertEqual(a.accept(encode(key,nonce,'test',1,native(1)),peer,1)[0],'packet')
            p=native(2);mutate(p)
            self.assertEqual(a.accept(encode(key,nonce,'test',2,p),peer,2)[0],'loss')
            self.assertIsNone(a.last_arrival);self.assertFalse(any(a.valid_hands.values()))

class StaticHoldLifecycleTests(unittest.TestCase):
    def test_completed_hold_stays_enabled_until_local_stop_then_confirms_disable(self):
        from ir_openarm.cli.hold_check import run_hold
        from types import SimpleNamespace
        class Stop:
            now=100.;ended=False
            def wait(self,seconds):
                self.now+=seconds;self.ended=self.now>=118
                return self.ended
            def is_set(self):return self.ended
        stop=Stop();events=[]
        b=SimpleNamespace(config={'requested_hz':30.,'ramp_s':3.},enabled=False,disable_confirmed=False,fault=None,
                          sim=SimpleNamespace(arms={s:{'command':np.zeros(7)} for s in ('left','right')}))
        b.authorize=lambda:events.append('authorize')
        def enable(now,interrupt):b.enabled=True;b.enable_time=now;events.append('enable');return True
        def disable(reason):b.enabled=False;b.disable_confirmed=True;events.append('disable')
        b.enable=enable;b.disable=disable;b.cycle=lambda *a:None
        frames={s:dict(q_rad=[0.]*7,dq_rad_s=[0.]*7,tcp_position_m=[0,0,.3]) for s in ('left','right')}
        rows=[]
        with patch('ir_openarm.cli.hold_check.time.monotonic',side_effect=lambda:stop.now),patch('ir_openarm.cli.hold_check.metrology',return_value=frames):
            result=run_hold(b,10,stop,rows.append)
        self.assertTrue(result['passed']);self.assertTrue(result['disabled_confirmed'])
        self.assertGreaterEqual(result['duration_s'],10);self.assertGreaterEqual(len(rows),300)
        self.assertEqual(events,['authorize','enable','disable'])

class LabCliResultTests(unittest.TestCase):
    def test_failed_measurements_have_nonzero_exit_and_preserve_synthetic_provenance(self):
        import ir_openarm.cli.lab_check as lab_check
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);rows=[]
            for x in (-.2,0,.2):
                rows.append(dict(encoder_joint_rad=[x]*7,measured_joint_rad=[x+.1]*7,
                                 independent_measurement=True,measurement_method='synthetic unit fixture'))
            source=root/'input.json';output=root/'output.json'
            source.write_text(json.dumps(dict(backend='synthetic',side='left',samples=rows)))
            args=['lab_check','zero-check','--side','left','--input',str(source),'--out',str(output)]
            with patch.object(sys,'argv',args):self.assertEqual(lab_check.main(),2)
            result=json.loads(output.read_text());self.assertFalse(result['passed']);self.assertEqual(result['backend'],'synthetic')
