import contextlib
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ir_openarm.identification import IdentificationSession, PosePreparationError, collect, settings, sweep
from ir_openarm.identification_fit import fit_runs, load_runs


class SyntheticBus:
    def __init__(self):
        self.known={}
        self.enabled=set()
        self.commands=[]
        self.disables=[]
        self.positions={1:0.,2:-.5,3:0.,4:.6,5:0.,6:0.,7:.15}
        self.fail_enable=None
        self.offline=None

    def inspect(self,i):
        self.known[i]=True
        return {'connected':True}

    def verify_model_limits(self,i):
        return [12.5,30,10]

    def read_param(self,i,param):
        return 1

    def status(self,i,timeout=None):
        if i==self.offline:
            return None
        return {'angle_rad':self.positions[i], 'state_code':int(i in self.enabled),
                'velocity_rad_s':0., 'torque_feedback_nm':0., 'feedback_monotonic_s':time.monotonic()}

    def enable(self,i):
        if i==self.fail_enable:
            raise RuntimeError('enable failed')
        self.enabled.add(i)

    def disable(self,i):
        self.enabled.discard(i)
        self.disables.append(i)

    def control_mit(self,*args,**kw):
        self.commands.append((args,kw))


def synthetic_runs():
    runs=[]
    for k,g in enumerate([-3.,-1.5,0.,1.5,3.,-2.,2.]):
        joints={str(i):{'gravity_model_nm':g if i<7 else .001,
                        'command_estimate_nm':.9*g+.12,
                        'torque_feedback_nm':1.1*g+.2,
                        'dq_rad_s':0.,'target_rad':.5,'q_rad':.5} for i in range(1,8)}
        runs.append({'path':f'pose{k}', 'meta':{'side':'left','load_note':'empty',
                    'label':f'p{k}', 'split':'train' if k<5 else 'validation','mode':'hold'},
                     'samples':[{'t_s':n*.04,'joints':joints} for n in range(40)]})
    return runs


class AcquisitionTests(unittest.TestCase):
    def test_right_initial_uses_right_model_without_left_measurements(self):
        root = Path(__file__).resolve().parents[1]
        config = settings(root/'config/identification_right_initial.json')
        bus = SyntheticBus()
        bus.positions[2] = .5  # right shoulder has the opposite allowed range
        bus.positions[7] = 0.  # left measured wrist range excluded zero
        with tempfile.TemporaryDirectory() as tmp:
            left_calibration = Path(tmp)/'joint_calibration.json'
            left_calibration.write_text(json.dumps({'joints': {'1': {'direction': -1, 'offset_rad': .2}}}))
            with patch('ir_openarm.joint_model.config_dir', return_value=Path(tmp)):
                session = IdentificationSession(bus, config)
        self.assertEqual(session.model[1].direction, 1)
        self.assertEqual(session.model[1].offset_rad, 0.)
        self.assertTrue(session.model[2].within_limits(.5))
        self.assertFalse(session.model[2].within_limits(-.5))
        self.assertTrue(session.model[7].within_limits(0.))
        session.preflight()
        self.assertEqual(bus.commands, [])
        self.assertFalse(bus.enabled)
        from ir_openarm.gravity import GravityModel
        expected = GravityModel(model_path=root/'sim/openarm_v2_dual.xml', side='right',
                                joint_prefix='openarm_right_')
        q = dict(bus.positions)
        self.assertEqual(session.gravity.torque(q), expected.torque(q))

    def test_left_limits_do_not_inherit_right_limit_sign(self):
        session=IdentificationSession(SyntheticBus(),settings())
        self.assertLess(session.ranges[2][0],-3)
        self.assertLess(session.ranges[2][1],.25)   # taught left J2 upper ~ +12.4 deg
        self.assertTrue(session.model[2].within_limits(-.5))
        self.assertFalse(session.model[2].within_limits(1.0))

    def test_read_only_preflight_sends_no_motion(self):
        bus=SyntheticBus();session=IdentificationSession(bus,settings())
        state=session.preflight()
        self.assertEqual(len(state),7)
        self.assertEqual(bus.commands,[])
        self.assertFalse(bus.enabled)

    def test_inspect_reports_all_limits_but_motion_stays_blocked(self):
        bus=SyntheticBus()
        bus.positions[5]=math.radians(367.89)
        bus.positions[4]=math.radians(.40)
        session=IdentificationSession(bus,settings())
        diagnostics=session.pose_diagnostics(session.preflight(enforce_pose=False))
        self.assertEqual(len(diagnostics),7)
        self.assertEqual(diagnostics['5']['status'],'outside_limits')
        self.assertAlmostEqual(diagnostics['5']['joint_deg'],367.89)
        self.assertIn(diagnostics['4']['status'],('ok','inside_margin'))
        with self.assertRaises(PosePreparationError):
            session.preflight()
        self.assertFalse(bus.enabled)
        self.assertEqual(bus.commands,[])

    def test_fault_validates_all_axes_before_sending_any_commands(self):
        bus=SyntheticBus();session=IdentificationSession(bus,settings())
        session.preflight();session.enable()
        frame=session.read_frame(1)
        targets={i:frame[i]['q_rad'] for i in range(1,8)}
        targets[7]=99
        with self.assertRaises(Exception):
            session.command_frame(frame,targets,dict.fromkeys(range(1,8),0.),.8)
        self.assertEqual(bus.commands,[])

    def test_trial_scales_preserve_ramp_and_per_joint_feedforward(self):
        config=settings(Path(__file__).resolve().parents[1]/'config/identification_trial_20261022.json')
        bus=SyntheticBus();session=IdentificationSession(bus,config)
        session.preflight();session.enable()
        frame=session.read_frame(1)
        target={i:frame[i]['q_rad'] for i in range(1,8)}
        zero=dict.fromkeys(range(1,8),0.)
        for ramp in (0., .5, 1.):
            rows=session.command_frame(frame,target,zero,config['gravity_scale']*ramp)
            for i in range(1,8):
                self.assertAlmostEqual(rows[str(i)]['feedforward_nm'],
                                       ramp*config['gravity_scales'][i-1]*rows[str(i)]['gravity_model_nm'])

    def test_trial_scales_reject_invalid_axis_values(self):
        for scales in ([.8]*6, [.8]*6+[float('nan')], [.8]*6+[2.]):
            config=settings();config['gravity_scales']=scales
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)/'invalid.json';path.write_text(json.dumps(config))
                with self.assertRaisesRegex(ValueError,'gravity_scales'):
                    settings(path)

    def test_partial_enable_cleanup_disables_every_joint(self):
        bus=SyntheticBus();bus.fail_enable=3
        session=IdentificationSession(bus,settings())
        with tempfile.TemporaryDirectory() as tmp, patch('builtins.input',return_value=''),contextlib.redirect_stdout(io.StringIO()):
            path=Path(tmp)/'run.jsonl'
            with self.assertRaises(RuntimeError):
                collect(session,path,'hold','pose','train','empty')
            end=json.loads(path.read_text().splitlines()[-1])
            self.assertFalse(end['complete'])
            self.assertTrue(end['disabled_confirmed'])
            self.assertEqual(set(bus.disables),set(range(1,8)))
            self.assertFalse(bus.enabled)

    def test_cancel_does_not_enable_or_move(self):
        bus=SyntheticBus();session=IdentificationSession(bus,settings())
        with tempfile.TemporaryDirectory() as tmp,patch('builtins.input',return_value='cancel'),contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(RuntimeError):
                collect(session,Path(tmp)/'run.jsonl','hold','pose','train','empty')
        self.assertFalse(bus.enabled)
        self.assertEqual(bus.commands,[])

    def test_sweep_roundtrip_and_velocity(self):
        for t in (0,12,24):
            q,dq=sweep(t,math.radians(3),12)
            self.assertAlmostEqual(q,0)
            self.assertAlmostEqual(dq,0)
        self.assertAlmostEqual(sweep(6,math.radians(3),12)[0],math.radians(3))

    def test_completed_hold_records_commands_and_confirms_disable(self):
        bus=SyntheticBus();config=settings()
        original_status = bus.status
        def status(i, timeout=None):
            row = original_status(i, timeout)
            if bus.disables and i == 2:
                row['velocity_rad_s'] = .8
            return row
        bus.status = status
        config.update(ramp_s=.001,settle_s=.001,record_s=.10)
        session=IdentificationSession(bus,config)
        support_prompt = threading.Event()
        calls = []
        def confirm():
            if not calls:
                calls.append(True)
                bus.positions[4] += math.radians(5)
            else:
                if not support_prompt.wait(2):
                    raise EOFError()
            return ''
        original_print = print
        def show(*args, **kwargs):
            if args and '采集完成，继续使能保持' in str(args[0]):
                self.assertEqual(bus.enabled, set(range(1,8)))
                self.assertEqual(bus.disables, [])
                support_prompt.set()
            original_print(*args, **kwargs)
        real_sleep = time.sleep
        def sleep(seconds):
            if seconds < 1:
                real_sleep(seconds)
        with tempfile.TemporaryDirectory() as tmp,patch('builtins.input',side_effect=confirm),patch('builtins.print',side_effect=show),patch('ir_openarm.identification.time.sleep',side_effect=sleep),contextlib.redirect_stdout(io.StringIO()):
            path=Path(tmp)/'hold.jsonl'
            collect(session,path,'hold','pose01','train','empty')
            rows=[json.loads(line) for line in path.read_text().splitlines()]
            self.assertTrue(support_prompt.is_set())
            self.assertTrue(rows[-1]['complete'])
            self.assertTrue(rows[-1]['disabled_confirmed'])
            self.assertEqual(len(rows[-1]['disable_warnings']), 1)
            self.assertEqual(rows[-1]['disabled_feedback']['2']['state_code'], 0)
            self.assertTrue(rows[0]['target_captured_after_confirmation'])
            self.assertAlmostEqual(rows[0]['start_rad']['4'],bus.positions[4])
            self.assertAlmostEqual(rows[0]['preconfirmation_rad']['4'],.6)
            self.assertTrue(all(abs(args[3]-bus.positions[4]) < 1e-9
                                for args, kw in bus.commands if args[0] == 4))
            self.assertTrue(any(r.get('phase')=='record' for r in rows))
            self.assertGreater(len(bus.commands),7)
            self.assertEqual(set(bus.disables),set(range(1,8)))

    def test_recapture_rechecks_pose_and_sweep_endpoint_before_enable(self):
        for mode, position in [('hold', math.radians(-15)), ('sweep', math.radians(150))]:   # outside the re-taught J4 range
            with self.subTest(mode=mode):
                bus=SyntheticBus();session=IdentificationSession(bus,settings())
                def confirm():
                    bus.positions[4]=position
                    return ''
                with tempfile.TemporaryDirectory() as tmp,patch('builtins.input',side_effect=confirm),patch('ir_openarm.identification.time.sleep'),contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaises(RuntimeError):
                        collect(session,Path(tmp)/'run.jsonl',mode,'pose','train','empty')
                self.assertFalse(bus.enabled)
                self.assertEqual(bus.commands,[])
                self.assertEqual(bus.disables,[])

    def test_stale_feedback_rejected(self):
        bus=SyntheticBus();session=IdentificationSession(bus,settings())
        old=bus.status
        def stale(i,timeout=None):
            row=old(i,timeout);row['feedback_monotonic_s']-=1;return row
        bus.status=stale
        with self.assertRaises(RuntimeError):
            session.preflight()

    def test_disable_confirmation_distinguishes_velocity_from_enabled_state(self):
        bus=SyntheticBus();session=IdentificationSession(bus,settings())
        old=bus.status
        def moving(i, timeout=None):
            row=old(i,timeout)
            row['velocity_rad_s']=.8 if i==2 else 0.
            return row
        bus.status=moving
        with self.assertRaisesRegex(RuntimeError, 'actual velocity exceeded'):
            session.read_frame(expected_state=0)
        state=session.read_frame(expected_state=0,check_velocity=False)
        self.assertEqual(len(state),7)
        self.assertEqual(state[2]['dq_rad_s'],.8)
        bus.enabled.add(7)
        with self.assertRaisesRegex(RuntimeError, 'state=1, expected=0'):
            session.read_frame(expected_state=0,check_velocity=False)
        bus.enabled.clear()
        def stale(i,timeout=None):
            row=moving(i,timeout);row['feedback_monotonic_s']-=1;return row
        bus.status=stale
        with self.assertRaisesRegex(RuntimeError, 'feedback age exceeded'):
            session.read_frame(expected_state=0,check_velocity=False)


class FitTests(unittest.TestCase):
    def test_recovers_scale_bias_with_heldout_poses_and_rejects_zero_excitation(self):
        report=fit_runs(synthetic_runs())
        self.assertEqual(report['source'],'command_estimate_nm')
        self.assertAlmostEqual(report['gravity']['1']['scale'],.9)
        self.assertAlmostEqual(report['gravity']['1']['bias_nm'],.12)
        self.assertLess(report['gravity']['1']['validation_rmse_nm'],1e-10)
        self.assertEqual(report['gravity']['7']['status'],'gravity_excitation_too_small')
        self.assertFalse(report['automatically_applied'])

    def test_feedback_torque_used_only_with_explicit_verified_flag(self):
        report=fit_runs(synthetic_runs(),torque_verified=True)
        self.assertAlmostEqual(report['gravity']['1']['scale'],1.1)

    def test_no_validation_no_candidate(self):
        report=fit_runs(synthetic_runs()[:5])
        self.assertEqual(report['gravity']['1']['status'],'insufficient_data')

    def test_friction_recovers_bidirectional_residual_on_independent_sweeps(self):
        runs=synthetic_runs()
        for split in ('train','validation'):
            samples=[]
            for k in range(240):
                speed=.02*np.sin(k*.02)+.035
                if k>=120:
                    speed=-speed
                row={'dq_rad_s':float(speed),'gravity_model_nm':1.,
                     'command_estimate_nm':.9+.12+.25*np.sign(speed)+1.5*speed}
                samples.append({'t_s':float(k),'joints':{'4':row}})
            runs.append({'path':split,'meta':{'mode':'sweep','axis':4,'split':split,'label':split},'samples':samples})
        result=fit_runs(runs)['friction']['4']
        self.assertEqual(result['status'],'offline_candidate')
        self.assertAlmostEqual(result['coulomb_nm'],.25)
        self.assertAlmostEqual(result['viscous_nm_s_rad'],1.5)

    def test_incomplete_run_not_used_and_payload_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths=[]
            for i,load in enumerate(('empty','loaded')):
                path=Path(tmp)/f'{i}.jsonl';paths.append(path)
                meta={'kind':'meta','side':'left','load_note':load,'files':{},'joint_mapping':{}}
                path.write_text('\n'.join(json.dumps(x) for x in [meta,{'kind':'sample','phase':'record'},{'kind':'end','complete':True}]))
            with self.assertRaises(ValueError):
                load_runs(paths)
            path=Path(tmp)/'aborted.jsonl'
            path.write_text('\n'.join(json.dumps(x) for x in [{'kind':'meta'},{'kind':'end','complete':False}]))
            self.assertEqual(len(load_runs([paths[0],path])),1)


if __name__=='__main__':
    unittest.main()
