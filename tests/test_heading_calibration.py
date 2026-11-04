import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'sim'))
from ir_openarm.heading_calibration import HeadingCalibration
from ir_openarm.vr_core import DualArmVR
from teleop_recording import InputRecorder
from offline_teleop import replay, load_records
CONFIG = Path(__file__).resolve().parents[1]/'sim/vr_config.json'
CALIBRATED = {'reference_mode': 'calibrated'}


def packet(n, position=(0, 1, 0), grip=False, session='quest', epoch=0):
    hand = {'position':list(position), 'quaternion':[0,0,0,1], 'grip':grip, 'trigger':0}
    return {'session':session, 'reference_epoch':epoch, 'sequence':n,
            'sample_time_s':n*.02, 'head':None,
            'controllers':{'left':copy.deepcopy(hand), 'right':hand}}


def calibrate(sim, forward):
    sim.accept(packet(0), 0)
    sim.accept({'session':'pc','action':'calibrate_start'}, .01)
    end = np.array([0.,1.,0.])+.2*forward
    sim.accept(packet(1, end), .02)
    sim.accept({'session':'pc','action':'calibrate_finish'}, .03)
    return end


class HeadingTests(unittest.TestCase):
    def test_arbitrary_yaw_forward_left_up_for_both_arms(self):
        for yaw in (0, .7, np.pi/2, np.pi, -np.pi/2):
            sim = DualArmVR(CONFIG, config_overrides=dict(CALIBRATED))
            forward = np.array([np.sin(yaw),0,-np.cos(yaw)])
            self.assertNotIn('vr', sim.allowed_actions())
            end = calibrate(sim, forward)
            self.assertEqual(sim.mode, 'hold')
            left = np.cross([0,1,0], forward)
            np.testing.assert_allclose(sim.fixed_basis@forward, [1,0,0], atol=1e-10)
            np.testing.assert_allclose(sim.fixed_basis@left, [0,1,0], atol=1e-10)
            np.testing.assert_allclose(sim.fixed_basis@[0,1,0], [0,0,1], atol=1e-10)
            sim.accept({'session':'pc','action':'vr'}, .04)
            sim.accept(packet(2,end,True), .05)
            self.assertFalse(sim.arms['right']['engaged'])  # must release first
            sim.accept(packet(3,end), .06)
            sim.accept(packet(4,end,True), .08)
            origins = {s:a['raw_target'][0].copy() for s,a in sim.arms.items()}
            sim.accept(packet(5,end+.02*forward,True), .1)
            for side in sim.arms:
                np.testing.assert_allclose(sim.arms[side]['raw_target'][0]-origins[side], [.02,0,0],atol=1e-10)

    def test_new_session_or_reference_epoch_invalidates_calibration(self):
        for session,epoch in [('new',0),('quest',1)]:
            sim=DualArmVR(CONFIG, config_overrides=dict(CALIBRATED));calibrate(sim,np.array([0,0,-1]))
            sim.accept({'session':'pc','action':'vr'}, .04)
            sim.accept(packet(3,session=session,epoch=epoch), .06)
            self.assertEqual(sim.mode,'hold')
            self.assertNotIn('vr',sim.allowed_actions())
            self.assertIsNone(sim.fixed_basis)

    def test_stale_held_missing_short_or_vertical_input_rejected(self):
        c=HeadingCalibration();c.ingest(packet(0),0)
        with self.assertRaises(ValueError):c.begin(.4)
        c.ingest(packet(1,grip=True),.02)
        with self.assertRaises(ValueError):c.begin(.03)
        c.ingest(packet(2),.04);c.begin(.05)
        c.ingest(packet(3,(0,1,-.02)),.06)
        with self.assertRaises(ValueError):c.finish(.07)
        c.ingest(packet(4,(0,1.3,-.1)),.08)
        with self.assertRaises(ValueError):c.finish(.09)
        p=packet(5);p['controllers']={};c.ingest(p,.1)
        with self.assertRaises(ValueError):c.finish(.11)
        self.assertIsNone(c.basis)

    def test_recording_preserves_calibrated_reference_for_replay(self):
        sim=DualArmVR(CONFIG, config_overrides=dict(CALIBRATED));end=calibrate(sim,np.array([1,0,0]))
        sim.accept({'session':'pc','action':'vr'}, .04)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'input.jsonl';rec=InputRecorder(path)
            rec.capture(sim,[(packet(2,end),1.),(packet(3,end,True),1.02),
                             (packet(4,end+[.01,0,0],True),1.04)],1.)
            rec.close();meta=json.loads(path.read_text().splitlines()[0])
            self.assertEqual(meta['config']['reference_mode'],'calibrated')
            trace=Path(tmp)/'trace.jsonl'
            replay(load_records(path), CONFIG, trace, duration=.15, initial_state=meta)
            rows=[json.loads(x) for x in trace.read_text().splitlines()]
            self.assertTrue(any(x['tracking']['right']['engaged'] for x in rows))
