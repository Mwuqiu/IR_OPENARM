import io,math,time,contextlib,unittest
from unittest.mock import patch
import numpy as np
from tests import test_vr_hardware as vr_tests

SIDES=('left','right')

class RawReplayTests(unittest.TestCase):
    def enabled(self):
        b=vr_tests.HardwareTests().create(passive=True);b.authorize()
        with patch('ir_openarm.controller.time.sleep'):b.enable(time.monotonic())
        b.enable_time-=4;b.position_ramp-=4
        return b

    def raw(self,b):
        base={sd:np.array([b.frames[sd][i]['q_rad'] for i in range(1,8)]) for sd in SIDES}
        t=[k/60. for k in range(360)]
        out={'t':t}
        for sd in SIDES:
            rows=[]
            for tk in t:
                q=base[sd].copy()
                if sd=='right':
                    bump=.5*(1-math.cos(2*math.pi*tk/6.));q[0]+=.5*bump;q[3]+=.8*bump
                rows.append(q.tolist())
            out[sd]=rows
        return out

    def started(self):
        b=self.enabled();b.action('hold')
        for sd in SIDES:
            for i in range(1,8):b.frames[sd][i]['dq_rad_s']=0.
        b.last_recording={'raw':self.raw(b)}
        with contextlib.redirect_stdout(io.StringIO()):b.action('replay')
        return b

    def test_replay_prefers_raw_and_uses_normal_gains(self):
        b=self.started()
        self.assertTrue(b.last_action['ok'],b.last_action)
        self.assertTrue(b.route_run['raw'])
        self.assertFalse(b.route.get('strong_pd'))
        self.assertEqual(b.sim.mode,'moving_route')

    def test_follows_recorded_time_base_unsmoothed(self):
        b=self.started();run=b.route_run
        now=time.monotonic();run['start']=now-run['T_app']-3.0
        b.advance_raw_replay(now)
        t=np.array(run['t']);Q=run['Q']['right']
        want=np.array([np.interp(3.0,t,Q[:,j]) for j in range(7)])
        got=np.array(b.sim.arms['right']['command'])
        self.assertLess(np.abs(got-want).max(),1e-6)
        k=int(np.searchsorted(t,3.0,side='right')-1)
        vel=(Q[k+1]-Q[k])/(t[k+1]-t[k])
        self.assertLess(np.abs(np.array(b.sim.arms['right']['velocity'])-vel).max(),1e-6)

    def test_finishes_into_strong_hold(self):
        b=self.started();run=b.route_run
        now=time.monotonic();run['start']=now-run['T_app']-float(run['t'][-1])-1.
        with contextlib.redirect_stdout(io.StringIO()):b.advance_raw_replay(now)
        self.assertIsNone(b.route_run)
        self.assertEqual(b.sim.mode,'strong')
        self.assertIsNotNone(b.strong)

    def test_strong_flag_turns_on_full_torque_replay(self):
        b=self.enabled();b.raw_replay_strong=True;b.action('hold')
        for sd in SIDES:
            for i in range(1,8):b.frames[sd][i]['dq_rad_s']=0.
        b.last_recording={'raw':self.raw(b)}
        with contextlib.redirect_stdout(io.StringIO()):b.action('replay')
        self.assertTrue(b.last_action['ok'],b.last_action)
        self.assertTrue(b.route.get('strong_pd'))
        self.assertTrue(b.route_run['raw'])

    def test_strong_hold_keeps_replay_grip_torque_as_floor(self):
        b=self.started();run=b.route_run
        if not b.grippers:self.skipTest('no grippers in this fixture')
        b.grippers.strong={'kp':60.,'kd':2.5,'budget':3.5}
        now=time.monotonic();run['start']=now-run['T_app']-float(run['t'][-1])-1.
        with contextlib.redirect_stdout(io.StringIO()):b.advance_raw_replay(now)
        self.assertEqual(b.strong['grip_floor']['budget'],3.5)
        b.update_strong(now)
        self.assertGreaterEqual(b.grippers.strong['budget'],3.5)
        self.assertGreaterEqual(b.grippers.strong['kp'],60.)

class AutoStopRecordingTests(unittest.TestCase):
    def recording_backend(self):
        b=RawReplayTests().enabled();b.action('gravity')
        b.recording={'start':time.monotonic(),'frames':[]}
        t0=b.recording['start']
        for k in range(40):
            snap={'t':t0+k/60.}
            for sd in SIDES:snap[sd]=[b.frames[sd][i]['q_rad'] for i in range(1,8)]
            b.recording['frames'].append(snap)
        return b

    def test_auto_finish_saves_and_flags_auto(self):
        import tempfile,json,pathlib
        b=self.recording_backend();events=[]
        b.on_event=None;orig=b.event
        b.event=lambda kind,**kw:(events.append((kind,kw)),orig(kind,**kw))[1]
        with tempfile.TemporaryDirectory() as d,patch('ir_openarm.paths.config_dir',return_value=pathlib.Path(d)):
            with contextlib.redirect_stdout(io.StringIO()):msg=b._finish_recording(auto=True)
            files=list((pathlib.Path(d)/'routes').glob('replay_*.json'))
            self.assertEqual(len(files),1)
            self.assertIn('raw',json.loads(files[0].read_text()))
        self.assertIsNone(b.recording)
        self.assertIsNotNone(b.last_recording)
        self.assertIn('自动停止',msg)
        self.assertTrue([kw for k,kw in events if k=='record_stop'][-1]['auto'])

    def test_manual_finish_is_not_flagged_auto(self):
        import tempfile,pathlib
        b=self.recording_backend()
        with tempfile.TemporaryDirectory() as d,patch('ir_openarm.paths.config_dir',return_value=pathlib.Path(d)):
            with contextlib.redirect_stdout(io.StringIO()):msg=b._finish_recording()
        self.assertNotIn('自动停止',msg)

    def run_cycle(self,b,now):
        import tempfile,pathlib
        with tempfile.TemporaryDirectory() as d,patch('ir_openarm.paths.config_dir',return_value=pathlib.Path(d)):
            with contextlib.redirect_stdout(io.StringIO()):b.cycle([],now)
            return list((pathlib.Path(d)/'routes').glob('replay_*.json'))

    def test_cycle_stops_recording_after_thirty_seconds(self):
        b=self.recording_backend()
        now=b.recording['start']+b.RECORD_MAX_S+.1
        files=self.run_cycle(b,now)
        self.assertIsNone(b.recording)
        self.assertEqual(len(files),1)
        self.assertTrue(b.last_action['ok'],b.last_action)
        self.assertEqual(b.last_action['action'],'record_stop')
        self.assertIn('自动停止',b.last_action['message'])

    def test_cycle_keeps_recording_before_thirty_seconds(self):
        b=self.recording_backend()
        now=b.recording['start']+b.RECORD_MAX_S-5.
        files=self.run_cycle(b,now)
        self.assertIsNotNone(b.recording)
        self.assertEqual(files,[])

    def test_record_limit_is_thirty_seconds(self):
        self.assertEqual(type(self.recording_backend()).RECORD_MAX_S,30.)

if __name__=='__main__':
    unittest.main()
