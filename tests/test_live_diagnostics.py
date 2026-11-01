import json
from pathlib import Path
import sys,tempfile,unittest
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'sim'))
from live_diagnostics import LiveDiagnostics

class LiveTests(unittest.TestCase):
    def test_flight_log_preserves_pre_trigger_and_post_trigger_cycles(self):
        def status(t,speed=0,warnings=None):
            return {'plant':{'data_time_s':t,'warning_counts':warnings or [0]*7,
                'arms':{'left':{'actual_dq_rad_s':[speed]}}}}
        with tempfile.TemporaryDirectory() as tmp:
            d=LiveDiagnostics(Path(tmp)/'trace.jsonl')
            try:
                for i in range(10):d.write(status(i/60),i/60)
                self.assertFalse(d.flight_path.exists())
                d.write(status(10/60,3),10/60)
                d.write(status(11/60),11/60)
                rows=[json.loads(x) for x in d.flight_path.read_text().splitlines()]
                self.assertEqual(len(rows),12)
                self.assertEqual(rows[0]['plant']['data_time_s'],0)
                self.assertIn('actual_joint_speed_above_2_rad_s',rows[10]['trigger_reasons'])
                d.record_flight(status(.001,warnings=[0,0,0,0,1,0,0]),.2,'step_failed')
                last=json.loads(d.flight_path.read_text().splitlines()[-1])
                self.assertIn('physics_time_regression',last['trigger_reasons'])
                self.assertIn('physics_warning_changed',last['trigger_reasons'])
                self.assertIn('step_failed',last['trigger_reasons'])
            finally:d.close()

    def test_rate_does_not_count_status_and_stale_hands_not_valid(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=LiveDiagnostics(Path(tmp)/'trace.jsonl')
            try:
                d.capture([({'action':'status'},0)])
                for n in range(61):d.capture([({'session':'a','sample_time_s':n/60,'controllers':{'left':{}}},n/60)])
                s=d.snapshot(1,SimpleNamespace(latency=.012,remote_address=('192.0.2.2',123)))
                self.assertAlmostEqual(s['pose_rate_hz'],60);self.assertAlmostEqual(s['websocket_rtt_ms'],12)
                self.assertTrue(s['tracking_present']['left']);self.assertFalse(s['tracking_present']['right'])
                self.assertFalse(d.snapshot(1.4,None)['tracking_present']['left'])
                d.capture([(None,1.5)]);self.assertEqual(d.snapshot(1.5,None)['disconnect_events'],1)
                d.write({'network':s},1)
                self.assertTrue(json.loads(d.path.read_text())['simulation_only'])
            finally:d.close()
