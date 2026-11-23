import io,math,time,contextlib,unittest
from unittest.mock import patch
import numpy as np
from tests import test_vr_hardware as vr_tests

class JogTests(unittest.TestCase):
    def backend(self):
        return vr_tests.HardwareTests().create(passive=True)

    def enabled(self):
        b=self.backend();b.authorize()
        with patch('ir_openarm.controller.time.sleep'):b.enable(time.monotonic())
        b.enable_time-=4;b.position_ramp-=4
        return b

    def cycle(self,b):
        now=time.monotonic();b.last_tick=now-1/30
        with contextlib.redirect_stdout(io.StringIO()):b.cycle([],now,lambda:False)

    def settled(self,b):
        for side in ('left','right'):
            for i in range(1,8):
                b.frames[side][i]['dq_rad_s']=0.

    def test_jog_moves_j1_by_15_degrees_and_ends_in_hold(self):
        b=self.enabled();b.action('gravity');self.settled(b);self.cycle(b)
        before={sd:np.array([b.frames[sd][i]['q_rad'] for i in range(1,8)]) for sd in ('left','right')}
        b.action('jog',jog={'j1':15})
        self.assertTrue(b.last_action['ok'],b.last_action)
        deadline=time.monotonic()+8.
        while b.route_run is not None and time.monotonic()<deadline:
            time.sleep(.05);self.cycle(b)
        self.assertIsNone(b.route_run)
        self.assertEqual(b.sim.mode,'hold')
        for sd in ('left','right'):
            after=b.sim.arms[sd]['command']
            expected=15. if sd=='left' else -15.  # J1 is mirror-symmetric
            self.assertAlmostEqual(math.degrees(after[0]-before[sd][0]),expected,delta=.6)
            # untouched joints stay put (passive J6 follows measured, not commanded)
            for j in (2,3,4,5,6,7):
                self.assertLess(abs(after[j-1]-before[sd][j-1]),math.radians(.2))

    def test_jog_rejects_passive_joint_and_bad_args(self):
        b=self.enabled();b.action('hold');self.settled(b);self.cycle(b)
        b.action('jog',jog={'j6':10})
        self.assertFalse(b.last_action['ok'])
        self.assertIn('被动关节',b.last_action['message'])
        b.action('jog',jog={})
        self.assertFalse(b.last_action['ok'])
        b.action('jog',jog={'elbow':5})
        self.assertFalse(b.last_action['ok'])
        self.assertIsNone(b.route_run)

    def test_jog_only_from_hold_or_gravity_when_settled(self):
        b=self.enabled();self.settled(b)
        # a moving arm is refused
        b.frames['left'][1]['dq_rad_s']=.4
        b.action('jog',jog={'j1':5})
        self.assertFalse(b.last_action['ok'])
        self.assertIn('停稳',b.last_action['message'])
        self.settled(b)
        b.action('jog',jog={'j1':5})
        self.assertTrue(b.last_action['ok'],b.last_action)
        self.assertEqual(b.sim.mode,'moving_route')

if __name__=='__main__':
    unittest.main()
