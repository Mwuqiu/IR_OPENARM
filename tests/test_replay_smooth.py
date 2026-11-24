import io,math,time,contextlib,unittest
from unittest.mock import patch
import numpy as np
from tests import test_vr_hardware as vr_tests

SIDES=('left','right')

class ReplaySmoothTests(unittest.TestCase):
    def enabled(self,passive=True):
        b=vr_tests.HardwareTests().create(passive=passive);b.authorize()
        with patch('ir_openarm.controller.time.sleep'):b.enable(time.monotonic())
        b.enable_time-=4;b.position_ramp-=4
        return b

    def cycle(self,b):
        now=time.monotonic();b.last_tick=now-1/30
        with contextlib.redirect_stdout(io.StringIO()):b.cycle([],now,lambda:False)

    def frames(self,b,noise=0.):
        """A 6 s drag of right J1/J4 out and back with hand tremor on top."""
        rng=np.random.default_rng(1)
        base={sd:np.array([b.frames[sd][i]['q_rad'] for i in range(1,8)]) for sd in SIDES}
        out=[]
        for k in range(360):
            t=k/60.;f={'t':t,'left':base['left'].tolist()}
            q=base['right'].copy();bump=.5*(1-math.cos(2*math.pi*t/6.))
            q[0]+=.5*bump;q[3]+=.8*bump
            q+=noise*rng.standard_normal(7)
            f['right']=q.tolist();out.append(f)
        return out

    def test_recording_is_smoothed_and_not_strong(self):
        b=self.enabled()
        rough=b._build_replay_route(self.frames(b,noise=math.radians(.4)))
        clean=b._build_replay_route(self.frames(b))
        self.assertFalse(rough['strong_pd'])
        P=np.array(rough['paths']['right']);C=np.array(clean['paths']['right'])
        # endpoints are kept exactly where the drag started and ended (up to the time filter)
        self.assertLess(np.abs(P[0]-C[0]).max(),math.radians(1.))
        # tremor must not survive as direction flips of the commanded joint velocity
        flips=lambda path:int((np.diff(np.sign(np.diff(path[:,3])))!=0).sum())
        self.assertLessEqual(flips(P),3)
        self.assertLessEqual(np.abs(np.diff(P,axis=0)).max(),math.radians(1.5))

    def test_replay_approaches_a_distant_start_without_a_jump(self):
        b=self.enabled();b.action('hold')
        for sd in SIDES:
            for i in range(1,8):b.frames[sd][i]['dq_rad_s']=0.
        self.cycle(b)
        b.last_recording=b._build_replay_route(self.frames(b))
        start=np.array(b.last_recording['paths']['right'][0])
        # recorded start is 25 degrees of J1 away from where the arm is now
        shifted=dict(b.last_recording);P=np.array(shifted['paths']['right']);P[:,0]+=math.radians(25.)
        shifted['paths']=dict(shifted['paths'],right=P.tolist());b.last_recording=shifted
        with contextlib.redirect_stdout(io.StringIO()):b.action('replay')
        self.assertTrue(b.last_action['ok'],b.last_action)
        plan=b.route_run['plan']
        Q=plan['P']['right']
        self.assertLess(np.abs(Q[0]-start).max(),math.radians(.5))          # starts where the arm is
        self.assertLessEqual(np.abs(np.diff(Q,axis=0)).max(),math.radians(1.5))
        self.assertLess(np.abs(b.route_run['offset']['right']).max(),math.radians(.5))
        self.assertFalse(b.route.get('strong_pd'))

    def test_j6_is_driven_when_not_passive(self):
        b=self.enabled(passive=False)
        self.assertNotIn(6,b.passive_joints)
        f=self.frames(b)
        for k,row in enumerate(f):row['right'][5]+=.3*k/len(f)
        route=b._build_replay_route(f)
        P=np.array(route['paths']['right'])
        self.assertAlmostEqual(P[-1,5]-P[0,5],.3,delta=.03)

if __name__=='__main__':unittest.main()
