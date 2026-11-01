import unittest
import numpy as np
from ir_openarm.cli.autonomous_friction_tune import validate_gain_screen,profile,digest
from ir_openarm.paths import repo_root as _repo_root
ROOT = _repo_root()
from ir_openarm.bounded_compensation import BoundedCompensator


class CompensationScreenTests(unittest.TestCase):
    def screen(self):
        p=profile()
        return dict(gains=dict(kp=[v*3 for v in p['kp']],kd=[v*2 for v in p['kd']]),bounds_sha256=digest(ROOT/'logs/bounded_compensation_sensitivity_20261028/candidate_bounds.json'),results=[dict(friction_scale=s,strength=1.,completed=True) for s in (.5,1.,1.5)])

    def test_old_artifact_only_authorizes_original_velocity_scale(self):
        screen=self.screen();validate_gain_screen(screen,.015)
        with self.assertRaisesRegex(ValueError,'velocity scale'):validate_gain_screen(screen,.0075)

    def test_new_artifact_must_match_requested_scale_and_complete_envelope(self):
        screen=self.screen();screen['compensation_velocity_scale_rad_s']=.0075
        validate_gain_screen(screen,.0075)
        with self.assertRaises(ValueError):validate_gain_screen(screen,.015)
        screen['results'][0]['completed']=False
        with self.assertRaisesRegex(ValueError,'incomplete'):validate_gain_screen(screen,.0075)

    def test_control_rate_requires_matching_offline_screen(self):
        screen=self.screen()
        with self.assertRaisesRegex(ValueError,'control rate'):validate_gain_screen(screen,.015,60)
        screen['control_hz']=60;validate_gain_screen(screen,.015,60)
        with self.assertRaisesRegex(ValueError,'control rate'):validate_gain_screen(screen,.015,30)

    def test_earlier_velocity_response_retains_magnitude_rate_and_smooth_fade(self):
        old=BoundedCompensator(np.ones(7),np.ones(7),velocity_scale_rad_s=.015)
        new=BoundedCompensator(np.ones(7),np.ones(7),velocity_scale_rad_s=.0075)
        previous=np.zeros(7)
        for strength in [1.]*100+[0.]*100:
            v=new.step(np.zeros(7),np.full(7,.003),.03,strength)
            self.assertTrue(np.all(abs(v-previous)<=.03+1e-12));self.assertTrue(np.all(abs(v)<=1.));previous=v
        np.testing.assert_allclose(v,0,atol=1e-12)
        for i in range(100):
            a=old.step(np.zeros(7),np.full(7,.003),.03,1.)
            b=new.step(np.zeros(7),np.full(7,.003),.03,1.)
        self.assertTrue(np.all(b>a))


if __name__=='__main__':unittest.main()
