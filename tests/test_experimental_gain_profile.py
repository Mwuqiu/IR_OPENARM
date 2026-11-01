import unittest
from ir_openarm.cli.autonomous_friction_tune import experimental_gain_profile,profile
from ir_openarm.experimental_profiles import HIGH_DAMPED_GAINS


class ExperimentalGainTests(unittest.TestCase):
    def gains(self):
        base=profile()
        return dict(kp=[x*3 for x in base['kp']],kd=[x*2 for x in base['kd']])

    def test_previous_candidate_and_bounded_j7_refinement(self):
        gains=self.gains();experimental_gain_profile(gains)
        gains['kp'][6]=26.;gains['kd'][6]=1.2
        self.assertEqual(experimental_gain_profile(gains)['kp'][6],26.)

    def test_other_axes_do_not_inherit_j7_permission(self):
        gains=self.gains();gains['kp'][0]=profile()['kp'][0]*3.1
        with self.assertRaises(ValueError):experimental_gain_profile(gains)
        gains=self.gains();gains['kd'][0]=profile()['kd'][0]*2.1
        with self.assertRaises(ValueError):experimental_gain_profile(gains)

    def test_j7_cannot_exceed_refined_bound_or_use_nonfinite_gains(self):
        for key,value in [('kp',26.1),('kd',1.21),('kp',float('nan'))]:
            gains=self.gains();gains[key][6]=value
            with self.assertRaises(ValueError):experimental_gain_profile(gains)

    def test_explicit_high_damped_candidate_has_no_general_gain_escape(self):
        result=experimental_gain_profile(HIGH_DAMPED_GAINS,gain_family='high_damped',control_hz=60)
        self.assertEqual(result['requested_hz'],60)
        self.assertEqual(result['actual_speed_limit_rad_s'],.6)
        gains={k:list(v) for k,v in HIGH_DAMPED_GAINS.items()};gains['kp'][0]+=.1
        with self.assertRaises(ValueError):experimental_gain_profile(gains,gain_family='high_damped',control_hz=60)
        with self.assertRaises(ValueError):experimental_gain_profile(HIGH_DAMPED_GAINS)
        with self.assertRaises(ValueError):experimental_gain_profile(HIGH_DAMPED_GAINS,gain_family='high_damped',control_hz=61)


if __name__=='__main__':unittest.main()
