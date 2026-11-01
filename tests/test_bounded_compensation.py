import unittest
import numpy as np
from ir_openarm.bounded_compensation import BoundedCompensator

class BoundedCompensationTests(unittest.TestCase):
    def test_asymmetric_fit_obeys_combined_cap_rate_and_fade(self):
        c=BoundedCompensator([1.5]*7,[1.]*7,bias_nm=[.9]*7,friction_nm=[1.1]*7)
        previous=np.zeros(7)
        for velocity,strength in [(1.,1.)]*100+[(-1.,1.)]*100+[(0.,0.)]*100:
            value=c.step(np.zeros(7),np.full(7,velocity),.02,strength)
            self.assertTrue(np.all(abs(value)<=1.5))
            self.assertTrue(np.all(abs(value-previous)<=.02+1e-12));previous=value
        np.testing.assert_array_equal(value,0.)

    def test_invalid_asymmetric_fit_rejected(self):
        for options in ({'bias_nm':[1.01]*7},{'bias_nm':[float('nan')]*7},{'friction_nm':[1.6]*7}):
            with self.assertRaises(ValueError):BoundedCompensator([1.5]*7,[1.]*7,**options)

    def create(self):return BoundedCompensator([1.,1.,1.,1.,.2,.2,.1],[1.,1.,1.,1.,.3,.3,.2])
    def test_reversal_and_fade_obey_rate_and_magnitude(self):
        c=self.create();old=np.zeros(7)
        for error,strength in [(1.,1.)]*100+[(-1.,1.)]*100+[(1.,0.)]*100:
            new=c.step(np.full(7,error),np.zeros(7),.03,strength)
            self.assertTrue(np.all(abs(new)<=c.magnitude+1e-12))
            self.assertTrue(np.all(abs(new-old)<=c.rate*.03+1e-12));old=new
        np.testing.assert_allclose(old,0,atol=1e-12)
    def test_no_integral_or_discontinuity_at_zero(self):
        c=self.create();np.testing.assert_array_equal(c.step(np.zeros(7),np.zeros(7),.03,1.),0)
        near=c.step(np.full(7,1e-9),np.zeros(7),.03,1.)
        self.assertLess(max(abs(near)),1e-6)
    def test_invalid_inputs_never_produce_torque(self):
        c=self.create()
        for e,v,dt,k in [(np.full(7,np.nan),np.zeros(7),.03,1),(np.zeros(7),np.zeros(7),.3,1),(np.zeros(7),np.zeros(7),.03,2)]:
            with self.assertRaises(ValueError):c.step(e,v,dt,k)
        np.testing.assert_array_equal(c.value,0)
    def test_disabled_reset_and_no_aliasing(self):
        c=self.create();v=c.step(np.ones(7),np.zeros(7),.03,1.);v[:]=999
        self.assertLess(max(c.value),1);c.reset_disabled();np.testing.assert_array_equal(c.value,0)

if __name__=='__main__':unittest.main()
