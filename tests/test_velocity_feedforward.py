import unittest
import numpy as np
from ir_openarm.velocity_feedforward import decoded_field, transfer_velocity
from ir_openarm.vendor.damiao.DM_CAN import float_to_uint, uint_to_float


class VelocityTransferTests(unittest.TestCase):
    def test_real_vendor_encoding_matches_model(self):
        for maximum in (10., 30., 45.):
            for v in np.linspace(-.03, .03, 101):
                expected=uint_to_float(float_to_uint(v,-maximum,maximum,12),-maximum,maximum,12)
                self.assertAlmostEqual(decoded_field(v,-maximum,maximum,12),expected,places=7)

    def test_continuous_torque_including_direction_and_zero_bias(self):
        for maximum,kd in ((45.,4.5),(10.,4.),(30.,1.8)):
            encoded_kd=decoded_field(kd,0.,5.,12)
            for direction in (-1.,1.):
                for v in np.linspace(-.03,.03,121):
                    extra,zero=transfer_velocity(kd,v/direction,maximum)
                    measured_velocity=.014
                    realized=extra*direction+encoded_kd*(zero*direction-measured_velocity)
                    self.assertAlmostEqual(realized,encoded_kd*(v-measured_velocity),places=12)

    def test_after_torque_quantization_error_is_bounded(self):
        for maximum,tmax,kd in ((45.,54.,4.5),(10.,28.,4.),(30.,10.,1.8)):
            k=decoded_field(kd,0.,5.,12)
            for v in np.linspace(-.03,.03,301):
                extra,zero=transfer_velocity(kd,v,maximum)
                encoded_ff=decoded_field(1.+extra,-tmax,tmax,12)
                realized=encoded_ff+k*zero
                self.assertLessEqual(abs(realized-(1.+k*v)),2*tmax/4095+1e-10)

    def test_invalid_inputs_refused(self):
        for args in ((6.,0.,45.),(4.,float('nan'),45.),(4.,46.,45.),(4.,0.,0.)):
            with self.assertRaises(ValueError):transfer_velocity(*args)
