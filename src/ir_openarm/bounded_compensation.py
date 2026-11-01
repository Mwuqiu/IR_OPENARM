"""Experimental bounded low-speed torque compensation; disabled unless called.

The fitted torque band is provisional, not a calibrated physical friction model.
All callers must retain independent full-command torque, speed and range checks.
"""
import math
import numpy as np


class BoundedCompensator:
    def __init__(self, magnitude_nm, rate_nm_s, error_scale_rad=.01, velocity_scale_rad_s=.015, bias_nm=None,friction_nm=None):
        self.magnitude=np.asarray(magnitude_nm,dtype=float).copy()
        self.rate=np.asarray(rate_nm_s,dtype=float).copy()
        if self.magnitude.shape!=(7,) or self.rate.shape!=(7,) or not np.isfinite([self.magnitude,self.rate]).all():
            raise ValueError('compensation requires finite seven-axis limits')
        if np.any(self.magnitude<0) or np.any(self.magnitude>1.5) or np.any(self.rate<=0) or np.any(self.rate>2):
            raise ValueError('compensation magnitude/rate outside experimental envelope')
        if not .005<=error_scale_rad<=.05 or not .005<=velocity_scale_rad_s<=.1:
            raise ValueError('invalid compensation smoothing scales')
        self.error_scale=error_scale_rad;self.velocity_scale=velocity_scale_rad_s
        self.bias=np.zeros(7) if bias_nm is None else np.asarray(bias_nm,dtype=float).copy()
        if self.bias.shape!=(7,) or not np.isfinite(self.bias).all() or np.any(abs(self.bias)>1.):
            raise ValueError('compensation bias outside experimental envelope')
        self.friction=self.magnitude.copy() if friction_nm is None else np.asarray(friction_nm,dtype=float).copy()
        if self.friction.shape!=(7,) or not np.isfinite(self.friction).all() or np.any(self.friction<0) or np.any(self.friction>self.magnitude):
            raise ValueError('friction width exceeds compensation envelope')
        self.value=np.zeros(7)

    def step(self,error_rad,target_velocity_rad_s,dt,strength):
        error=np.asarray(error_rad,dtype=float);velocity=np.asarray(target_velocity_rad_s,dtype=float)
        if error.shape!=(7,) or velocity.shape!=(7,) or not np.isfinite([error,velocity]).all():
            raise ValueError('invalid compensation inputs')
        if not math.isfinite(dt) or not 0<dt<=.2 or not math.isfinite(strength) or not 0<=strength<=1:
            raise ValueError('invalid compensation step or strength')
        desired=strength*np.clip(self.bias+self.friction*np.tanh(error/self.error_scale+velocity/self.velocity_scale),-self.magnitude,self.magnitude)
        # This rate bound remains in force when strength is decreased or a
        # motion reverses; no sign(), integral accumulation or torque kick.
        self.value+=np.clip(desired-self.value,-self.rate*dt,self.rate*dt)
        if not np.isfinite(self.value).all() or np.any(abs(self.value)>self.magnitude+1e-12):
            raise RuntimeError('compensation state escaped its envelope')
        return self.value.copy()

    def reset_disabled(self):
        self.value[:]=0.
