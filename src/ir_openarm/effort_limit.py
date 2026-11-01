"""Finite software effort saturation; this is not a motor current limiter."""
import math


def saturate(kp, kd, feedforward, pd, limit):
    values=(kp,kd,feedforward,pd,limit,feedforward+pd)
    if not all(math.isfinite(v) for v in values) or kp<0 or kd<0 or limit<=0:
        raise RuntimeError('invalid/non-finite effort limit input')
    requested=feedforward+pd
    scale=min(1.,limit/max(abs(feedforward),abs(requested),1e-12))
    return kp*scale,kd*scale,feedforward*scale,pd*scale,{
        'torque_saturated':scale<1.,'effort_scale':scale,
        'requested_estimate_nm':requested,'requested_feedforward_nm':feedforward,
        'torque_limit_nm':limit}
