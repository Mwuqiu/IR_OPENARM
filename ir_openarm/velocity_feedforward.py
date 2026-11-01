"""Experimental MIT velocity feedforward transfer; motor limits stay unchanged."""
import math


def decoded_field(value, lower, upper, bits):
    if not all(math.isfinite(x) for x in (value, lower, upper)) or lower >= upper:
        raise ValueError('invalid protocol field')
    count = (1 << bits) - 1
    code = int((min(upper, max(lower, value)) - lower) / (upper - lower) * count)
    return code / count * (upper - lower) + lower


def transfer_velocity(kd, velocity_motor_rad_s, vmax):
    """Keep the velocity field constant; transfer Kd*v to torque feedforward.

    The unsigned 12-bit symmetric field cannot represent exact zero. Cancel
    its decoded negative half-step too, using the encoded Kd. No feedback
    velocity filtering, motor setting change, or extra feedback loop is used.
    Returns the additional motor torque and effective constant motor velocity.
    """
    if not math.isfinite(vmax) or vmax <= 0 or not 0 <= kd <= 5:
        raise ValueError('invalid velocity feedforward limits')
    if not math.isfinite(velocity_motor_rad_s) or abs(velocity_motor_rad_s) > vmax:
        raise ValueError('target velocity outside motor range')
    wire_kd = decoded_field(kd, 0., 5., 12)
    zero = decoded_field(0., -vmax, vmax, 12)
    return wire_kd * (velocity_motor_rad_s - zero), zero
