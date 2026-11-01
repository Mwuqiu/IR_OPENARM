"""Shared ID8 position/damping law for the probe and VR trigger controller."""
import math


def command(q, dq, reference, budget, kp=40., kd=2.5):
    if not all(math.isfinite(v) for v in (q, dq, reference, budget, kp, kd)):
        raise ValueError('non-finite gripper command')
    if not 0 < budget <= .8 or not 0 <= kp <= 40 or not 0 < kd <= 2.5:
        raise ValueError('gripper gains/budget exceed commissioning bounds')
    reference = max(q-.03, min(q+.03, reference))
    if abs(dq) > .25:
        reference = q
    raw = kp*(reference-q)-kd*dq
    effort = max(-budget, min(budget, raw))
    # Saturate the whole MIT effort, preserving damping instead of shrinking
    # kp as velocity increases. Actual feedback guards remain independent.
    return (8, kp, kd, reference, 0., effort-raw)
