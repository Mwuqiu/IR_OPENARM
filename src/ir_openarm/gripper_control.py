"""Shared ID8 position/damping law for the probe and VR trigger controller."""
import math


def command(q, dq, reference, budget, kp=40., kd=2.5, max_budget=.8, max_kp=40., max_kd=2.5):
    if not all(math.isfinite(v) for v in (q, dq, reference, budget, kp, kd)):
        raise ValueError('non-finite gripper command')
    if not 0 < budget <= max_budget or not 0 <= kp <= max_kp or not 0 < kd <= max_kd:
        raise ValueError('gripper gains/budget exceed commissioning bounds')
    span = max(.03, budget/kp) if kp > 0 else .03   # a stronger budget needs a wider restoring reference
    reference = max(q-span, min(q+span, reference))
    if abs(dq) > .25:
        reference = q
    raw = kp*(reference-q)-kd*dq
    effort = max(-budget, min(budget, raw))
    # Saturate the whole MIT effort, preserving damping instead of shrinking
    # kp as velocity increases. Actual feedback guards remain independent.
    return (8, kp, kd, reference, 0., effort-raw)
