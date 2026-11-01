"""Pure joint-space quintic trajectories shared by startup and choreography."""
import math
import numpy as np


def quintic(before, after, t, duration):
    u = float(np.clip(t/duration, 0., 1.))
    delta = np.asarray(after)-before
    return (before+delta*(10*u**3-15*u**4+6*u**5),
            delta*(30*u**2-60*u**3+30*u**4)/duration)


class JointTransition:
    def __init__(self, sim, duration=12., targets=None, name='ready', completion_mode='vr'):
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError('invalid startup duration')
        self.duration = duration
        self.start_time = sim.data.time
        self.name, self.completion_mode = name, completion_mode
        self.after = {s: (a['home'].copy() if targets is None else np.asarray(targets[s], dtype=float).copy())
                      for s, a in sim.arms.items()}
        self.before = {s: sim.data.qpos[a['q']].copy() for s, a in sim.arms.items()}
        for side, a in sim.arms.items():
            lo, hi = a['limits'].T
            start, end = self.before[side], self.after[side]
            margin = 0. if name == 'zero' else .035
            if end.shape != (7,) or not np.isfinite(end).all():
                raise ValueError('invalid transition target')
            # MuJoCo soft joint stops permit small penetration when unpowered.
            # This tolerance applies only to the sampled simulation start, never targets.
            if np.any(start < lo-.005) or np.any(start > hi+.005) or np.any(end < lo+margin) or np.any(end > hi-margin):
                raise ValueError('startup pose outside model limits')
            delta = np.max(np.abs(end-start))
            if 1.875*delta/duration > sim.config['max_joint_speed_rad_s'] or (10/math.sqrt(3))*delta/duration**2 > sim.config['max_joint_accel_rad_s2']:
                raise ValueError('startup exceeds configured speed/acceleration')

    def apply(self, sim):
        elapsed = sim.data.time-self.start_time
        for side, a in sim.arms.items():
            a['command'], a['velocity'] = quintic(self.before[side], self.after[side], elapsed, self.duration)
        if elapsed < self.duration+1.:
            return False
        settled = all(np.max(np.abs(sim.data.qpos[a['q']]-self.after[s])) < math.radians(1)
                      and np.max(np.abs(sim.data.qvel[a['dof']])) < .03 for s, a in sim.arms.items())
        if not settled and elapsed > self.duration+5:
            raise RuntimeError('VR startup failed to settle')
        return settled


class ReadyTransition(JointTransition):
    pass
