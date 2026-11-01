"""Explicit bounded catch-up accounting; never hide dropped simulation time."""
import math


class PhysicsClock:
    def __init__(self, timestep, max_catchup_s=.1):
        self.timestep = timestep
        self.max_catchup_s = max_catchup_s
        self.remainder = 0.
        self.wall_s = 0.
        self.physics_s = 0.
        self.dropped_s = 0.

    def advance(self, elapsed):
        if not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError('invalid elapsed time')
        self.wall_s += elapsed
        used = min(elapsed, self.max_catchup_s)
        self.dropped_s += elapsed-used
        self.remainder += used
        steps = int((self.remainder+1e-12)/self.timestep)
        self.remainder -= steps*self.timestep
        self.physics_s += steps*self.timestep
        return steps

    def status(self):
        return {'wall_s': self.wall_s, 'physics_s': self.physics_s, 'dropped_s': self.dropped_s,
                'realtime_ratio': self.physics_s/self.wall_s if self.wall_s else 1.}
