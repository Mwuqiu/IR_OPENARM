"""One-way snapshots: native viewer controls must not mutate the VR plant."""
import copy

import mujoco


class ViewerSnapshot:
    def __init__(self, sim):
        self.model = copy.copy(sim.model)
        self.data = mujoco.MjData(self.model)
        self.refresh(sim)

    def refresh(self, sim):
        # Task weld poses change on attachment; refresh these with the state.
        self.model.eq_data[:] = sim.model.eq_data
        mujoco.mj_copyData(self.data, self.model, sim.data)
        mujoco.mj_forward(self.model, self.data)

    def sync(self, viewer, sim):
        with viewer.lock():
            self.refresh(sim)
        viewer.sync()

