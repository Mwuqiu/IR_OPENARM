"""Cube-in-basket task. Real object contacts with optional two-finger weld assistance."""
import mujoco
import numpy as np


class PickPlaceTask:
    def __init__(self, sim):
        self.sim = sim
        self.model, self.data = sim.model, sim.data
        self.cube = self.model.body('task_cube').id
        self.cube_geom = self.model.geom('task_cube_geom').id
        self.joint = self.model.joint('task_cube_free').id
        self.qa = self.model.jnt_qposadr[self.joint]
        self.da = self.model.jnt_dofadr[self.joint]
        self.initial = self.data.qpos[self.qa:self.qa+7].copy()
        self.weld = {s: self.model.equality(f'task_{s}_grasp_weld').id for s in sim.arms}
        self.pads = {s: {self.model.geom(f'task_{s}_finger{i}_pad').id for i in (1, 2)} for s in sim.arms}
        self.held_by = None
        self.contact_time = {s: 0. for s in sim.arms}
        self.stable_time = 0.
        self.success = False
        self.attempts = 0

    def reset(self):
        for eq in self.weld.values():
            self.data.eq_active[eq] = False
        self.data.qpos[self.qa:self.qa+7] = self.initial
        self.data.qvel[self.da:self.da+6] = 0
        self.held_by = None
        self.stable_time = 0.
        self.success = False
        self.contact_time = {s: 0. for s in self.sim.arms}
        self.attempts += 1
        mujoco.mj_forward(self.model, self.data)

    def attach(self, side):
        # Preserve the actual relative pose at contact; never teleport the cube.
        # The weld is attached to the rigid ee_base body, not the configurable
        # TCP. Using a displaced TCP here pulls the cube toward the wrist.
        body = self.sim.arms[side]['tcp']
        p = self.data.xpos[body]
        r = self.data.xmat[body].reshape(3, 3)
        eq = self.weld[side]
        relative = r.T @ (self.data.xpos[self.cube] - p)
        rotation = r.T @ self.data.xmat[self.cube].reshape(3, 3)
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, rotation.ravel())
        self.model.eq_data[eq, 3:6] = relative
        self.model.eq_data[eq, 6:10] = quat
        self.data.eq_active[eq] = True
        self.held_by = side

    def before_step(self):
        if self.held_by and self.sim.arms[self.held_by]['grip_target'] > .5:
            self.data.eq_active[self.weld[self.held_by]] = False
            self.held_by = None
            self.contact_time = {s: 0. for s in self.sim.arms}

    def after_step(self):
        dt = self.model.opt.timestep
        if self.held_by is None:
            contacts = {s: set() for s in self.sim.arms}
            for contact in self.data.contact:
                if contact.dist > .001:
                    continue
                pair = {int(contact.geom1), int(contact.geom2)}
                if self.cube_geom not in pair:
                    continue
                for side, pads in self.pads.items():
                    contacts[side] |= pair & pads
            for side, a in self.sim.arms.items():
                both = len(contacts[side]) == 2 and a['grip_target'] < .25
                self.contact_time[side] = self.contact_time[side] + dt if both else 0.
                if self.contact_time[side] >= .025:
                    self.attach(side)
                    break
        # Entire cube (including orientation) must be inside the inner basket bounds,
        # released and settled for half a second. Merely passing over it doesn't count.
        center = self.data.xpos[self.cube]
        extents = np.abs(self.data.xmat[self.cube].reshape(3, 3)) @ np.array([.022]*3)
        inside_xy = np.all(np.abs(center[:2] - [.40, .08]) + extents[:2] < .078)
        inside_z = center[2] - extents[2] > .331 and center[2] + extents[2] < .427
        settled = np.linalg.norm(self.data.qvel[self.da:self.da+6]) < .08
        self.stable_time = self.stable_time + dt if inside_xy and inside_z and settled and not self.held_by else 0.
        if self.stable_time >= .5:
            self.success = True

    def status(self):
        p = self.data.xpos[self.cube]
        fallen = p[2] < .20
        state = 'success' if self.success else 'held' if self.held_by else 'fallen' if fallen else 'ready'
        return dict(state=state, held_by=self.held_by, success=self.success,
                    cube_position_m=[round(float(x), 3) for x in p],
                    grasp_mode='two_finger_contact_assist')
