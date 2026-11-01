"""Pick/place regression for displaced TCP and continuous control actions."""
from pathlib import Path
import unittest

import mujoco
import numpy as np

from tests.test_continuous_control import ContinuousDualArmVR, align, frame

CONFIG=Path(__file__).resolve().parents[1]/'sim/vr_pick_place_config.json'


class ContinuousPickTests(unittest.TestCase):
    def test_assisted_attachment_uses_body_not_displaced_tcp(self):
        sim=ContinuousDualArmVR(CONFIG);sim.step(500)
        for side in sim.arms:
            task=sim.task;task.reset()
            before=sim.data.xpos[task.cube].copy()
            task.attach(side)
            body=sim.arms[side]['tcp'];eq=task.weld[side]
            reconstructed=sim.data.xpos[body]+sim.data.xmat[body].reshape(3,3)@sim.model.eq_data[eq,3:6]
            np.testing.assert_allclose(reconstructed,before,atol=1e-12)
            mujoco.mj_forward(sim.model,sim.data)
            # Weld constraint must start at zero residual, even with a 146mm TCP offset.
            rows=(sim.data.efc_type==mujoco.mjtConstraint.mjCNSTR_EQUALITY)&(sim.data.efc_id==eq)
            self.assertEqual(np.count_nonzero(rows),6)
            np.testing.assert_allclose(sim.data.efc_pos[rows],0,atol=1e-12)

    def test_reset_requires_release_and_closed_gripper_without_contacts_cannot_grab(self):
        sim=ContinuousDualArmVR(CONFIG);driver=align(sim)
        packet=frame(0,grip=True);driver.feed(packet,physics=True)
        driver.action('reset_task')
        self.assertFalse(sim.last_action['ok'])
        for c in packet['controllers'].values():c['trigger']=1.
        for _ in range(100):driver.feed(packet,physics=True)
        self.assertIsNone(sim.task.held_by)
        self.assertFalse(sim.task.success)
        driver.feed(frame(0),physics=True);driver.action('reset_task')
        self.assertTrue(sim.last_action['ok'])
        self.assertEqual(sim.task.attempts,1)
        self.assertEqual(sim.calibration_count,1)


if __name__=='__main__':unittest.main()
