from contextlib import nullcontext
import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'sim'))
from continuous_control import ContinuousDualArmVR
from viewer_snapshot import ViewerSnapshot

CONFIG = Path(__file__).resolve().parents[1]/'sim/vr_pick_place_config.json'


class ViewerIsolationTests(unittest.TestCase):
    def test_native_reset_controls_and_model_edits_do_not_change_plant(self):
        sim = ContinuousDualArmVR(CONFIG)
        sim.step(20)
        display = ViewerSnapshot(sim)
        q = sim.data.qpos.copy()
        ctrl = sim.data.ctrl.copy()
        command = {s:a['command'].copy() for s,a in sim.arms.items()}
        stamp = sim.data.time
        gravity = sim.model.opt.gravity.copy()
        viewer = Mock()
        viewer.lock.side_effect = nullcontext
        def native_edit():
            mujoco.mj_resetData(display.model, display.data)
            display.data.ctrl[:] = 20
            display.model.opt.gravity[:] = 0
        viewer.sync.side_effect = native_edit
        display.sync(viewer, sim)
        np.testing.assert_array_equal(sim.data.qpos, q)
        np.testing.assert_array_equal(sim.data.ctrl, ctrl)
        np.testing.assert_array_equal(sim.model.opt.gravity, gravity)
        self.assertEqual(sim.data.time, stamp)
        for s,a in sim.arms.items():
            np.testing.assert_array_equal(a['command'], command[s])

    def test_snapshot_tracks_physics_and_task_weld(self):
        sim = ContinuousDualArmVR(CONFIG)
        display = ViewerSnapshot(sim)
        sim.task.attach('left')
        sim.step(3)
        display.refresh(sim)
        np.testing.assert_array_equal(display.data.qpos, sim.data.qpos)
        np.testing.assert_array_equal(display.data.eq_active, sim.data.eq_active)
        np.testing.assert_array_equal(display.model.eq_data, sim.model.eq_data)
        self.assertEqual(display.data.time, sim.data.time)

    def test_physics_autoreset_stops_before_stale_target_recovery(self):
        sim = ContinuousDualArmVR(CONFIG)
        sim.data.time = 10.
        with patch('ir_openarm.vr_core.mujoco.mj_step', side_effect=lambda m,d: mujoco.mj_resetData(m,d)) as step:
            with self.assertRaisesRegex(RuntimeError, 'time moved backwards'):
                sim.step(10)
            self.assertEqual(step.call_count, 1)


if __name__ == '__main__':
    unittest.main()
