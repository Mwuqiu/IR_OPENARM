#!/usr/bin/env python3
"""Open an interactive MuJoCo viewer for the supplied rack and saved grasp pose."""
from __future__ import annotations

import math
import time
from pathlib import Path

import mujoco
import mujoco.viewer

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "sim/openarm_actual_rack.xml"
POSE_DEG = {
    "left": [-28.9, -14.5, 3.9, 78.4, -15.0, -18.4, 0.4],
    "right": [28.4, 11.6, -0.8, 70.9, 12.9, 19.8, 4.1],
}


def main() -> None:
    model = mujoco.MjModel.from_xml_path(str(MODEL))
    data = mujoco.MjData(model)
    for side, q_deg in POSE_DEG.items():
        for joint, angle in enumerate(q_deg, 1):
            data.qpos[
                model.joint(f"openarm_{side}_joint{joint}").qposadr[0]
            ] = math.radians(angle)
        for finger in ("finger_joint1", "finger_joint2"):
            data.qpos[model.joint(f"openarm_{side}_{finger}").qposadr[0]] = 0.0
    mujoco.mj_forward(model, data)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        # Start at the grasp area; the user can orbit/zoom with the mouse.
        viewer.cam.lookat[:] = [0.653, 0.0, 0.45]
        viewer.cam.distance = 1.2
        viewer.cam.azimuth = 180
        viewer.cam.elevation = -18
        while viewer.is_running():
            viewer.sync()
            time.sleep(1 / 60)


if __name__ == "__main__":
    main()
