#!/usr/bin/env python3
"""Render the supplied STEP rack in the clean dual-arm MuJoCo teleop scene.

The STL under sim/assets/rack/ is a tessellation of
Downloads/赛事模型/STEP 版本/01_hengjia_asm.stp made with FreeCAD.  No rack
size is reconstructed from the robot pose: the mesh geometry is used verbatim;
only its rigid placement is chosen so the saved grasp pose meets the near top
corners.
"""
from __future__ import annotations

import math
import re
import struct
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SIM = ROOT / "sim"
RACK_MESH = SIM / "assets/rack/hengjia_actual.stl"
OUT_XML = SIM / "openarm_actual_rack.xml"

# Saved from the 2026-11-22 drag demonstration.
POSE_DEG = {
    "left": [-28.9, -14.5, 3.9, 78.4, -15.0, -18.4, 0.4],
    "right": [28.4, 11.6, -0.8, 70.9, 12.9, 19.8, 4.1],
}


def stl_bounds(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read the binary STL bounds in the source CAD units (millimetres)."""
    raw = path.read_bytes()
    n = struct.unpack_from("<I", raw, 80)[0]
    vertices = []
    for i in range(n):
        offset = 84 + i * 50 + 12
        vertices.extend(struct.unpack_from("<9f", raw, offset))
    xyz = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    return xyz.min(axis=0), xyz.max(axis=0)


def clean_teleop_xml(ground_z: float) -> str:
    xml = (SIM / "openarm_v2_teleop.xml").read_text()
    # Keep a clean ground plane, placed exactly at the lowest point of the
    # imported CAD rack. This prevents the model from appearing to float.
    xml = re.sub(
        r'<geom name="floor"[^>]*/>',
        f'<geom name="floor" type="plane" size="0 0 0.05" '
        f'material="groundplane" pos="0 0 {ground_z:.6f}" '
        'contype="1" conaffinity="1"/>',
        xml,
        count=1,
    )
    xml = re.sub(
        r'(<mujoco[^>]*>)',
        r'\1\n<visual><global offwidth="1280" offheight="720"/></visual>',
        xml,
        count=1,
    )
    return xml


def main() -> None:
    source_min, source_max = stl_bounds(RACK_MESH)
    source_center = (source_min + source_max) / 2.0 * 1e-3
    source_span = (source_max - source_min) * 1e-3

    # Load the clean arm model once to compute the saved pose and the two
    # finger-hook locations.  This uses the robot model, not a guessed rack.
    arm_model = mujoco.MjModel.from_xml_path(str(SIM / "openarm_v2_teleop.xml"))
    arm_data = mujoco.MjData(arm_model)
    for side, q_deg in POSE_DEG.items():
        for joint, angle in enumerate(q_deg, 1):
            arm_data.qpos[
                arm_model.joint(f"openarm_{side}_joint{joint}").qposadr[0]
            ] = math.radians(angle)
        # Both ID8 endpoints in the remembered grasp were closed.
        for finger in ("finger_joint1", "finger_joint2"):
            arm_data.qpos[
                arm_model.joint(f"openarm_{side}_{finger}").qposadr[0]
            ] = 0.0
    mujoco.mj_forward(arm_model, arm_data)
    hooks = []
    for side in ("left", "right"):
        for finger in ("ee_link1", "ee_link2"):
            hooks.append(
                arm_data.xpos[arm_model.body(f"openarm_{side}_{finger}").id].copy()
            )
    hooks = np.asarray(hooks)
    grasp_x = float(hooks[:, 0].mean())
    grasp_y = float(hooks[:, 1].mean())
    grasp_z = float(hooks[:, 2].mean())

    # CAD source axes are: source Y vertical, source X/Z horizontal.  Map
    # (source x,y,z) -> (world y,z,x); this is a proper rotation (quat 0.5...).
    # The source-z-min face is the near face presented to the arms.
    horizontal_half = float(source_span[2] / 2.0)
    vertical_half = float(source_span[1] / 2.0)
    body_center = np.array(
        [grasp_x + horizontal_half, grasp_y, grasp_z - vertical_half]
    )
    mesh_pos = -source_center

    ground_z = float(body_center[2] - vertical_half)
    xml = clean_teleop_xml(ground_z)
    xml = xml.replace(
        "<worldbody>",
        """<asset>
    <mesh name="rack_actual" file="assets/rack/hengjia_actual.stl"
          scale=".001 .001 .001"/>
    <material name="rack_actual_mat" rgba=".50 .56 .62 1"
              specular=".15" shininess=".25"/>
  </asset>
  <worldbody>""",
        1,
    )
    rack_body = f"""
  <body name="rack_actual" pos="{body_center[0]:.6f} {body_center[1]:.6f} {body_center[2]:.6f}"
        quat="0.5 0.5 0.5 0.5">
    <geom type="mesh" mesh="rack_actual" material="rack_actual_mat"
          contype="0" conaffinity="0"
          pos="{mesh_pos[0]:.6f} {mesh_pos[1]:.6f} {mesh_pos[2]:.6f}"/>
  </body>"""
    xml = xml.replace("</worldbody>", rack_body + "\n</worldbody>", 1)
    OUT_XML.write_text(xml)

    model = mujoco.MjModel.from_xml_path(str(OUT_XML))
    data = mujoco.MjData(model)
    for side, q_deg in POSE_DEG.items():
        for joint, angle in enumerate(q_deg, 1):
            data.qpos[
                model.joint(f"openarm_{side}_joint{joint}").qposadr[0]
            ] = math.radians(angle)
        for finger in ("finger_joint1", "finger_joint2"):
            data.qpos[model.joint(f"openarm_{side}_{finger}").qposadr[0]] = 0.0
    mujoco.mj_forward(model, data)

    renderer = mujoco.Renderer(model, height=720, width=1280)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    views = (
        ("actual_front", body_center + [0, 0, 0.1], 180, -18, 1.55),
        ("actual_side", body_center + [0, 0, 0.1], 110, -12, 1.55),
        ("actual_grasp", [grasp_x, grasp_y, grasp_z], 165, -5, 0.75),
        ("actual_top", body_center + [0, 0, 0.1], 180, -68, 1.3),
    )
    for name, lookat, azimuth, elevation, distance in views:
        camera.lookat[:] = lookat
        camera.azimuth = azimuth
        camera.elevation = elevation
        camera.distance = distance
        renderer.update_scene(data, camera=camera)
        Image.fromarray(renderer.render()).save(
            ROOT / "logs" / f"{name}.jpg", quality=92
        )

    print("source bounds mm:", source_min, source_max)
    print("source span mm:", source_span * 1000.0)
    print("grasp hooks m:", hooks)
    print("rack body center m:", body_center)
    print("ground z m:", ground_z)
    print("wrote:", OUT_XML)
    print("rendered: logs/actual_{front,side,grasp,top}.jpg")


if __name__ == "__main__":
    main()
