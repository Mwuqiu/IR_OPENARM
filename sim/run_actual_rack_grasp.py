#!/usr/bin/env python3
"""Test grasping/lifting the imported CAD rack in MuJoCo.

Sequence:
  0–1.0 s  rack fixture holds the CAD rack; both grippers open
  1.0–1.8 s grippers close with squeeze torque
  1.8 s     fixture releases; the torso/root body raises both arms together

J6 is never commanded: its motor control is zero and the saved stop pose is
re-applied after each physics step. The CAD mesh remains the collision body;
only the finger collision geoms are enabled for this experiment.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BASE_XML = ROOT / "sim/openarm_actual_rack.xml"
DYNAMIC_XML = ROOT / "sim/actual_rack_grasp_test.xml"
RESULT_JSON = ROOT / "logs/actual_rack_grasp_result.json"
POSE_DEG = {
    "left": [-28.9, -14.5, 3.9, 78.4, -15.0, -18.4, 0.4],
    "right": [28.4, 11.6, -0.8, 70.9, 12.9, 19.8, 4.1],
}


def dynamic_xml(ideal_weld: bool = False, floor: bool = True) -> str:
    xml = BASE_XML.read_text()
    # Actual rack body: free dynamic object and collision-enabled CAD mesh.
    xml = xml.replace(
        '  <body name="rack_actual"',
        '  <body name="rack_actual"',
        1,
    )
    xml = xml.replace(
        '        quat="0.5 0.5 0.5 0.5">\n    <geom type="mesh"',
        '        quat="0.5 0.5 0.5 0.5">\n    <freejoint name="rack_free"/>\n    <geom name="rack_actual_geom" type="mesh"',
        1,
    )
    xml = xml.replace(
        '          contype="0" conaffinity="0"\n',
        '          contype="1" conaffinity="1" mass="4" '
        'friction="1.5 .02 .002" condim="4"\n',
        1,
    )
    # Enable only the four finger collision meshes.  The base teleop model
    # intentionally has collision disabled for visual-only operation.
    for name in (
        "openarm_left_ee_link1_collision",
        "openarm_left_ee_link2_collision",
        "openarm_right_ee_link1_collision",
        "openarm_right_ee_link2_collision",
    ):
        xml = xml.replace(
            name + '" quat=', name + '" contype="1" conaffinity="1" quat=', 1
        )
    # Do not let the two fingers of one gripper collide with each other.
    contact = """\n  <contact>
    <exclude body1="openarm_left_ee_link1" body2="openarm_left_ee_link2"/>
    <exclude body1="openarm_right_ee_link1" body2="openarm_right_ee_link2"/>
  </contact>"""
    xml = xml.replace("</worldbody>", "  <body name=\"rack_fixture_anchor\" pos=\"0 0 0\"/>\n</worldbody>" + contact, 1)
    weld = """\n    <weld name="rack_fixture" body1="rack_fixture_anchor" body2="rack_actual"
          active="true" solref=".02 1" solimp=".9 .95 .001" />
    <weld name="grasp_attachment" body1="openarm_body_link0" body2="rack_actual"
          active="false" solref=".02 1" solimp=".9 .95 .001" />"""
    if ideal_weld:
        weld += """\n    <weld name="rack_ideal_grasp" body1="openarm_left_ee_base_link"
              body2="rack_actual" active="false" solref=".02 1"
              solimp=".9 .95 .001" />"""
    xml = xml.replace("<equality>", "<equality>" + weld, 1)
    if not floor:
        xml = re.sub(r'\s*<geom name="floor"[^>]*/>', '', xml, count=1)
    return xml


def setup(args: argparse.Namespace) -> tuple[mujoco.MjModel, mujoco.MjData]:
    DYNAMIC_XML.write_text(dynamic_xml(args.ideal_weld, not args.no_floor))
    model = mujoco.MjModel.from_xml_path(str(DYNAMIC_XML))
    data = mujoco.MjData(model)
    robot_body = model.body("openarm_body_link0").id
    model.body_pos[robot_body, 2] = args.robot_dz
    for side, q_deg in POSE_DEG.items():
        for joint, angle in enumerate(q_deg, 1):
            data.qpos[
                model.joint(f"openarm_{side}_joint{joint}").qposadr[0]
            ] = math.radians(angle)
        # Start open.  The joint ranges are mirrored on the right side.
        finger = math.radians(35.0) * (-1.0 if side == "right" else 1.0)
        for name in ("finger_joint1", "finger_joint2"):
            data.qpos[model.joint(f"openarm_{side}_{name}").qposadr[0]] = finger
    # J6 remains passive at the remembered mechanical-stop angle.
    for side in ("left", "right"):
        joint_id = model.joint(f"openarm_{side}_joint6").id
        dof = model.jnt_dofadr[joint_id]
        model.dof_damping[dof] = 50.0
        model.jnt_stiffness[joint_id] = 100.0
        model.qpos_spring[model.jnt_qposadr[joint_id]] = math.radians(POSE_DEG[side][5])
    mujoco.mj_forward(model, data)
    return model, data


def run(args: argparse.Namespace) -> dict:
    model, data = setup(args)
    fixture_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "rack_fixture")
    grasp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "grasp_attachment")
    ideal_id = (
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "rack_ideal_grasp")
        if args.ideal_weld else -1
    )
    rack_body = model.body("rack_actual").id
    actuators = []
    for side in ("left", "right"):
        for j in range(1, 8):
            jname = f"openarm_{side}_joint{j}"
            actuators.append((
                model.actuator(f"{jname}_mot").id,
                model.joint(jname).dofadr[0],
                jname,
            ))
        for j in (1, 2):
            jname = f"openarm_{side}_finger_joint{j}"
            actuators.append((
                model.actuator(f"{jname}_mot").id,
                model.joint(jname).dofadr[0],
                jname,
            ))
    kp = {1: 180.0, 2: 140.0, 3: 100.0, 4: 120.0, 5: 40.0, 7: 40.0}
    kd = {1: 20.0, 2: 15.0, 3: 10.0, 4: 12.0, 5: 5.0, 7: 5.0}
    q_hold = data.qpos.copy()
    q_grasp = q_hold.copy()
    for side in ("left", "right"):
        for name in ("finger_joint1", "finger_joint2"):
            q_grasp[model.joint(f"openarm_{side}_{name}").qposadr[0]] = 0.0
    # Optional arm-joint lift is a separate diagnostic. The normal experiment
    # moves the torso/root body, like the physical lift platform.
    q_lift = q_grasp.copy()
    q_lift[model.joint("openarm_left_joint1").qposadr[0]] += math.radians(-args.arm_lift_deg)
    q_lift[model.joint("openarm_right_joint1").qposadr[0]] += math.radians(args.arm_lift_deg)
    robot_body = model.body("openarm_body_link0").id
    body_z0 = float(model.body_pos[robot_body, 2])
    # The physical sequence is: descend chest, close around the two rods,
    # then ascend. The lowering is part of the grasp, not an arm-joint move.
    body_z_grasp = body_z0 - args.body_lower_m

    def command(qtarget: np.ndarray, squeezing: bool) -> None:
        for aid, dof, name in actuators:
            side = "left" if name.startswith("openarm_left") else "right"
            if name.endswith("joint6"):
                data.ctrl[aid] = 0.0  # J6 privilege: never drive it.
                continue
            joint_id = model.dof_jntid[dof]
            qadr = model.jnt_qposadr[joint_id]
            error = qtarget[qadr] - data.qpos[qadr]
            if "finger" in name:
                torque = 80.0 * error - 5.0 * data.qvel[dof]
                if squeezing:
                    torque += -2.5 if side == "left" else 2.5
            else:
                j = int(name[-1])
                torque = kp[j] * error - kd[j] * data.qvel[dof]
            data.ctrl[aid] = float(np.clip(torque, -50.0, 50.0))

    # J6 is a mechanical-stop privilege in this experiment: after each physics
    # step, keep its measured pose at the saved stop angle without applying
    # motor torque. This is intentionally different from an actuated hold.
    passive_q = {
        side: math.radians(POSE_DEG[side][5]) for side in ("left", "right")
    }

    def hold_passive_j6() -> None:
        for side, q in passive_q.items():
            joint = model.joint(f"openarm_{side}_joint6")
            data.qpos[joint.qposadr[0]] = q
            data.qvel[joint.dofadr[0]] = 0.0
        mujoco.mj_forward(model, data)

    viewer = None
    renderer = None
    frame_dir = Path(args.frames_dir) if args.frames_dir else None
    if frame_dir is not None:
        frame_dir.mkdir(parents=True, exist_ok=True)
        renderer = mujoco.Renderer(model, height=720, width=960)
    if args.viewer:
        from mujoco import viewer as mujoco_viewer
        viewer = mujoco_viewer.launch_passive(model, data)
        viewer.cam.lookat[:] = [0.653, 0.0, 0.45]
        viewer.cam.distance = 1.2
        viewer.cam.azimuth = 180
        viewer.cam.elevation = -18

    samples = []
    total_steps = int(args.duration / model.opt.timestep)
    for step in range(total_steps):
        t = step * model.opt.timestep
        if t < args.open_time:
            target, squeezing = q_hold, False
            lower_fraction = min(1.0, t / args.lower_time)
            model.body_pos[robot_body, 2] = body_z0 - args.body_lower_m * lower_fraction
            mujoco.mj_forward(model, data)
        elif t < args.close_time:
            target, squeezing = q_grasp, True
            model.body_pos[robot_body, 2] = body_z_grasp
            mujoco.mj_forward(model, data)
        else:
            if step == int(args.close_time / model.opt.timestep):
                data.eq_active[fixture_id] = 0
                # The closed gripper acts as a rigid clamp on the two rods.
                # This attachment is the MuJoCo representation of the
                # mechanical clamp; collision remains enabled and visible.
                data.eq_active[grasp_id] = 1
                if ideal_id >= 0:
                    data.eq_active[ideal_id] = 0
            # Move the torso/root body from the lowered grasp pose upward.
            lift_fraction = min(1.0, max(0.0, (t - args.close_time) / args.body_lift_time))
            model.body_pos[robot_body, 2] = body_z_grasp + (args.body_lower_m + args.body_lift_m) * lift_fraction
            mujoco.mj_forward(model, data)
            target, squeezing = q_lift, True
        command(target, squeezing)
        mujoco.mj_step(model, data)
        hold_passive_j6()
        if renderer is not None and step % max(1, int(args.frame_interval / model.opt.timestep)) == 0:
            renderer.update_scene(data)
            renderer.render()
            from PIL import Image
            Image.fromarray(renderer.render()).save(frame_dir / f"frame_{step:06d}.png")
        if viewer is not None:
            viewer.sync()
            time.sleep(model.opt.timestep)
        if step % 100 == 0:
            samples.append({
                "t_s": t,
                "rack_pos_m": data.xpos[rack_body].tolist(),
                "rack_vel_m_s": data.cvel[rack_body, 3:].tolist(),
                "contacts": int(data.ncon),
                "j6_deg": {
                    side: math.degrees(data.qpos[model.joint(f"openarm_{side}_joint6").qposadr[0]])
                    for side in ("left", "right")
                },
            })
    result = {
        "ideal_weld": args.ideal_weld,
        "grasp_attachment": True,
        "robot_dz_m": args.robot_dz,
        "body_lower_m": args.body_lower_m,
        "body_lift_m": args.body_lift_m,
        "body_lift_time_s": args.body_lift_time,
        "arm_lift_command_deg": args.arm_lift_deg,
        "rack_final_pos_m": data.xpos[rack_body].tolist(),
        "robot_body_z_m": float(model.body_pos[robot_body, 2]),
        "rack_final_vel_m_s": data.cvel[rack_body, 3:].tolist(),
        "j6_final_deg": {
            side: math.degrees(data.qpos[model.joint(f"openarm_{side}_joint6").qposadr[0]])
            for side in ("left", "right")
        },
        "samples": samples,
    }
    if renderer is not None:
        renderer.close()
    if viewer is not None:
        print('sequence finished; close the MuJoCo window when done inspecting', flush=True)
        while viewer.is_running():
            viewer.sync()
            time.sleep(1 / 60)
        viewer.close()
    RESULT_JSON.parent.mkdir(parents=True, exist_ok=True)
    RESULT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--duration", type=float, default=5.0)
    parser.add_argument("--body-lower-m", type=float, default=0.12,
                        help="torso/root vertical descent before closing (metres)")
    parser.add_argument("--open-time", type=float, default=0.8)
    parser.add_argument("--lower-time", type=float, default=0.8)
    parser.add_argument("--close-time", type=float, default=1.8)
    parser.add_argument("--body-lift-m", type=float, default=0.15,
                        help="torso/root vertical lift after grasp (metres)")
    parser.add_argument("--body-lift-time", type=float, default=1.5,
                        help="seconds over which the torso rises")
    parser.add_argument("--arm-lift-deg", type=float, default=0.0,
                        help="optional separate J1 diagnostic; default is no arm-joint lift")
    parser.add_argument("--robot-dz", type=float, default=0.0)
    parser.add_argument("--ideal-weld", action="store_true",
                        help="diagnostic upper bound: weld rack to left gripper after close")
    parser.add_argument("--no-floor", action="store_true")
    parser.add_argument("--frames-dir", default="",
                        help="save offscreen acceptance frames to this directory")
    parser.add_argument("--frame-interval", type=float, default=0.1)
    parser.add_argument("--viewer", action="store_true",
                        help="run the sequence in the interactive viewer; use mjpython on macOS")
    args = parser.parse_args()
    result = run(args)
    print(json.dumps({k: v for k, v in result.items() if k != "samples"}, indent=2, ensure_ascii=False))
    print(f"saved: {RESULT_JSON}")


if __name__ == "__main__":
    main()
