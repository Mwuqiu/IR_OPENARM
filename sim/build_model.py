#!/usr/bin/env python3
"""从官方 OpenArm v2.0 动力学数据生成单臂 MuJoCo MJCF。

数据来自 sim/openarm_v2_dynamics.json（由 enactic/openarm_description 的
joint_limits/joint_axes/joint_origins/inertials 合并而来，Apache-2.0）。
用官方质量/质心/惯量张量作精确动力学，不依赖 .dae 网格（MuJoCo 不支持 dae），
几何仅用于可视化近似，不参与动力学（动力学由 inertial 决定）。

生成的 MJCF：base_link 固定于 world，joint1..joint7 串联，执行器用 motor（力矩源），
便于验证重力补偿前馈。关节编号与 config/robot.json 的 motor_id 一致（joint_i → ID i）。
"""
import argparse
import copy
import json
import math
from pathlib import Path
from xml.sax.saxutils import escape

SIM_DIR = Path(__file__).resolve().parent
BUNDLE = SIM_DIR / 'openarm_v2_dynamics.json'

# bundle 是右臂数据。左臂与右臂差异（据官方 URDF）：joint1 轴与 origin_y 反号、joint6 轴反号。
LEFT_FLIP_AXIS = {'joint1', 'joint6'}
LEFT_FLIP_ORIGIN_Y = {'joint1', 'joint2'}


def apply_side(joints, side):
    """右臂 bundle → 目标臂。left 时翻转 joint1/joint6 轴、joint1 origin_y。"""
    if side == 'right':
        return joints
    j = copy.deepcopy(joints)
    for name in LEFT_FLIP_AXIS:
        for k in 'xyz':
            j[name]['axis'][k] = -j[name]['axis'][k]
    for name in LEFT_FLIP_ORIGIN_Y:
        j[name]['origin']['y'] = -j[name]['origin']['y']
    return j

# link7 无官方独立惯量（质量并入腕部），给极小占位避免无质量带关节 body
TIP_MASS = 1e-4
TIP_INERTIA = 1e-6


def fullinertia(inr):
    # MuJoCo fullinertia 顺序: ixx iyy izz ixy ixz iyz
    return f"{inr['xx']:.9g} {inr['yy']:.9g} {inr['zz']:.9g} " \
           f"{inr['xy']:.9g} {inr['xz']:.9g} {inr['yz']:.9g}"


def inertial_tag(link):
    o = link['origin']
    pos = f"{o['x']:.9g} {o['y']:.9g} {o['z']:.9g}"
    return (f'<inertial pos="{pos}" mass="{link["mass"]:.9g}" '
            f'fullinertia="{fullinertia(link["inertia"])}"/>')


def body_open(name, origin, indent):
    o = origin
    pos = f"{o['x']:.9g} {o['y']:.9g} {o['z']:.9g}"
    # rpy 官方均为 0（pitch 记为 -0）；仍按欧拉角写出以保通用
    euler = f"{o['roll']:.9g} {o['pitch']:.9g} {o['yaw']:.9g}"
    return f'{indent}<body name="{escape(name)}" pos="{pos}" euler="{euler}">'


# 夹爪参数（官方 pinch_gripper，右臂）
GRIPPER = {
    'base': {'mass': 0.52832, 'com': (-0.0067098, 0.0084073, -0.05938),
             'diag': (0.00021911, 0.00015627, 0.0001659)},
    'finger1': {'origin': (-0.00143, 0.018, -0.068), 'axis': (-1, 0, 0),
                'lower': -0.7854, 'upper': 0.0, 'mesh': 'finger_inner_mesh',
                'mass': 0.125979, 'com': (-0.012499, 0.0017659, -0.024166),
                'diag': (3.611e-05, 3.621e-05, 1.7496e-05), 'joint': 'finger_joint1'},
    'finger2': {'origin': (-0.00143, -0.018, -0.068), 'axis': (1, 0, 0),
                'lower': -0.7854, 'upper': 0.0, 'mesh': 'finger_outer_mesh',
                'mass': 0.11372, 'com': (-0.012796, -0.0020183, -0.026792),
                'diag': (3.4565e-05, 3.5306e-05, 1.6571e-05), 'joint': 'finger_joint2'},
}


def gripper_block(indent):
    """在 link7(=ee_base_link 位置) body 内生成夹爪基座网格 + 两个手指 body。"""
    g = GRIPPER
    out = []
    b = g['base']
    out.append(f'{indent}  <inertial pos="{b["com"][0]:.6g} {b["com"][1]:.6g} {b["com"][2]:.6g}" '
               f'mass="{b["mass"]:.6g}" diaginertia="{b["diag"][0]:.6g} {b["diag"][1]:.6g} '
               f'{b["diag"][2]:.6g}"/>')
    out.append(f'{indent}  <geom type="mesh" mesh="ee_base_link_mesh" material="base_mat"/>')
    for key in ('finger1', 'finger2'):
        f = g[key]
        o = f['origin']
        out.append(f'{indent}  <body name="{f["joint"]}_link" pos="{o[0]:.6g} {o[1]:.6g} {o[2]:.6g}">')
        out.append(f'{indent}    <joint name="{f["joint"]}" type="hinge" '
                   f'axis="{f["axis"][0]} {f["axis"][1]} {f["axis"][2]}" '
                   f'range="{f["lower"]:.6g} {f["upper"]:.6g}"/>')
        out.append(f'{indent}    <inertial pos="{f["com"][0]:.6g} {f["com"][1]:.6g} {f["com"][2]:.6g}" '
                   f'mass="{f["mass"]:.6g}" diaginertia="{f["diag"][0]:.6g} {f["diag"][1]:.6g} '
                   f'{f["diag"][2]:.6g}"/>')
        out.append(f'{indent}    <geom type="mesh" mesh="{f["mesh"]}" material="finger_mat"/>')
        out.append(f'{indent}  </body>')
    return out


def main(side='right'):
    with BUNDLE.open(encoding='utf-8') as f:
        data = json.load(f)
    links = data['links']
    joints = apply_side(data['joints'], side)
    jnames = [f'joint{i}' for i in range(1, 8)]
    # link 链：base_link(固定) -> link1 ... -> link7(末端占位)
    lnames = ['base_link'] + [f'link{i}' for i in range(1, 7)] + ['link7']
    out_path = SIM_DIR / f'openarm_v2_{side}.xml'

    lines = []
    lines.append(f'<mujoco model="openarm_v2_{side}">')
    lines.append('  <compiler angle="radian" autolimits="true" meshdir="."/>')
    # implicit 积分器对高刚度 PD 更稳；1ms 步长留足稳定裕度
    lines.append('  <option gravity="0 0 -9.81" integrator="implicit" timestep="0.001"/>')
    # --- 视觉设计：天空盒、地面、材质 ---
    lines.append('  <visual>')
    lines.append('    <headlight diffuse="0.35 0.35 0.35" ambient="0.3 0.3 0.3" specular="0.1 0.1 0.1"/>')
    lines.append('    <rgba haze="0.15 0.25 0.35 1"/>')
    lines.append('    <global azimuth="130" elevation="-20" offwidth="1920" offheight="1080"/>')
    lines.append('    <quality shadowsize="4096" offsamples="8"/>')
    lines.append('    <map force="0.1" zfar="30"/>')
    lines.append('  </visual>')
    lines.append('  <asset>')
    lines.append('    <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" '
                 'rgb2="0.05 0.08 0.12" width="512" height="3072"/>')
    lines.append('    <texture type="2d" name="groundplane" builtin="checker" mark="edge" '
                 'rgb1="0.2 0.3 0.4" rgb2="0.1 0.15 0.2" markrgb="0.8 0.8 0.8" '
                 'width="300" height="300"/>')
    lines.append('    <material name="groundplane" texture="groundplane" texuniform="true" '
                 'texrepeat="5 5" reflectance="0.2"/>')
    lines.append('    <material name="link" rgba="0.82 0.84 0.87 1" specular="0.5" shininess="0.5"/>')
    lines.append('    <material name="base_mat" rgba="0.2 0.22 0.25 1" specular="0.5" shininess="0.5"/>')
    lines.append('    <material name="ee_mat" rgba="0.85 0.2 0.2 1" specular="0.8" shininess="0.9"/>')
    lines.append('    <material name="finger_mat" rgba="0.15 0.16 0.18 1" specular="0.6" shininess="0.6"/>')
    # 真实网格（官方碰撞 STL，形状即真机外形；单位为米、scale 1）
    for name in ('base_link',) + tuple(f'link{i}' for i in range(1, 7)):
        lines.append(f'    <mesh name="{name}_mesh" file="meshes/{name}.stl"/>')
    # 夹爪网格（官方 pinch_gripper）
    for name in ('ee_base_link', 'finger_inner', 'finger_outer'):
        lines.append(f'    <mesh name="{name}_mesh" file="meshes/{name}.stl"/>')
    lines.append('  </asset>')
    lines.append('  <default>')
    lines.append('    <joint damping="0.1" frictionloss="0.02"/>')
    # 网格仅用于显示；动力学来自 <inertial>。关闭碰撞避免相邻连杆网格重叠产生虚假接触力。
    lines.append('    <geom material="link" contype="0" conaffinity="0"/>')
    lines.append('  </default>')
    lines.append('  <worldbody>')
    lines.append('    <light name="top" pos="0 0 3" dir="0 0 -1" directional="true" '
                 'diffuse="0.6 0.6 0.6" specular="0.2 0.2 0.2" castshadow="true"/>')
    lines.append('    <light name="side" pos="1.5 -1.5 2" dir="-0.6 0.6 -0.8" '
                 'diffuse="0.5 0.5 0.55" specular="0.3 0.3 0.3"/>')
    lines.append('    <geom name="floor" type="plane" size="0 0 0.05" material="groundplane" '
                 'pos="0 0 0" contype="1" conaffinity="1"/>')
    # 支架挪到臂后方(-x)，避免臂竖直下垂时与立柱重合；横臂把 base 悬挑到 x=0 上方
    lines.append('    <body name="mount" pos="-0.18 0 0">')
    lines.append('      <geom type="cylinder" size="0.045 0.35" pos="0 0 0.35" material="base_mat"/>')
    lines.append('      <geom type="box" size="0.09 0.04 0.035" pos="0.09 0 0.7" material="base_mat"/>')
    lines.append('    </body>')
    lines.append('    <body name="base_link" pos="0 0 0.7" euler="0 0 0">')
    lines.append(f'      {inertial_tag(links["base_link"])}')
    lines.append('      <geom type="mesh" mesh="base_link_mesh" material="base_mat"/>')

    indent = '      '
    # 依次嵌套 joint1..7
    for i, jn in enumerate(jnames, start=1):
        j = joints[jn]
        child_link = lnames[i]  # joint_i child = link_i
        indent += '  '
        lines.append(body_open(child_link, j['origin'], indent))
        ax = j['axis']
        axis = f"{ax['x']} {ax['y']} {ax['z']}"
        lim = j['limit']
        lines.append(f'{indent}  <joint name="{jn}" type="hinge" axis="{axis}" '
                     f'range="{lim["lower"]:.6g} {lim["upper"]:.6g}"/>')
        if child_link in links:
            lines.append(f'{indent}  {inertial_tag(links[child_link])}')
            lines.append(f'{indent}  <geom type="mesh" mesh="{child_link}_mesh" material="link"/>')
        else:
            # link7 = 夹爪基座 ee_base_link（固定在 joint7 末端）+ 两个手指
            lines.extend(gripper_block(indent))

    # 收尾闭合所有 body
    for i in range(len(jnames)):
        indent = '      ' + '  ' * (len(jnames) - i)
        lines.append(f'{indent}</body>')
    lines.append('    </body>')  # base_link
    lines.append('  </worldbody>')

    # 执行器：臂 7 关节力矩电机 + 夹爪 1 个位置执行器（手指开合）
    lines.append('  <actuator>')
    for jn in jnames:
        lines.append(f'    <motor name="{jn}_mot" joint="{jn}" ctrlrange="-40 40"/>')
    lines.append('    <position name="gripper_mot" joint="finger_joint1" '
                 'ctrlrange="-0.7854 0" kp="20"/>')
    lines.append('  </actuator>')
    # finger_joint2 镜像 finger_joint1（官方 mimic：对称开合）
    lines.append('  <equality>')
    lines.append('    <joint joint1="finger_joint2" joint2="finger_joint1" '
                 'polycoef="0 1 0 0 0"/>')
    lines.append('  </equality>')
    lines.append('</mujoco>')

    out_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'已生成 {out_path}')
    return out_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='生成 OpenArm v2.0 单臂 MJCF')
    parser.add_argument('--side', choices=['left', 'right'], default='right')
    args = parser.parse_args()
    main(args.side)
