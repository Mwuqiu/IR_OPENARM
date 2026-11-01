#!/usr/bin/env python3
"""把官方 OpenArm v2.0 双臂 URDF 转成带场景的 MuJoCo MJCF。

官方 URDF 外形/安装/左右朝向都是对的，但 visual 网格是 .dae（MuJoCo 不支持），
这里把 dae 换成同形的 .stl、package:// 换成本地绝对路径，用 MuJoCo 编译 URDF，
再注入天空盒/地面/光照与各关节执行器，导出 sim/openarm_v2_dual.xml。

关节名沿用官方：openarm_left_joint1..7 / openarm_right_joint1..7 + 夹爪 finger_joint。
示教镜像只驱动/读取左臂，右臂静止。
"""
import os
import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco

DESC = Path('/Users/wuqiu/Downloads/openarm_description')
URDF = DESC / 'assets/robot/openarm_v2.0/urdf/example/v2.urdf'
SIM_DIR = Path(__file__).resolve().parent
OUT = SIM_DIR / 'openarm_v2_dual.xml'


def prepare_urdf():
    """读官方 URDF，dae→stl、package→绝对路径，注入 <mujoco> 编译选项，返回文本。"""
    text = URDF.read_text(encoding='utf-8')
    # visual 的 .dae 换成同名/同位 .stl（连杆用 collision 版，body 用 visual 版 stl）
    def repl(m):
        path = m.group(1)
        if path.endswith('.dae'):
            col = path.replace('/visual/', '/collision/').replace('.dae', '.stl')
            vis = path.replace('.dae', '.stl')
            abs_col = str(DESC / col.replace('package://openarm_description/', ''))
            abs_vis = str(DESC / vis.replace('package://openarm_description/', ''))
            chosen = abs_col if os.path.exists(abs_col) else abs_vis
        else:
            chosen = str(DESC / path.replace('package://openarm_description/', ''))
        return f'filename="{chosen}"'
    text = re.sub(r'filename="([^"]+)"', repl, text)
    # 注入 MuJoCo 编译扩展：自动处理惯量、把 visual 网格也作为几何
    inject = ('<mujoco><compiler balanceinertia="true" '
              'discardvisual="false" fusestatic="false"/></mujoco>')
    text = text.replace('</robot>', inject + '\n</robot>')
    tmp = SIM_DIR / '_dual_tmp.urdf'
    tmp.write_text(text, encoding='utf-8')
    return tmp


def main():
    tmp = prepare_urdf()
    model = mujoco.MjModel.from_xml_path(str(tmp))
    # 先存出 MuJoCo 生成的 MJCF
    raw = SIM_DIR / '_dual_raw.xml'
    mujoco.mj_saveLastXML(str(raw), model)
    tree = ET.parse(raw)
    root = tree.getroot()

    # 关闭所有几何碰撞（纯显示；动力学来自 inertial）
    root.find('compiler').set('meshdir', '')  # 已是绝对路径
    opt = root.find('option')
    if opt is None:
        opt = ET.SubElement(root, 'option')
    opt.set('gravity', '0 0 -9.81')
    opt.set('integrator', 'implicit')
    opt.set('timestep', '0.001')  # 1ms，高刚度 PD 稳定（2ms 会发散）

    default = root.find('default')
    if default is None:
        default = ET.Element('default')
        root.insert(0, default)
    g = default.find('geom')
    if g is None:
        g = ET.SubElement(default, 'geom')
    g.set('contype', '0')
    g.set('conaffinity', '0')
    # URDF 关节 damping/armature 为 0，高刚度 PD 会振荡；补默认阻尼与转子惯量
    jd = default.find('joint')
    if jd is None:
        jd = ET.SubElement(default, 'joint')
    jd.set('damping', '0.5')
    jd.set('armature', '0.01')

    # 注入场景资产：天空盒、地面、光照
    asset = root.find('asset')
    if asset is None:
        asset = ET.SubElement(root, 'asset')
    ET.SubElement(asset, 'texture', {'type': 'skybox', 'builtin': 'gradient',
                  'rgb1': '0.3 0.5 0.7', 'rgb2': '0.05 0.08 0.12',
                  'width': '512', 'height': '3072'})
    ET.SubElement(asset, 'texture', {'type': '2d', 'name': 'groundplane',
                  'builtin': 'checker', 'mark': 'edge', 'rgb1': '0.2 0.3 0.4',
                  'rgb2': '0.1 0.15 0.2', 'markrgb': '0.8 0.8 0.8',
                  'width': '300', 'height': '300'})
    ET.SubElement(asset, 'material', {'name': 'groundplane', 'texture': 'groundplane',
                  'texuniform': 'true', 'texrepeat': '5 5', 'reflectance': '0.2'})

    wb = root.find('worldbody')
    ET.SubElement(wb, 'light', {'name': 'top', 'pos': '0 0 3', 'dir': '0 0 -1',
                  'directional': 'true', 'diffuse': '0.6 0.6 0.6', 'castshadow': 'true'})
    ET.SubElement(wb, 'light', {'name': 'side', 'pos': '1.5 -1.5 2',
                  'dir': '-0.6 0.6 -0.8', 'diffuse': '0.5 0.5 0.55'})
    ET.SubElement(wb, 'geom', {'name': 'floor', 'type': 'plane', 'size': '0 0 0.05',
                  'material': 'groundplane', 'pos': '0 0 0',
                  'contype': '1', 'conaffinity': '1'})

    # 给每个 revolute 关节加力矩执行器（示教时只读，不用；留作后续控制）
    act = root.find('actuator')
    if act is None:
        act = ET.SubElement(root, 'actuator')
    for j in root.iter('joint'):
        name = j.get('name')
        if name and ('joint' in name):
            ET.SubElement(act, 'motor', {'name': name + '_mot', 'joint': name,
                          'ctrlrange': '-50 50'})

    # Bundle meshes next to the canonical model so normal runtime is portable.
    for mesh in root.findall('./asset/mesh'):
        source = Path(mesh.get('file'))
        relative = source.relative_to(DESC / 'assets')
        destination = SIM_DIR / 'assets' / 'openarm_v2' / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        mesh.set('file', destination.relative_to(SIM_DIR).as_posix())

    tree.write(OUT, encoding='unicode')
    from build_task_scene import add_task_scene
    add_task_scene(OUT)
    # 清理临时文件
    tmp.unlink(missing_ok=True)
    raw.unlink(missing_ok=True)
    # 验证可加载
    m2 = mujoco.MjModel.from_xml_path(str(OUT))
    print(f'已生成 {OUT}')
    print(f'  关节数 njnt={m2.njnt}  网格 nmesh={m2.nmesh}  执行器 nu={m2.nu}')
    return OUT


if __name__ == '__main__':
    main()
