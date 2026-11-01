"""Derive the empty dual-arm scene while preserving the complete pick-place model."""
from pathlib import Path
import xml.etree.ElementTree as ET

SIM_DIR = Path(__file__).resolve().parent


def build_teleop_scene(source=SIM_DIR/'openarm_v2_dual.xml', target=SIM_DIR/'openarm_v2_teleop.xml'):
    source, target = Path(source), Path(target)
    if source.resolve() == target.resolve():
        raise ValueError('teleop output must not overwrite the pick-place scene')
    root = ET.parse(source).getroot()
    for parent in root.iter():
        for child in list(parent):
            name = child.get('name', '')
            # Keep grasp reference sites for motion diagnostics; remove task physics.
            if name.startswith('task_') and child.tag != 'site':
                parent.remove(child)
    root.set('model', 'openarm_v20_teleop')
    ET.indent(root, space='  ')
    ET.ElementTree(root).write(target, encoding='unicode')
    return target


if __name__ == '__main__':
    print(build_teleop_scene())
