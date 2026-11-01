"""Fixed chest and body-attached wrist cameras, shared by MJCF builder and runtime."""
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

CAMERAS = ('left_wrist', 'chest', 'right_wrist')


def axes(position, target, up):
    forward = np.asarray(target, float) - position
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    camera_up = np.cross(right, forward)
    return ' '.join(f'{v:.9g}' for v in np.r_[right, camera_up])


def add_cameras(path):
    path = Path(path)
    tree = ET.parse(path)
    root = tree.getroot()
    for body in root.iter('body'):
        for camera in list(body.findall('camera')):
            if camera.get('name') in CAMERAS:
                body.remove(camera)
    chest = root.find(".//body[@name='openarm_body_link0']")
    position = np.array([.12, 0, .76])
    ET.SubElement(chest, 'camera', name='chest', pos=' '.join(map(str, position)),
                  xyaxes=axes(position, [.40, 0, .32], [0, 0, 1]), fovy='95')
    for side in ('left', 'right'):
        wrist = root.find(f".//body[@name='openarm_{side}_ee_base_link']")
        # Virtual wrist mount: look across the pinch region, keeping both
        # fingertips and the object visible instead of aiming far past them.
        position = np.array([.10, 0, -.12])
        ET.SubElement(wrist, 'camera', name=f'{side}_wrist', pos=' '.join(map(str, position)),
                      xyaxes=axes(position, [-.00143, 0, -.17], [1, 0, 0]), fovy='90')
    ET.indent(root, space='  ')
    tree.write(path, encoding='unicode')


if __name__ == '__main__':
    add_cameras(Path(__file__).with_name('openarm_v2_dual.xml'))
    teleop = Path(__file__).with_name('openarm_v2_teleop.xml')
    if teleop.exists():
        add_cameras(teleop)
