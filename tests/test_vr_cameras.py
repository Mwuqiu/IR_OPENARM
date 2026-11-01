"""Camera mounting, builder persistence and three independent HTTPS streams."""
import sys
import tempfile
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

if sys.version_info < (3, 12):
    raise unittest.SkipTest('Use .venv-sim Python 3.12')
import mujoco
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'sim'))
from cameras import CAMERAS, add_cameras
from ir_openarm.vr_core import DualArmVR
from ir_openarm.vr_server import BrowserBridge


class CameraTests(unittest.TestCase):
    def test_wrist_camera_moves_only_with_its_arm(self):
        s = DualArmVR()
        m, d = s.model, s.data
        for name, parent in [('chest', 'openarm_body_link0'), ('left_wrist', 'openarm_left_ee_base_link'), ('right_wrist', 'openarm_right_ee_base_link')]:
            self.assertEqual(m.cam_bodyid[m.camera(name).id], m.body(parent).id)
        before = d.cam_xpos.copy()
        rotations = d.cam_xmat.copy()
        d.qpos[s.arms['left']['q'][1]] += .3
        mujoco.mj_forward(m, d)
        for name in ('chest', 'right_wrist'):
            i = m.camera(name).id
            np.testing.assert_allclose(d.cam_xpos[i], before[i])
            np.testing.assert_allclose(d.cam_xmat[i], rotations[i])
        i = m.camera('left_wrist').id
        self.assertGreater(np.linalg.norm(d.cam_xpos[i] - before[i]), .01)
        self.assertGreater(np.linalg.norm(d.cam_xmat[i] - rotations[i]), .1)

    def test_camera_builder_is_idempotent(self):
        source = Path(__file__).resolve().parents[1] / 'sim/openarm_v2_dual.xml'
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / 'model.xml'
            target.write_text(source.read_text())
            add_cameras(target)
            first = target.read_text()
            add_cameras(target)
            self.assertEqual(target.read_text(), first)
            names = [c.get('name') for c in ET.parse(target).iter('camera')]
            for name in CAMERAS:
                self.assertEqual(names.count(name), 1)

    def test_three_stream_routes_and_unready_frame(self):
        from websockets.http11 import Request
        from websockets.datastructures import Headers
        from websockets.asyncio.server import ServerConnection
        from websockets.server import ServerProtocol
        # Exercise routing with the real websockets response constructor.
        class Connection:
            protocol = ServerProtocol()
            respond = ServerConnection.respond
        bridge = BrowserBridge()
        self.assertFalse(bridge.camera_requested(1.))
        connection = Connection()
        for name in CAMERAS:
            path = f'/cameras/{name}.jpg'
            self.assertEqual(bridge.request(connection, Request(path, Headers())).status_code, 503)
        stamp=bridge.last_camera_request
        self.assertTrue(bridge.camera_requested(stamp+.5))
        self.assertFalse(bridge.camera_requested(stamp+2.01))
        bridge.camera_frames = {name: b'jpeg-' + name.encode() for name in CAMERAS}
        bridge.frame_jpeg = bridge.camera_frames['chest']
        for name in CAMERAS:
            response = bridge.request(connection, Request(f'/cameras/{name}.jpg', Headers()))
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.headers['Content-Type'], 'image/jpeg')
            self.assertEqual(response.body, b'jpeg-' + name.encode())
        self.assertEqual(bridge.request(connection, Request('/frame.jpg', Headers())).body, b'jpeg-chest')
        self.assertEqual(bridge.request(connection, Request('/cameras/unknown.jpg', Headers())).status_code, 404)


if __name__ == '__main__':
    unittest.main()
