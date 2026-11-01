"""Real worker camera selection and stale-frame display regression."""
import io
from pathlib import Path
import sys
import time
import unittest

import mujoco
import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'sim'))
from camera_worker import CameraWorker
from continuous_control import ContinuousDualArmVR
from vr_hud import VRHud


class WristViewsTests(unittest.TestCase):
    def test_worker_renders_selected_cameras_and_keeps_each_side_independent(self):
        sim=ContinuousDualArmVR(Path(__file__).resolve().parents[1]/'sim/vr_pick_place_config.json')
        worker=CameraWorker(sim.model_path,width=192,height=144)
        try:
            def render():
                worker.submit(sim,time.monotonic(),('left_wrist','right_wrist'))
                end=time.monotonic()+10
                while time.monotonic()<end:
                    frame=worker.poll()
                    if frame:return frame['frames']
                    self.assertIsNone(worker.error)
                    time.sleep(.02)
                self.fail('camera worker timed out')
            first=render();self.assertEqual(set(first),{'left_wrist','right_wrist'})
            for frame in first.values():self.assertEqual(Image.open(io.BytesIO(frame)).size,(192,144))
            sim.data.qpos[sim.arms['left']['q'][0]]+=.15
            second=render()
            self.assertNotEqual(first['left_wrist'],second['left_wrist'])
        finally:worker.close()

    def test_old_or_failed_frames_are_replaced_with_blank_panel(self):
        hud=VRHud();buf=io.BytesIO();Image.new('RGB',(80,60),'red').save(buf,format='JPEG')
        frames={name:buf.getvalue() for name in ('left_wrist','right_wrist')}
        viewport=mujoco.MjrRect(20,30,1920,1200)
        fresh=hud.camera_panels(viewport,frames,10.,10.1)
        stale=hud.camera_panels(viewport,frames,10.,10.6)
        failed=hud.camera_panels(viewport,frames,10.,10.1,'renderer exited')
        for index,(rect,pixels) in enumerate(fresh):
            self.assertGreater(pixels[-20,20,0],240)
            self.assertLess(stale[index][1][-20,20,0],50)
            self.assertLess(failed[index][1][-20,20,0],50)
            self.assertGreaterEqual(rect.left,viewport.left)
            self.assertLessEqual(rect.left+rect.width,viewport.left+viewport.width)


if __name__=='__main__':unittest.main()
