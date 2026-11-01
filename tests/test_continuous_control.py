import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch, Mock

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'sim'))
from continuous_control import ContinuousDualArmVR
from ir_openarm.vr_core import rotation_vector, rotation_step
from vr_hud import hud_lines, VRHud
from offline_teleop import replay, load_records
from teleop_recording import InputRecorder
from tests.test_preview_control import Driver, frame

CONFIG = Path(__file__).resolve().parents[1]/'sim/vr_continuous_config.json'


def align(sim, recorder=None):
    driver = Driver(sim, recorder)
    for _ in range(75):driver.feed(physics=True)
    assert sim.mode == 'vr'
    return driver


def target_packet(sim, delta, rotation=None):
    p = frame(0, grip=True)
    for side in sim.arms:
        p['controllers'][side]['position'] = (np.array(p['controllers'][side]['position'])+sim.fixed_basis.T@np.asarray(delta)).tolist()
        if rotation is not None:
            r = sim.fixed_basis.T@rotation@sim.fixed_basis
            q = np.empty(4);mujoco.mju_mat2Quat(q,r.ravel())
            p['controllers'][side]['quaternion'] = np.roll(q,-1).tolist()
    return p


class ContinuousTests(unittest.TestCase):
    def test_explicit_recalibration_holds_and_requires_released_still_hands(self):
        sim=ContinuousDualArmVR(CONFIG);driver=align(sim)
        driver.feed(frame(0,grip=True),physics=True)
        driver.action('recalibrate')
        self.assertIsNone(sim.fixed_basis)
        self.assertFalse(any(a['engaged'] for a in sim.arms.values()))
        before={s:a['command'].copy() for s,a in sim.arms.items()}
        for _ in range(80):driver.feed(frame(0,yaw=.4,grip=True),physics=True)
        self.assertEqual(sim.calibration_count,1)
        for side,a in sim.arms.items():np.testing.assert_array_equal(a['command'],before[side])
        for _ in range(75):driver.feed(frame(0,yaw=.4),physics=True)
        self.assertEqual(sim.calibration_count,2)
        self.assertEqual(sim.mode,'vr')
        self.assertFalse(any(a['engaged'] for a in sim.arms.values()))

    def test_hud_installs_native_overlay_before_image_without_sidebars(self):
        sim=ContinuousDualArmVR(CONFIG);viewer=Mock()
        viewer.viewport=mujoco.MjrRect(0,0,2000,1200)
        VRHud().update(viewer,sim.status(),1.)
        self.assertEqual([call[0] for call in viewer.mock_calls],['set_texts','set_images'])

    def test_tcp_is_pinch_site_and_j7_changes_position_with_correct_jacobian(self):
        sim=ContinuousDualArmVR(CONFIG)
        for side,a in sim.arms.items():
            p,r=sim.tcp(side)
            np.testing.assert_allclose(p,sim.data.site_xpos[sim.model.site('task_'+side+'_grasp').id],atol=1e-12)
            jp,jr=sim.tcp_jacobian(side)
            self.assertAlmostEqual(np.linalg.norm(jp[:,-1]),.146,places=6)
            for i,qa in enumerate(a['q']):
                sim.data.qpos[qa]+=1e-6;mujoco.mj_forward(sim.model,sim.data)
                p1,r1=sim.tcp(side)
                np.testing.assert_allclose((p1-p)/1e-6,jp[:,i],atol=1e-6)
                np.testing.assert_allclose(rotation_vector(r1@r.T)/1e-6,jr[:,i],atol=1e-6)
                sim.data.qpos[qa]-=1e-6;mujoco.mj_forward(sim.model,sim.data)

    def test_auto_calibration_once_and_old_face_actions_do_nothing(self):
        sim=ContinuousDualArmVR(CONFIG);driver=align(sim);basis=sim.fixed_basis.copy()
        self.assertEqual(sim.calibration_count,1)
        for action in ('preview_execute','preview_mode','calibrate_neutral','calibrate_finish'):
            driver.action(action)
            self.assertFalse(sim.last_action['ok'])
            self.assertEqual(sim.mode,'vr')
            np.testing.assert_array_equal(sim.fixed_basis,basis)
        for n in range(100):driver.feed(frame(0,yaw=.8))
        self.assertEqual(sim.calibration_count,1)
        np.testing.assert_array_equal(sim.fixed_basis,basis)

    def test_both_arms_follow_without_execute_and_release_holds(self):
        sim=ContinuousDualArmVR(CONFIG);driver=align(sim)
        driver.feed(frame(0,grip=True),physics=True)
        initial={s:sim.tcp(s)[0].copy() for s in sim.arms}
        for n in range(1,91):
            p=target_packet(sim,[-.025*n/90,0,.015*n/90])
            driver.feed(p,physics=True)
        for _ in range(120):driver.feed(p,physics=True)
        for side in sim.arms:
            self.assertTrue(sim.target_checks[side]['accepted'],sim.target_checks)
            self.assertLess(np.linalg.norm(sim.tcp(side)[0]-(initial[side]+[-.025,0,.015])),.005)
            self.assertEqual(sim.status()['continuous']['arms'][side]['state'],'tracking')
        release=copy.deepcopy(p)
        for c in release['controllers'].values():c['grip']=False
        driver.feed(release,physics=True);commands={s:a['command'].copy() for s,a in sim.arms.items()}
        for _ in range(30):driver.feed(frame(0),physics=True)
        for side,a in sim.arms.items():np.testing.assert_array_equal(a['command'],commands[side])

    def test_unreachable_target_is_visible_holds_arm_and_can_be_pulled_back(self):
        sim=ContinuousDualArmVR(CONFIG);driver=align(sim);driver.feed(frame(0,grip=True),physics=True)
        command={s:a['command'].copy() for s,a in sim.arms.items()}
        p=target_packet(sim,[.2,0,.06]);driver.feed(p,physics=True)
        for side,a in sim.arms.items():
            self.assertFalse(sim.target_checks[side]['accepted'])
            self.assertEqual(sim.status()['continuous']['arms'][side]['state'],'unreachable')
            self.assertGreater(np.linalg.norm(sim.preview_targets[side][0]-sim.tcp(side)[0]),.15)
            self.assertLess(np.max(np.abs(a['command']-command[side])),.001)
        text=' '.join(line for line,color in hud_lines(sim.status()))
        self.assertIn('目标',text);self.assertIn('保持',text)
        for _ in range(10):driver.feed(target_packet(sim,[-.01,0,0]),physics=True)
        self.assertTrue(all(c['accepted'] for c in sim.target_checks.values()))

    def test_loss_requires_release_but_keeps_calibration_epoch_reset_recalibrates(self):
        sim=ContinuousDualArmVR(CONFIG);driver=align(sim);basis=sim.fixed_basis.copy()
        driver.feed(frame(0,grip=True));sim.connection_lost()
        driver.feed(frame(0,grip=True))
        self.assertFalse(any(a['engaged'] for a in sim.arms.values()))
        np.testing.assert_array_equal(basis,sim.fixed_basis)
        driver.feed(frame(0));driver.feed(frame(0,grip=True))
        self.assertTrue(all(a['engaged'] for a in sim.arms.values()))
        driver.feed(frame(0,grip=True,epoch=1));self.assertIsNone(sim.fixed_basis)
        self.assertFalse(any(a['engaged'] for a in sim.arms.values()))
        for _ in range(75):driver.feed(frame(0,epoch=1))
        self.assertEqual(sim.calibration_count,2)

    def test_trigger_release_before_rearm_proportional_close_open_and_loss_hold(self):
        sim=ContinuousDualArmVR(CONFIG);driver=align(sim)
        pressed=frame(0,grip=True)
        for c in pressed['controllers'].values():c['trigger']=1.
        for _ in range(20):driver.feed(pressed,physics=True)
        self.assertFalse(any(sim.trigger_ready.values()))
        self.assertTrue(all(sim.gripper_opening(s)>.95 for s in sim.arms))
        driver.feed(frame(0,grip=True),physics=True)
        self.assertTrue(all(sim.trigger_ready.values()))
        half=copy.deepcopy(pressed)
        for c in half['controllers'].values():c['trigger']=.5
        for _ in range(90):driver.feed(half,physics=True)
        for side in sim.arms:self.assertAlmostEqual(sim.gripper_opening(side),.5,delta=.03)
        for _ in range(90):driver.feed(pressed,physics=True)
        self.assertTrue(all(sim.gripper_opening(s)<.03 for s in sim.arms))
        for _ in range(90):driver.feed(frame(0,grip=True),physics=True)
        self.assertTrue(all(sim.gripper_opening(s)>.97 for s in sim.arms))
        driver.feed(half,physics=True);sim.connection_lost()
        goal=sim.gripper_goals.copy()
        for _ in range(20):driver.feed(pressed,physics=True)
        self.assertFalse(any(sim.trigger_ready.values()))
        for side in sim.arms:self.assertAlmostEqual(sim.gripper_goals[side],goal[side],delta=.03)

    def test_record_and_replay_new_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'input.jsonl';rec=InputRecorder(path)
            sim=ContinuousDualArmVR(CONFIG);driver=align(sim,rec)
            driver.feed(frame(0,grip=True),physics=True)
            for _ in range(70):driver.feed(target_packet(sim,[-.015,0,0]),physics=True)
            rec.close();meta=json.loads(path.read_text().splitlines()[0])
            out=Path(tmp)/'trace.jsonl'
            result=replay(load_records(path),CONFIG,out,duration=driver.n/60,initial_state=meta)
            self.assertEqual(result['mode_at_end'],'vr')
            self.assertIsNotNone(result['continuous'])
            self.assertEqual(result['continuous']['arms']['left']['state'],'tracking')

    def test_input_pause_and_model_clearance_keep_motion_and_grippers_stopped(self):
        sim=ContinuousDualArmVR(CONFIG);driver=align(sim)
        driver.feed(frame(0,grip=True),physics=True)
        driver.action('input_pause')
        driver.feed(frame(0,grip=True),physics=True)
        self.assertFalse(any(a['engaged'] for a in sim.arms.values()))
        self.assertFalse(any(sim.trigger_ready.values()))
        driver.feed(frame(0));driver.feed(frame(0,grip=True))
        before={s:sim.data.qpos[a['q']].copy() for s,a in sim.arms.items()}
        with patch.object(sim.clearance,'minimum',return_value=.001):
            driver.feed(target_packet(sim,[-.01,0,0]))
        for side,a in sim.arms.items():
            np.testing.assert_array_equal(a['command'],before[side])
            self.assertIn('间隙',sim.target_checks[side]['reason'])
        self.assertFalse(any(sim.trigger_ready.values()))

    def test_corner_panel_contains_calibration_tracking_gripper_and_unreachable(self):
        sim=ContinuousDualArmVR(CONFIG);hud=VRHud()
        self.assertIn('首次校准',' '.join(s for s,c in hud_lines(sim.status())))
        d=align(sim);d.feed(frame(0,grip=True));d.feed(target_packet(sim,[.2,0,.06]))
        lines=' '.join(s for s,c in hud_lines(sim.status()))
        self.assertIn('目标受限',lines);self.assertIn('夹爪开度',lines)
        self.assertIn('A/B/X/Y 无动作',lines)
        image=hud.render(sim.status());self.assertEqual(image.width,440)


if __name__=='__main__':unittest.main()
