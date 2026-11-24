import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'sim'))
from hardware_mirror import LogTail, MirrorState, MirrorScene
from target_gizmos import draw_vr_command
from tests import test_vr_hardware as hw


def metadata(sim):
    return dict(kind='mirror_model',model_path=str(sim.model_path),
                tcp_frames={s:dict(position_m=a['tcp_offset'].tolist(),rotation=a['tcp_rotation'].tolist())
                            for s,a in sim.arms.items()})


def consume_events(state,events):
    for event in events:state.consume(json.loads(json.dumps(event)))


class HardwareMirrorTests(unittest.TestCase):
    def setUp(self):self.helper=hw.HardwareTests()

    def test_targets_equal_successful_can_commands_and_feedback_stays_independent(self):
        b=self.helper.enabled()
        for s,a in b.sim.arms.items():a['command'][0]+=.004
        self.helper.cycle(b)
        self.assertTrue(b.enabled)
        state=MirrorState();state.consume(metadata(b.sim));consume_events(state,b.events)
        now=time.monotonic();scene=MirrorScene(state.metadata)
        # Change the planner's next target after the completed CAN frame. The
        # mirror must still show the sent frame, not this unsent plan.
        b.sim.arms['left']['command'][0]+=.1
        with patch('mujoco.mj_step',side_effect=AssertionError('mirror must not integrate physics')):
            scene.update(state,now)
        self.assertTrue(scene.show_target)
        for side,s in b.sessions.items():
            for args,kwargs in s.bus.commands[-7:]:
                i=args[0];motor_q=args[3]
                self.assertAlmostEqual(scene.target.qpos[scene.q[side][i-1]],s.model[i].motor_to_joint(motor_q))
            np.testing.assert_allclose(scene.actual.qpos[scene.q[side]],
                [b.frames[side][i]['q_rad'] for i in range(1,8)])
        self.assertGreater(scene.errors['left'],0)

    def test_partial_send_and_disable_cannot_be_shown_as_new_target(self):
        b=self.helper.enabled();self.helper.cycle(b)
        state=MirrorState();state.consume(metadata(b.sim));consume_events(state,b.events)
        self.assertTrue(state.target_visible(time.monotonic()))
        before=len(b.events)
        original=b.sessions['right'].bus.control_mit
        def fail(i,*args,**kwargs):
            if i==3:raise OSError('injected CAN write failure')
            return original(i,*args,**kwargs)
        with patch.object(b.sessions['right'].bus,'control_mit',side_effect=fail):self.helper.cycle(b)
        consume_events(state,b.events[before:])
        self.assertFalse(state.target_visible(time.monotonic()))
        self.assertEqual(state.mode,'fault')
        self.assertFalse(any(r['kind']=='sample' for r in b.events[before:]))

    def test_gravity_stale_and_end_hide_position_targets(self):
        b=self.helper.enabled();self.helper.cycle(b)
        state=MirrorState();state.consume(metadata(b.sim));consume_events(state,b.events)
        self.assertFalse(state.target_visible(time.monotonic()+1))
        b.action('gravity');self.helper.cycle(b);consume_events(state,b.events)
        self.assertEqual(state.mode,'gravity');self.assertIsNone(state.targets)
        b.action('hold');self.helper.cycle(b);consume_events(state,b.events)
        self.assertTrue(state.target_visible(time.monotonic()))
        state.consume({'kind':'end'})
        self.assertFalse(state.target_visible(time.monotonic()))

    def test_disabled_feedback_moves_model_without_motor_commands(self):
        b=self.helper.create();b.sessions['left'].bus.positions[1]=.1
        self.helper.cycle(b)
        self.assertTrue(any(r['kind']=='mirror_feedback' for r in b.events))
        state=MirrorState();state.consume(metadata(b.sim));consume_events(state,b.events)
        scene=MirrorScene(state.metadata);scene.update(state,time.monotonic())
        self.assertAlmostEqual(scene.actual.qpos[scene.q['left'][0]],.1)
        self.assertFalse(scene.show_target)
        self.assertTrue(all(not s.bus.commands for s in b.sessions.values()))

    def test_tail_waits_for_complete_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'log.jsonl';path.write_bytes(b'{"kind":"end"')
            tail=LogTail(path)
            try:
                self.assertEqual(tail.read(),[])
                with path.open('ab') as out:out.write(b'}\n')
                self.assertEqual(tail.read(),[{'kind':'end'}])
            finally:tail.close()

    def test_gripper_visuals_use_each_arms_taught_endpoints(self):
        b=self.helper.enabled();self.helper.cycle(b)
        state=MirrorState();state.consume(metadata(b.sim));consume_events(state,b.events)
        state.grippers={'arms':{'left':{'closed_rad':.2,'open_rad':1.2},
                               'right':{'closed_rad':1.,'open_rad':-.5}}}
        # Left: actual open, target closed. Right has reversed motor direction.
        state.feedback['left']['8']={'angle_rad':1.2,'target_rad':.2}
        state.feedback['right']['8']={'angle_rad':-.5,'target_rad':1.}
        scene=MirrorScene(state.metadata);scene.update(state,time.monotonic())
        for side in ('left','right'):
            for i in (1,2):
                jid=scene.model.joint(f'openarm_{side}_finger_joint{i}').id
                qa=scene.model.jnt_qposadr[jid]
                self.assertGreater(abs(scene.actual.qpos[qa]),.7)
                self.assertAlmostEqual(scene.target.qpos[qa],0.)

    def test_target_tcp_uses_configured_tool_transform_and_hides_stale_overlay(self):
        b=self.helper.enabled();self.helper.cycle(b)
        meta=metadata(b.sim);meta['tcp_frames']['left']['position_m']=[.01,.02,-.14]
        state=MirrorState();state.consume(meta);consume_events(state,b.events)
        scene=MirrorScene(meta);now=time.monotonic();scene.update(state,now)
        p,r=scene.tool('left',scene.target);bid=scene.tcp['left']
        np.testing.assert_allclose(p,scene.target.xpos[bid]+scene.target.xmat[bid].reshape(3,3)@np.array([.01,.02,-.14]))
        overlay=mujoco.MjvScene(scene.model,maxgeom=100)
        scene.draw(overlay);self.assertGreater(overlay.ngeom,0)
        scene.update(state,now+1);scene.draw(overlay)
        self.assertEqual(overlay.ngeom,0)

    def test_vr_command_helper_draws_two_frames_per_side(self):
        b=self.helper.enabled()
        sim=b.sim
        poses={
            'left': {'p':[.32,.18,.55], 'r':np.eye(3).ravel().tolist()},
            'right': {'p':[.32,-.18,.55], 'r':np.eye(3).ravel().tolist()},
        }
        actual={side:sim.tcp(side) for side in ('left','right')}
        overlay=mujoco.MjvScene(sim.model,maxgeom=100)
        draw_vr_command(overlay,poses,actual)
        # 3 dim axes + 3 bright axes + sphere + label per engaged command.
        self.assertEqual(overlay.ngeom, 16)
        self.assertEqual([overlay.geoms[i].label for i in (7, 15)], ['L VR', 'R VR'])
        np.testing.assert_allclose(overlay.geoms[3].rgba[:3], [1., .16, .12], atol=.01)
        np.testing.assert_allclose(overlay.geoms[4].rgba[:3], [.15, .95, .3], atol=.01)
        np.testing.assert_allclose(overlay.geoms[0].rgba[:3], [.4, .064, .048], atol=.01)

    def test_mirror_shows_logged_vr_command_and_hides_stale_frames(self):
        b=self.helper.enabled();b.action('vr')
        self.helper.cycle(b,[hw.packet(False),hw.packet(True)])
        state=MirrorState();state.consume(metadata(b.sim));consume_events(state,b.events)
        scene=MirrorScene(state.metadata);now=time.monotonic();scene.update(state,now)
        self.assertTrue(scene.show_vr_command)
        overlay=mujoco.MjvScene(scene.model,maxgeom=100)
        scene.draw(overlay);self.assertGreaterEqual(overlay.ngeom,16)
        scene.update(state,now+1);scene.draw(overlay)
        self.assertEqual(overlay.ngeom,0)


if __name__=='__main__':unittest.main()
