import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from ir_openarm.cli.gravity_drag import GravityDragSession
from ir_openarm.cli.gravity_drag_dual import collect_dual, SIDES
from ir_openarm.identification import settings
from tests.test_identification import SyntheticBus

ROOT=Path(__file__).resolve().parents[1]

class DualDragTests(unittest.TestCase):
    def sessions(self):
        result={}
        for side in SIDES:
            config=settings(ROOT/f'config/gravity_drag_{side}.json')
            config.pop('passive_joints',None)
            result[side]=GravityDragSession(SyntheticBus(),config)
        return result

    def run_case(self,sessions,**kw):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'dual.jsonl'
            try:
                with patch('ir_openarm.cli.gravity_drag_dual.time.sleep'):
                    collect_dual(sessions,path,countdown_s=0,watch_input=False,**kw)
            finally:
                self.log=[json.loads(l) for l in path.read_text().splitlines()]

    def assert_disabled(self,sessions):
        for s in sessions.values():
            self.assertFalse(s.bus.enabled)
            self.assertEqual(set(s.bus.disables),set(range(1,8)))

    def test_cancel_sends_no_enable_or_disable(self):
        s=self.sessions()
        with self.assertRaisesRegex(RuntimeError,'cancelled'):
            self.run_case(s,confirm=lambda:'cancel')
        for x in s.values():
            self.assertFalse(x.bus.enabled);self.assertFalse(x.bus.disables)
        self.assertFalse(self.log[-1]['enable_attempted'])

    def test_second_arm_partial_enable_failure_disables_both(self):
        s=self.sessions();s['right'].bus.fail_enable=4
        with self.assertRaisesRegex(RuntimeError,'enable failed'):
            self.run_case(s,confirm=lambda:'')
        self.assert_disabled(s)
        self.assertTrue(self.log[-1]['disabled_confirmed'])

    def test_peer_validation_failure_sends_no_partial_control_frame(self):
        s=self.sessions()
        def bad(frame,scale):raise RuntimeError('right invalid torque')
        s['right'].prepare_frame=bad
        with self.assertRaisesRegex(RuntimeError,'right invalid torque'):
            self.run_case(s,confirm=lambda:'')
        self.assert_disabled(s)
        self.assertTrue(all(not x.bus.commands for x in s.values()))

    def test_one_confirmation_commands_both_then_stop_disables_both(self):
        s=self.sessions();stop=threading.Event();confirmations=[]
        old=s['right'].send_prepared
        def send(pending):old(pending);stop.set()
        s['right'].send_prepared=send
        def confirm():confirmations.append(True);return ''
        self.run_case(s,confirm=confirm,stop=stop)
        self.assertEqual(len(confirmations),1)
        self.assert_disabled(s)
        self.assertEqual(self.log[-1]['samples'],1)
        for x in s.values():
            self.assertEqual(len(x.bus.commands),7)
            self.assertTrue(all(cmd[0][0] in range(1,8) for cmd in x.bus.commands))

    def test_disable_failure_still_attempts_peer_and_reports_unconfirmed(self):
        s=self.sessions();s['right'].bus.fail_enable=4
        old=s['left'].bus.disable
        def fail(i):
            if i==1:raise RuntimeError('disable link fault')
            old(i)
        s['left'].bus.disable=fail
        with self.assertRaisesRegex(RuntimeError,'未确认双臂全失能'):
            self.run_case(s,confirm=lambda:'')
        self.assertFalse(s['right'].bus.enabled)
        self.assertFalse(self.log[-1]['disabled_confirmed'])

if __name__=='__main__':unittest.main()
