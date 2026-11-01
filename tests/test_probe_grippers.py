"""Offline limits and cleanup checks for the standalone ID8 diagnostic."""
import math
import threading
import unittest
from unittest.mock import patch
from ir_openarm.cli.probe_grippers import bounded_command, exercise
from tests.test_vr_commissioning import calibration


class ProbeGripperTests(unittest.TestCase):
    def test_stuck_motor_reference_and_effort_remain_bounded(self):
        for budget in (.4, .6, .8):
            for direction in (-1, 1):
                reference = .25
                for _ in range(200):
                    reference, cmd = bounded_command(.25, -.01, reference, .25+direction*.5, budget, .02)
                    self.assertLessEqual(abs(reference-.25), .12+1e-9)
                    self.assertLessEqual(abs(cmd[1]*(reference-.25)-cmd[2]*(-.01)+cmd[5]), budget+1e-9)

    def test_breakaway_speed_discards_position_lead_and_brakes(self):
        for dq in (-.4,.4):
            reference,cmd=bounded_command(.25,dq,.25+math.copysign(.06,dq),.5,.6,.02)
            self.assertEqual(reference,.25)
            effort=cmd[1]*(reference-.25)-cmd[2]*dq+cmd[5]
            self.assertLess(effort*dq,0.)
            self.assertLessEqual(abs(effort),.6)

    def test_reject_invalid_budget_and_interval(self):
        for budget, dt in [(1., .02), (.4, .2), (.4, 0), (.4, math.nan)]:
            with self.assertRaises(ValueError): bounded_command(0.,0.,0.,.5,budget,dt)

    def test_motion_exception_still_disables_and_never_tests_peer(self):
        class Bus:
            def __init__(self): self.enabled=[]
            def enable(self,i): self.enabled.append(i)
        buses={'left':Bus(),'right':Bus()}
        with patch('ir_openarm.cli.probe_grippers.read_gripper',return_value={'angle_rad':.25}), \
             patch('ir_openarm.cli.probe_grippers.arm_states'), \
             patch('ir_openarm.cli.probe_grippers.move',side_effect=RuntimeError('feedback lost')), \
             patch('ir_openarm.cli.probe_grippers.disable_checked',return_value={'confirmed':True}) as disable:
            with self.assertRaisesRegex(RuntimeError,'feedback lost'):
                exercise(buses,calibration(),threading.Event(),lambda r:None)
        disable.assert_called_once_with(buses['left'])
        self.assertEqual(buses['left'].enabled,[8])
        self.assertEqual(buses['right'].enabled,[])

    def test_failed_disable_prevents_retry_or_peer_enable(self):
        class Bus:
            def __init__(self): self.enabled=[]
            def enable(self,i): self.enabled.append(i)
        buses={'left':Bus(),'right':Bus()}
        with patch('ir_openarm.cli.probe_grippers.read_gripper',return_value={'angle_rad':.25}), \
             patch('ir_openarm.cli.probe_grippers.arm_states'), \
             patch('ir_openarm.cli.probe_grippers.move',return_value='stalled'), \
             patch('ir_openarm.cli.probe_grippers.disable_checked',return_value={'confirmed':False}):
            with self.assertRaisesRegex(RuntimeError,'未确认'):
                exercise(buses,calibration(),threading.Event(),lambda r:None)
        self.assertEqual(buses['left'].enabled,[8])
        self.assertEqual(buses['right'].enabled,[])


if __name__=='__main__':unittest.main()
