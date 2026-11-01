import json
from pathlib import Path
import signal
import tempfile
import threading
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import ir_openarm.cli.probe_grasp_lift as probe


class EmptyLiftTests(unittest.TestCase):
    def test_sampling_does_not_extrapolate_and_stops_at_endpoints(self):
        plan = dict(times_s=[0.,2.],command_q_rad=[np.zeros((2,7)),np.ones((2,7))])
        for t,expected in ((-1,0),(0,0),(2,1),(3,1)):
            q,v=probe.sample_plan(plan,t)
            np.testing.assert_allclose(q,expected)
            np.testing.assert_allclose(v,0)
        q,v=probe.sample_plan(plan,1)
        np.testing.assert_allclose(q,.5)
        np.testing.assert_allclose(v,.5)

    def test_sigterm_and_ctrl_c_request_cleanup_and_restore_handlers(self):
        for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP):
            stop=threading.Event();old=signal.getsignal(sig)
            with probe.stop_signals(stop):
                signal.raise_signal(sig)
                self.assertTrue(stop.is_set())
            self.assertEqual(signal.getsignal(sig),old)

    def test_partial_enable_exception_still_disables(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'config').mkdir()
            for name in ('vr_hardware.json','dual_arm_ports.json'):
                (root/'config'/name).write_text('{}')
            frames={a:{i:dict(q_rad=0.,dq_rad_s=0.,state_code=0) for i in range(1,8)} for a in probe.SIDES}
            backend=MagicMock();backend.frames=frames;backend.fault=None
            backend.enable.side_effect=RuntimeError('injected partial enable failure')
            backend.disable.return_value=True
            bus=MagicMock();bus.inspect.return_value=dict(connected=True,state_code=0)
            session=MagicMock();session.bus=bus
            plan=dict(summary=dict(duration_s=1),initial_recovery=dict(before=np.zeros((2,7)).tolist(),after=np.zeros((2,7)).tolist()))
            stop=threading.Event();stop.wait=MagicMock(return_value=False)
            with patch.object(probe,'config_dir',lambda:root/'config'),patch.object(probe,'logs_dir',lambda:root/'logs'),\
                 patch.object(probe.sys,'argv',['probe','--empty']),\
                 patch.object(probe.sys.stdin,'isatty',return_value=False),\
                 patch.object(probe.threading,'Event',return_value=stop),\
                 patch.object(probe,'prepare_plan',return_value=plan),\
                 patch('serial.tools.list_ports.comports',return_value=[]),\
                 patch('ir_openarm.ports.resolve_dual_ports',return_value={a:dict(device='fake') for a in probe.SIDES}),\
                 patch('ir_openarm.bus.OpenArmBus'),\
                 patch('ir_openarm.drag_session.GravityDragSession',return_value=session),\
                 patch('ir_openarm.identification.settings',return_value={}),\
                 patch('ir_openarm.vr_tracking_profile.load_tracking_profile',return_value=(dict(requested_hz=60),dict(status_poll_interval_s=.001))),\
                 patch('ir_openarm.vr_tracking_profile.tracking_backend',return_value=backend),\
                 patch('ir_openarm.mirror_process.start_mirror',return_value=None):
                self.assertEqual(probe.main(),2)
            backend.disable.assert_called_once_with('empty lift local exit')
            result=json.loads(next(root.glob('logs/grasp_lift_empty/*/result.json')).read_text())
            self.assertTrue(result['enable_attempted'])
            self.assertTrue(result['disabled_confirmed'])
            self.assertFalse(result['completed'])


if __name__=='__main__':unittest.main()
