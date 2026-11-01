"""Startup fault handling through the CLI loop, without devices or servers."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import ir_openarm.cli.vr_real as vr_real
from ir_openarm.paths import config_dir
_cfg = config_dir()


class StartupTests(unittest.TestCase):
    def test_feedback_fault_exits_before_authorization_or_enable(self):
        for during_countdown in (False, True):
            with self.subTest(during_countdown=during_countdown), tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);(root/'config').mkdir()
                for name in ('vr_hardware.json','dual_arm_ports.json'):
                    (root/'config'/name).write_bytes((_cfg/name).read_bytes())
                backend=MagicMock(enabled=False,fault=None,disable_confirmed=True)
                backend.status.side_effect=lambda:{}
                def fault(*args,**kwargs):backend.fault='right: J7: no fresh feedback'
                backend.cycle.side_effect=fault
                bridge=MagicMock(pairing_token='test-only-token',pairing_code='000000',owner=None)
                bridge.take_hardware_stop.return_value=None
                bridge.drain.return_value=[];bridge.hardware_stop.is_set.return_value=False
                confirmed,shutdown=threading.Event(),threading.Event()
                if during_countdown:confirmed.set()
                output=io.StringIO()
                with contextlib.ExitStack() as stack:
                    patches=[
                        patch.object(vr_real,'config_dir',lambda:root/'config'),
                        patch.object(vr_real,'logs_dir',lambda:root/'logs'),
                        patch('sys.argv',['vr_real.py','--no-mirror']),
                        patch.object(vr_real,'fingerprint',return_value={}),
                        patch.object(vr_real,'settings',return_value={}),
                        patch.object(vr_real.list_ports,'comports',return_value=[]),
                        patch.object(vr_real,'resolve_dual_ports',return_value={s:{'device':'fake'} for s in ('left','right')}),
                        patch.object(vr_real,'OpenArmBus',side_effect=lambda *a,**kw:contextlib.nullcontext(object())),
                        patch.object(vr_real,'GravityDragSession',return_value=SimpleNamespace(model={
                            i:SimpleNamespace(direction=1,offset_rad=0.,lower_rad=-2.,upper_rad=2.)
                            for i in range(1,8)})),
                        patch.object(vr_real,'DualArmVR',return_value=SimpleNamespace(config={})),
                        patch.object(vr_real,'DualHardwareVR',return_value=backend),
                        patch.object(vr_real,'BrowserBridge',return_value=bridge),
                        patch.object(vr_real,'local_ip',return_value='127.0.0.1'),
                        patch.object(vr_real.threading,'Event',side_effect=[confirmed,shutdown]),
                        patch.object(vr_real.threading,'Thread'),
                        patch('ir_openarm.mirror_process.model_metadata',return_value={}),
                        patch('ir_openarm.commissioning.runtime.metrology',return_value={}),
                        patch('ir_openarm.commissioning.routing.route',return_value=[]),
                        contextlib.redirect_stdout(output)]
                    for item in patches:stack.enter_context(item)
                    self.assertEqual(vr_real.main(),2)
                backend.authorize.assert_not_called();backend.enable.assert_not_called()
                backend.cycle.assert_called_once();backend.disable.assert_not_called()
                self.assertIn('启动取消，尚未使能：right: J7: no fresh feedback',output.getvalue())
                log=next((root/'logs/vr_real').glob('*.jsonl'))
                end=json.loads(log.read_text().splitlines()[-1])
                self.assertFalse(end['enable_attempted']);self.assertTrue(end['disabled_confirmed'])


if __name__=='__main__':unittest.main()
