import asyncio
import tempfile
import time
import unittest

from ir_openarm.vr_server import BrowserBridge


class AutoInputTests(unittest.TestCase):
    def run_bridge(self, starter, seconds, fresh=False, hardware=True):
        with tempfile.TemporaryDirectory() as tmp:
            b = BrowserBridge('127.0.0.1', 0, tmp, hardware=hardware, require_pairing=False)
            b.auto_start_interval_s = .3
            b.input_starter = starter
            if fresh:
                b.input_fresh = lambda: True

            async def go():
                b.loop = asyncio.get_running_loop()
                task = asyncio.create_task(b._auto_input_supervisor())
                await asyncio.sleep(seconds)
                task.cancel()
            asyncio.run(go())
            return b

    def test_hardware_bridge_launches_quest_without_any_click_and_retries_failures(self):
        calls = []

        async def starter():
            calls.append(time.monotonic())
            raise RuntimeError('quest offline')
        b = self.run_bridge(starter, 2.4)
        self.assertGreaterEqual(len(calls), 3)
        self.assertFalse(b.input_start_result['ok'])
        self.assertIn('quest offline', b.input_start_result['message'])

    def test_no_launch_while_controller_stream_is_fresh(self):
        calls = []

        async def starter():
            calls.append(1)
            return {}
        self.run_bridge(starter, 1., fresh=True)
        self.assertEqual(calls, [])

    def test_simulation_bridge_never_auto_launches(self):
        calls = []

        async def starter():
            calls.append(1)
            return {}
        self.run_bridge(starter, 1., hardware=False)
        self.assertEqual(calls, [])


if __name__ == '__main__':
    unittest.main()
