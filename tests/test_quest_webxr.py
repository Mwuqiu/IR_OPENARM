import asyncio
import sys
import unittest
import urllib.error

from ir_openarm.paths import sim_dir

sys.path.insert(0, str(sim_dir()))
from quest_webxr import QuestWebXR  # noqa: E402

URL = 'http://127.0.0.1:8460/?input=1'


def run_fast(coro_fn):
    async def fast_sleep(_):
        return None

    async def go():
        real = asyncio.sleep
        asyncio.sleep = fast_sleep
        try:
            await coro_fn()
        finally:
            asyncio.sleep = real
    asyncio.run(go())


class QuestLaunchTests(unittest.TestCase):
    def make(self, browser_up):
        q = QuestWebXR(8451, None)
        q.am_calls = 0

        async def adb(*args):
            if 'am' in args:
                q.am_calls += 1
            return ''

        async def http(path, method='GET'):
            if not browser_up():
                raise urllib.error.URLError('devtools down')
            return []
        q.adb, q.http = adb, http
        return q

    def test_no_intent_while_browser_is_running(self):
        # Browser alive (DevTools answers) but no tab: launch() must not be
        # re-fired by targets(); start() only launches when DevTools is down.
        q = self.make(lambda: True)

        async def go():
            self.assertEqual(await q.targets(), [])
        run_fast(go)
        self.assertEqual(q.am_calls, 0)

    def test_intent_rate_limited_while_browser_starts(self):
        # Browser never comes up: repeated retries inside the launch window
        # fire the VIEW intent once instead of restarting the browser each time.
        q = self.make(lambda: False)

        async def go():
            for _ in range(3):
                with self.assertRaises(RuntimeError):
                    await q.launch(URL)
        run_fast(go)
        self.assertEqual(q.am_calls, 1)

    def test_relaunch_after_window_when_browser_was_closed(self):
        # User closes the browser later: a new launch is allowed after the window.
        q = self.make(lambda: False)

        async def go():
            with self.assertRaises(RuntimeError):
                await q.launch(URL)
            q.last_launch -= q.launch_interval_s + 1
            with self.assertRaises(RuntimeError):
                await q.launch(URL)
        run_fast(go)
        self.assertEqual(q.am_calls, 2)


if __name__ == '__main__':
    unittest.main()
