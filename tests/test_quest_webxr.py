import asyncio
import sys
import unittest
import urllib.error

from ir_openarm.paths import sim_dir

sys.path.insert(0, str(sim_dir()))
from quest_webxr import QuestWebXR  # noqa: E402


class QuestIntentTests(unittest.TestCase):
    def test_view_intent_fires_once_across_retries(self):
        q = QuestWebXR(8451, None)
        adb_calls = []

        async def adb(*args):
            adb_calls.append(args)
            return ''

        async def http(path, method='GET'):
            if path.startswith('/json/new'):
                raise urllib.error.URLError('gone')
            return []  # browser never lists the tab

        async def fast_sleep(_):
            return None
        q.adb, q.http = adb, http

        async def go():
            real = asyncio.sleep
            asyncio.sleep = fast_sleep
            try:
                for _ in range(3):
                    with self.assertRaises(RuntimeError):
                        await q.open_page('http://127.0.0.1:8460/?input=1')
            finally:
                asyncio.sleep = real
        asyncio.run(go())
        self.assertEqual(sum(1 for a in adb_calls if 'am' in a), 1)


if __name__ == '__main__':
    unittest.main()
