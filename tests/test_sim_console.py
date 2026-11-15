import asyncio
import json
from pathlib import Path
import socket
import ssl
import sys
import tempfile
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'sim'))
from ir_openarm.vr_server import BrowserBridge
from websockets.asyncio.client import connect


class ConsoleTests(unittest.TestCase):
    def test_buttons_do_not_steal_headset_and_pose_injection_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with socket.socket() as sock:
                sock.bind(('127.0.0.1', 0))
                port = sock.getsockname()[1]
            bridge = BrowserBridge('127.0.0.1', port, tmp)
            bridge.start()
            ctx = ssl._create_unverified_context()
            async def check():
                async with connect(f'wss://127.0.0.1:{port}/console', ssl=ctx) as pc:
                    await pc.send(json.dumps({'session':'pc', 'action':'status'}))
                    await pc.recv()
                    self.assertIsNone(bridge.owner)
                    async with connect(f'wss://127.0.0.1:{port}/ws', ssl=ctx) as headset:
                        await headset.send(json.dumps({'session':'quest', 'controllers':{}}))
                        await headset.recv()
                        owner = bridge.owner
                        await pc.send(json.dumps({'session':'pc', 'action':'hold'}))
                        await pc.recv()
                        self.assertIs(bridge.owner, owner)
                        self.assertEqual([p['session'] for p,t in bridge.drain()], ['quest','pc'])
                        for action in ('calibrate_start','calibrate_finish','recalibrate','reset_task'):
                            await pc.send(json.dumps({'session':'pc', 'action':action}))
                            await pc.recv()
                            self.assertEqual(bridge.drain()[0][0]['action'],action)
                            self.assertIs(bridge.owner,owner)
                        await pc.send(json.dumps({'session':'pc', 'action':'vr', 'controllers':{}}))
                        with self.assertRaises(Exception): await pc.recv()
                        self.assertEqual(bridge.drain(), [])
                        self.assertIs(bridge.owner, owner)
                bridge.hardware = True
                bridge.require_pairing = True
                with self.assertRaises(Exception):
                    async with connect(f'wss://127.0.0.1:{port}/console', ssl=ctx): pass
            try: asyncio.run(check())
            finally: bridge.close()
