"""Real TLS/WebSocket server to fake dual CAN backend; no serial devices."""
import asyncio
import json
from pathlib import Path
import socket
import ssl
import sys
import tempfile
import time
import unittest
import urllib.request
import urllib.error
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'sim'))
from ir_openarm.vr_server import BrowserBridge
from tests import test_vr_hardware
from tests.test_vr_sim import packet


class HardwareBridgeTests(unittest.TestCase):
    def test_desktop_console_and_quest_owner_are_independent_and_stop_is_immediate(self):
        from websockets.asyncio.client import connect
        helper=test_vr_hardware.HardwareTests();backend=helper.enabled()
        with tempfile.TemporaryDirectory() as tmp:
            with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
            bridge=BrowserBridge('127.0.0.1',port,tmp,hardware=True,pairing_token='console-test')
            async def blocked_start():
                await asyncio.sleep(60)
            bridge.input_starter=blocked_start;bridge.status(backend.status());bridge.start()
            ctx=ssl._create_unverified_context();origin=f'https://127.0.0.1:{port}'
            async def exchange():
                base=f'wss://127.0.0.1:{port}'
                async with connect(base+'/ws?pair=console-test',ssl=ctx,origin=origin) as quest:
                    await quest.send(json.dumps({'session':'quest','action':'status','input_state':{'xr_active':True,'visibility':'visible','pose_frames':12,'hands':{'left':True,'right':True},'calibration':{'stage':'sampling','progress':.6,'message':'采样60%'}}}));await quest.recv()
                    owner=bridge.owner;bridge.drain()
                    async with connect(base+'/console?pair=console-test',ssl=ctx,origin=origin) as pc:
                        async def send(packet):
                            await pc.send(json.dumps({'session':'pc',**packet}));return json.loads(await asyncio.wait_for(pc.recv(),2))
                        state=await send({'action':'status'})
                        self.assertEqual(state['webxr']['pose_frames'],12)
                        self.assertEqual(state['webxr']['calibration']['progress'],.6)
                        self.assertIs(bridge.owner,owner)
                        await send({'action':'vr','request_id':'from-pc'})
                        queued=bridge.drain();self.assertEqual(queued[0][0]['action'],'vr')
                        helper.cycle(backend,[p for p,t in queued]);self.assertEqual(backend.sim.mode,'vr')
                        await quest.send(json.dumps(packet(False)));await quest.recv()
                        helper.cycle(backend,[p for p,t in bridge.drain() if p is not None])
                        await quest.send(json.dumps(packet(True)));await quest.recv()
                        helper.cycle(backend,[p for p,t in bridge.drain() if p is not None])
                        self.assertTrue(backend.sim.arms['left']['engaged'])
                        result=await send({'action':'start_input','request_id':'start-test'})
                        self.assertTrue(result['webxr']['start_result']['pending'])
                        # A slow USB operation cannot block stop on this socket.
                        await send({'action':'disable','request_id':'stop-test'})
                        self.assertTrue(bridge.hardware_stop.is_set())
                        self.assertEqual(bridge.take_hardware_stop()['request_id'],'stop-test')
                    self.assertIs(bridge.owner,owner)
                    self.assertFalse(any(p is None for p,t in bridge.drain()),'closing PC must not disconnect Quest')
                    # Pose injection through the action-only channel is rejected.
                    async with connect(base+'/console?pair=console-test',ssl=ctx,origin=origin) as pc:
                        await pc.send(json.dumps(packet(True)))
                        with self.assertRaises(Exception):await pc.recv()
                    self.assertIs(bridge.owner,owner)
            try:asyncio.run(exchange())
            finally:bridge.close()

    def test_pairing_owner_disable_queue_and_actual_feedback_end_to_end(self):
        from websockets.asyncio.client import connect
        from websockets.exceptions import InvalidStatus
        helper=test_vr_hardware.HardwareTests();backend=helper.enabled()
        with tempfile.TemporaryDirectory() as tmp:
            with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
            bridge=BrowserBridge('127.0.0.1',port,tmp,hardware=True,pairing_token='paired-test')
            bridge.status(backend.status());bridge.start()
            ctx=ssl._create_unverified_context()
            base=f'https://127.0.0.1:{port}'
            for route in ['/', '/?v=1024-B', '/vr.js?v=1024-B', '/pair-check?pair='+bridge.pairing_code]:
                with urllib.request.urlopen(base+route,context=ctx) as response:
                    self.assertEqual(response.status,200)
            with self.assertRaises(urllib.error.HTTPError) as rejected:
                urllib.request.urlopen(base+'/pair-check?pair=wrong',context=ctx)
            self.assertEqual(rejected.exception.code,403)
            async def exchange():
                url=f'wss://127.0.0.1:{port}/ws';origin=f'https://127.0.0.1:{port}'
                for suffix,site in [('',origin),('?pair=wrong',origin),('?pair=paired-test','https://other-site.example'),('?pair='+bridge.pairing_code,'https://other-site.example')]:
                    with self.assertRaises(InvalidStatus):
                        async with connect(url+suffix,ssl=ctx,origin=site):pass
                self.assertRegex(bridge.pairing_code, r'^\d{6}$')
                async with connect(url+'?pair='+bridge.pairing_code,ssl=ctx,origin=origin) as client:
                    async def send(p):
                        await client.send(json.dumps(p));return json.loads(await client.recv())
                    status=await send({'session':'test','action':'status'})
                    self.assertEqual(status['control']['backend'],'hardware')
                    self.assertEqual(status['left']['joint_deg'],backend.status()['left']['joint_deg'])
                    async with connect(url+'?pair=paired-test',ssl=ctx,origin=origin) as other:
                        with self.assertRaises(Exception):await other.recv()
                    await send({'session':'test','action':'vr'})
                    helper.cycle(backend,[p for p,t in bridge.drain() if p is not None])
                    await send(packet(False));helper.cycle(backend,[p for p,t in bridge.drain() if p is not None])
                    await send(packet(True));helper.cycle(backend,[p for p,t in bridge.drain() if p is not None])
                    self.assertTrue(backend.sim.arms['left']['engaged'])
                    # Populate a backlog, including later enable. Stop must survive
                    # deque overflow and discard commands that could undo it.
                    await send({'session':'test','action':'disable','request_id':'stop-now'})
                    for n in range(130):
                        await send({'session':'test','action':'enable','request_id':f'queued-{n}'})
                    self.assertTrue(bridge.hardware_stop.is_set())
                    p=bridge.take_hardware_stop()
                    backend.action('disable',p['request_id'])
                    self.assertEqual(bridge.drain(),[])
                    bridge.status(backend.status())
                    status=await send({'session':'test','action':'status'})
                    self.assertFalse(status['control']['enabled'])
                    self.assertTrue(status['control']['disabled_confirmed'])
                    self.assertEqual(status['control']['last_action']['id'],'stop-now')
                    helper.assert_disabled(backend)
            try:asyncio.run(exchange())
            finally:bridge.close()


if __name__=='__main__':unittest.main()
