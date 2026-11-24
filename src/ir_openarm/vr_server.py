"""Single-port HTTPS + WebSocket bridge; no robot or serial interface."""
import asyncio
from collections import deque
from http import HTTPStatus
import json
import hashlib
import secrets
from pathlib import Path
import socket
import sys
import ipaddress
import ssl
import subprocess
import threading
import time
from urllib.parse import urlsplit, parse_qs

from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed


def _asset(name):
    """Web 资产：包内副本优先，其次仓库 sim/（开发布局）。"""
    sibling = Path(__file__).resolve().with_name(name)
    if sibling.exists():
        return sibling
    from .paths import sim_dir
    base = sim_dir()
    if base is not None and (base / name).exists():
        return base / name
    return sibling  # 让 open() 抛出带明确路径的 FileNotFoundError


def local_ip():
    # On macOS the UDP route may be intercepted by a VPN and return an old
    # virtual address. Quest needs an address assigned to a physical LAN NIC.
    if sys.platform=='darwin':
        interfaces=sorted((name for _,name in socket.if_nameindex() if name.startswith('en')),
                          key=lambda name:(len(name),name))
        for name in interfaces:
            try:
                result=subprocess.run(['/usr/sbin/ipconfig','getifaddr',name],capture_output=True,text=True,timeout=.5)
                address=result.stdout.strip()
                parsed=ipaddress.ip_address(address)
                if result.returncode==0 and parsed.version==4 and not parsed.is_loopback and not parsed.is_link_local:
                    return address
            except (OSError,ValueError,subprocess.TimeoutExpired):pass
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(('192.0.2.1', 80))
            return sock.getsockname()[0]
    except OSError:
        return '127.0.0.1'


class BrowserBridge:
    def __init__(self, host='0.0.0.0', port=8443, runtime=None, hardware=False, pairing_token=None, require_pairing=True):
        self.host, self.port = host, port
        self.require_pairing = require_pairing and hardware
        # Plain-HTTP twin for the Quest USB tunnel (adb reverse): 127.0.0.1 is a
        # secure context, so WebXR works without the self-signed certificate the
        # updated Quest browser refuses (https-first falls back and dies).
        # Simulation gets the same twin so practice also runs over USB.
        self.http_port = port + 9
        if runtime is None:
            from .paths import sim_dir
            base = sim_dir() or Path(__file__).resolve().parent
            runtime = base / '.vr-runtime'
        self.runtime = Path(runtime)
        self.frames = deque(maxlen=120)
        self.lock = threading.Lock()
        self.ready = threading.Event()
        self.error = None
        self.owner = None
        self.telemetry = {}
        self.frame_jpeg = None
        self.camera_frames = {}
        self.camera_timestamp = None
        self.camera_timestamps = {}
        self.last_camera_request = None
        self.loop = None
        self.stop_event = None
        self.hardware = hardware
        self.pairing_token = pairing_token or (secrets.token_urlsafe(24) if (hardware and require_pairing) else None)
        self.pairing_code = (f"{int.from_bytes(hashlib.sha256(self.pairing_token.encode()).digest()[:8], 'big') % 1000000:06d}"
                             if self.pairing_token else None)
        self.hardware_stop = threading.Event()
        self.stop_packet = None
        self.input_starter = None
        self.input_start_result = None
        self.input_state = None
        self.input_state_time = None
        self.input_start_task = None
        # Hardware sessions keep the Quest connected on their own: whenever no
        # fresh controller stream exists and a USB starter is configured, the
        # bridge (re)launches the capture page and XR session over adb.
        self.auto_start_input = hardware
        self.auto_start_interval_s = 4.

    def valid_pair(self, supplied):
        return secrets.compare_digest(supplied.encode(), self.pairing_token.encode()) or secrets.compare_digest(supplied.encode(), self.pairing_code.encode())

    def context(self):
        self.runtime.mkdir(parents=True, exist_ok=True)
        cert, key = self.runtime / 'cert.pem', self.runtime / 'key.pem'
        ip = local_ip()
        identity = self.runtime / 'address.txt'
        if not cert.exists() or not key.exists() or not identity.exists() or identity.read_text() != ip:
            subprocess.run(['openssl', 'req', '-x509', '-newkey', 'rsa:2048', '-nodes',
                            '-keyout', str(key), '-out', str(cert), '-days', '365',
                            '-subj', '/CN=OpenArm VR Simulation', '-addext',
                            f'subjectAltName=DNS:localhost,IP:127.0.0.1,IP:{ip}'],
                           check=True, capture_output=True)
            key.chmod(0o600)
            identity.write_text(ip)
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(cert, key)
        return ctx

    def request(self, connection, request):
        route = urlsplit(request.path)
        if route.path in ('/ws', '/observe', '/console') and request.headers.get('Upgrade', '').lower() == 'websocket':
            if self.hardware and self.require_pairing:
                supplied = parse_qs(route.query).get('pair', [''])[0]
                origin = request.headers.get('Origin', '')
                host = request.headers.get('Host', '')
                allowed = {f'https://{host}'} | ({f'http://{host}'} if self.http_port else set())
                if not self.valid_pair(supplied) or origin not in allowed:
                    return connection.respond(HTTPStatus.FORBIDDEN, 'Enter the six-digit pairing code shown in the local terminal')
            return None
        if route.path == '/pair-check':
            supplied = parse_qs(route.query).get('pair', [''])[0]
            ok = not (self.hardware and self.require_pairing) or self.valid_pair(supplied)
            response = connection.respond(HTTPStatus.OK if ok else HTTPStatus.FORBIDDEN, json.dumps({'ok': ok}))
            response.headers['Cache-Control'] = 'no-store'
            return response
        if route.path in ('/', '/index.html'):
            response = connection.respond(HTTPStatus.OK, _asset('vr.html').read_text())
            del response.headers['Content-Type']
            response.headers['Content-Type'] = 'text/html; charset=utf-8'
            response.headers['Cache-Control'] = 'no-store'
            response.headers['Permissions-Policy'] = 'xr-spatial-tracking=(self)'
            return response
        if route.path in ('/vr.js', '/vr_panel.js'):
            response = connection.respond(HTTPStatus.OK, _asset(route.path[1:]).read_text())
            del response.headers['Content-Type']
            response.headers['Content-Type'] = 'text/javascript; charset=utf-8'
            response.headers['Cache-Control'] = 'no-store'
            return response
        if request.path == '/health':
            response = connection.respond(HTTPStatus.OK, json.dumps({'simulation_only': not self.hardware, 'backend': 'hardware' if self.hardware else 'simulation', 'pairing': self.require_pairing}))
            del response.headers['Content-Type']
            response.headers['Content-Type'] = 'application/json'
            return response
        if route.path == '/frame.jpg' or route.path in {
            '/cameras/left_wrist.jpg', '/cameras/chest.jpg', '/cameras/right_wrist.jpg'
        }:
            if self.hardware and self.require_pairing and not self.valid_pair(parse_qs(route.query).get('pair',[''])[0]):
                return connection.respond(HTTPStatus.FORBIDDEN,'Camera pairing required')
            with self.lock:
                self.last_camera_request = time.monotonic()
                name='chest' if route.path=='/frame.jpg' else route.path.split('/')[-1][:-4]
                jpeg = self.frame_jpeg if route.path == '/frame.jpg' else self.camera_frames.get(name)
                captured = self.camera_timestamps.get(name,self.camera_timestamp)
            if (self.hardware and captured is None) or (captured is not None and time.monotonic()-captured > (.5 if self.hardware else 1.)):
                return connection.respond(HTTPStatus.SERVICE_UNAVAILABLE, 'Camera frame expired')
            if jpeg is None:
                return connection.respond(HTTPStatus.SERVICE_UNAVAILABLE, 'Waiting for camera image')
            from websockets.http11 import Response
            from websockets.datastructures import Headers
            age_ms=max(0.,(time.monotonic()-captured)*1000) if captured is not None else 0.
            return Response(200, 'OK', Headers({'Content-Type': 'image/jpeg', 'Content-Length': str(len(jpeg)),
                'Cache-Control': 'no-store','X-Frame-Age-Ms':str(age_ms)}), jpeg)
        return connection.respond(HTTPStatus.NOT_FOUND, 'Not found')

    async def handler(self, connection):
        if urlsplit(connection.request.path).path == '/console':
            # Authenticated mode buttons are independent of the single pose
            # owner. This socket never accepts controllers or emits input loss.
            hardware_actions={'status','hold','stop','vr','ready','zero','gravity','enable','disable','start_input','route','route_back','strong','jog','goto','record','record_stop','replay','lift_up','lift_down','lift_stop'}
            simulation_actions={'status','hold','vr','ready','stop','disable','reset_task','recalibrate','calibrate_start','calibrate_finish'}
            try:
                async for message in connection:
                    packet = json.loads(message)
                    if (not isinstance(packet, dict)
                            or set(packet) - {'session', 'action', 'request_id', 'jog'}
                            or not isinstance(packet.get('session'), str)
                            or packet.get('action') not in (hardware_actions if self.hardware else simulation_actions)):
                        await connection.close(1008, 'Actions only; controller input belongs to Quest')
                        return
                    if packet['action']=='start_input':
                        if self.input_start_task is None or self.input_start_task.done():
                            with self.lock:self.input_start_result={'id':packet.get('request_id'),'pending':True,'message':'正在通过 USB 启动 Quest 采集…'}
                            self.input_start_task=asyncio.create_task(self._start_input(packet.get('request_id')))
                        else:
                            with self.lock:self.input_start_result={'id':packet.get('request_id'),'ok':False,'message':'Quest 采集正在启动，请稍候。'}
                    with self.lock:
                        if self.hardware and packet['action']=='disable':
                            self.stop_packet=packet;self.hardware_stop.set()
                        if packet['action'] not in ('status','start_input'):
                            self.frames.append((packet, time.monotonic()))
                        status = self._status_locked()
                    await connection.send(json.dumps(status))
            except (ConnectionClosed, ValueError, TypeError):
                pass
            return
        if urlsplit(connection.request.path).path == '/observe':
            try:
                async for message in connection:
                    packet = json.loads(message)
                    if not isinstance(packet, dict) or packet.get('action') != 'status' or 'controllers' in packet:
                        await connection.close(1008, 'Read-only observer')
                        return
                    with self.lock:
                        status = self._status_locked()
                    await connection.send(json.dumps(status))
            except (ConnectionClosed, ValueError, TypeError):
                pass
            return  # Never acquire ownership or emit disconnect into control.
        # One headset owns input. A second connection cannot move either arm.
        if self.owner is not None:
            await connection.close(1008, 'A headset is already connected')
            return
        self.owner = connection
        try:
            async for message in connection:
                try:
                    packet = json.loads(message)
                    if not isinstance(packet, dict) or not isinstance(packet.get('session'), str):
                        raise ValueError('invalid frame')
                    with self.lock:
                        state=packet.get('input_state')
                        if isinstance(state,dict):
                            self.input_state={k:state[k] for k in ('xr_active','visibility','pose_frames','last_frame_age_ms','hands','head_valid','calibration') if k in state}
                            self.input_state_time=time.monotonic()
                        if self.hardware and packet.get('action') == 'disable':
                            self.stop_packet = packet
                            self.hardware_stop.set()
                        self.frames.append((packet, time.monotonic()))
                        status = self._status_locked()
                    await connection.send(json.dumps(status))
                except (ValueError, TypeError):
                    await connection.close(1007, 'Invalid VR frame')
                    break
        except ConnectionClosed:
            pass  # Normal page close/network loss; finally releases ownership.
        finally:
            self.owner = None
            with self.lock:
                self.frames.append((None, time.monotonic()))

    def input_fresh(self):
        with self.lock:
            age = None if self.input_state_time is None else time.monotonic()-self.input_state_time
            return self.owner is not None and age is not None and age < 1.

    async def _auto_input_supervisor(self):
        last_attempt = -1e9
        while True:
            await asyncio.sleep(.5)
            if not (self.auto_start_input and self.input_starter is not None):
                continue
            if self.input_fresh() or time.monotonic()-last_attempt < self.auto_start_interval_s:
                continue
            if self.input_start_task is not None and not self.input_start_task.done():
                continue
            last_attempt = time.monotonic()
            self.input_start_task = asyncio.create_task(self._start_input('auto'))

    async def run(self):
        self.loop = asyncio.get_running_loop()
        self.stop_event = asyncio.Event()
        supervisor = asyncio.create_task(self._auto_input_supervisor())
        try:
            async with serve(self.handler, self.host, self.port, ssl=self.context(),
                             process_request=self.request, max_size=16384, max_queue=2,
                             compression=None, ping_timeout=5):
                if self.http_port:
                    async with serve(self.handler, self.host, self.http_port, ssl=None,
                                     process_request=self.request, max_size=16384, max_queue=2,
                                     compression=None, ping_timeout=5):
                        self.ready.set()
                        await self.stop_event.wait()
                else:
                    self.ready.set()
                    await self.stop_event.wait()
        except Exception as exc:
            self.error = exc
            self.ready.set()
        finally:
            supervisor.cancel()

    def start(self):
        self.thread = threading.Thread(target=lambda: asyncio.run(self.run()), daemon=True)
        self.thread.start()
        if not self.ready.wait(10):
            raise RuntimeError('VR HTTPS startup timed out')
        if self.error:
            raise RuntimeError(f'VR HTTPS startup failed: {self.error}')

    def camera_requested(self, now, idle_timeout=2.):
        """Simulation rendering demand; hardware camera safety is independent."""
        with self.lock:
            stamp = self.last_camera_request
        return stamp is not None and 0 <= now-stamp <= idle_timeout

    def drain(self):
        with self.lock:
            frames = list(self.frames)
            self.frames.clear()
        return frames

    def take_hardware_stop(self):
        with self.lock:
            if not self.hardware_stop.is_set():
                return None
            packet = self.stop_packet
            self.stop_packet = None
            self.frames.clear()  # No queued enable/pose can undo an emergency stop.
            self.hardware_stop.clear()
            return packet

    def status(self, value):
        with self.lock:
            self.telemetry = value

    def _status_locked(self):
        value=dict(self.telemetry)
        if self.hardware:
            age=None if self.input_state_time is None else time.monotonic()-self.input_state_time
            value['webxr']={**(self.input_state or {}),'connected':self.owner is not None and age is not None and age<1.,
                            'status_age_s':age,'remote_start_supported':self.input_starter is not None,
                            'start_result':self.input_start_result}
        return value

    async def _start_input(self,request_id):
        try:
            if self.input_starter is None:raise RuntimeError('未配置 Quest USB 采集启动器。')
            value=await asyncio.wait_for(self.input_starter(),20)
            result={'id':request_id,'ok':True,**value}
        except Exception as exc:result={'id':request_id,'ok':False,'message':str(exc)}
        with self.lock:self.input_start_result=result

    def close(self):
        if self.loop and self.stop_event and self.thread.is_alive():
            self.loop.call_soon_threadsafe(self.stop_event.set)
            self.thread.join(timeout=5)
