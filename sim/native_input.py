"""Enactic-style Quest input adapter. No robot imports or motor commands.

Unity LH poses -> canonical WebXR RH poses (xyzw). Never treat STALE as
fresh tracking; source timestamps and sequences survive transport.
"""
import json
import math
import socket
import time
import uuid


class QuestAdapter:
    def __init__(self):
        self.session = 'native-' + uuid.uuid4().hex
        self.last_stamp = None
        self.first_stamp = self.first_received = None
        self.sequence = 0
        self.rejected = 0

    def convert(self, message, received):
        if not isinstance(message, dict):
            raise ValueError('native packet must be an object')
        epoch=message.get('reference_epoch',0)
        if type(epoch) is not int or not 0<=epoch<2**31:raise ValueError('invalid reference epoch')
        stamp = message.get('t')
        if type(stamp) not in (int, float) or not math.isfinite(stamp) or stamp < 0:
            raise ValueError('native packet needs a finite source timestamp')
        if self.last_stamp is not None and stamp <= self.last_stamp:
            self.rejected += 1
            return None
        # Detect an accumulated source/arrival lag; initial clock offset is
        # unknown and this is not a one-way network latency measurement.
        if self.first_stamp is None:
            self.first_stamp, self.first_received = stamp, received
        lag = (received-self.first_received)-(stamp-self.first_stamp)
        if lag < 0:
            self.first_stamp, self.first_received = stamp, received
            lag = 0.
        self.last_stamp = stamp
        self.sequence += 1
        controls = {}
        for side, key in [('left', 'lc'), ('right', 'rc')]:
            raw = message.get(key)
            flags=(message.get('v'),message.get('vl' if side == 'left' else 'vr'))
            valid = all(type(v) is int and v==0 for v in flags)
            if not valid or lag > .3 or not isinstance(raw, dict):
                continue
            values = [raw.get(k) for k in ('x', 'y', 'z', 'qx', 'qy', 'qz', 'qw')]
            if not all(type(v) in (int, float) and math.isfinite(v) for v in values):
                raise ValueError('non-finite native pose')
            x, y, z, qx, qy, qz, qw = values
            if not .5<=math.hypot(qx,qy,qz,qw)<=1.5 or math.hypot(x,y,z)>100:
                raise ValueError('invalid quaternion/position')
            trigger = message.get('lt' if side == 'left' else 'rt', 0.)
            grip = message.get('lg' if side == 'left' else 'rg', 0.)
            if not all(type(v) in (int, float) and math.isfinite(v) and 0 <= v <= 1 for v in (trigger, grip)):
                raise ValueError('invalid native buttons')
            controls[side] = {'position': [x, y, -z], 'quaternion': [-qx, -qy, qz, qw],
                              'trigger': trigger, 'grip': grip > .5, 'tracking_valid': True}
        return {'session': self.session, 'sequence': self.sequence, 'sample_time_s': stamp,
                'reference_epoch': message.get('reference_epoch', 0), 'controllers': controls,
                'head': None, 'source': 'native', 'estimated_queue_lag_s': lag}


class NativeUDP:
    """Non-blocking simulation input; pins the first sender until restart.

    Empty/duplicate datagrams never become fresh pose frames. Queue overflow
    produces an explicit input-loss barrier instead of losing clutch edges.
    """
    def __init__(self, host='127.0.0.1', port=5006):
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.socket.bind((host, port))
        self.socket.setblocking(False)
        self.address = self.socket.getsockname()
        self.peer = None
        self.adapter = QuestAdapter()

    def drain(self):
        frames = []
        for _ in range(121):
            try:
                data, peer = self.socket.recvfrom(16385)
            except BlockingIOError:
                return frames
            now = time.monotonic()
            if self.peer is not None and peer != self.peer:
                continue
            try:
                if len(data) > 16384:
                    raise ValueError('oversize native frame')
                packet = self.adapter.convert(json.loads(data), now)
                if packet is not None:
                    self.peer = peer
                    frames.append((packet, now))
            except (ValueError, TypeError, KeyError):
                frames.append((None, now))
        return [(None, time.monotonic())]  # fail closed on flood/backlog

    def close(self):
        self.socket.close()
