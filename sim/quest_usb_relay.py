#!/usr/bin/env python3
"""Simulation-only Quest loopback UDP -> ADB USB -> Mac loopback UDP relay.

Leaves APK timestamps, validity flags and buttons unchanged. No robot imports.
ADB carries a byte stream, so restore concatenated JSON object boundaries.
"""
import argparse
import json
import selectors
import socket
import subprocess
import time


class JsonStream:
    def __init__(self):
        self.buffer = ''
        self.decoder = json.JSONDecoder()

    def feed(self, chunk):
        self.buffer += chunk.decode('ascii')
        if len(self.buffer) > 65536:
            raise ValueError('USB input backlog exceeds 64 KiB')
        frames = []
        while self.buffer.strip():
            self.buffer = self.buffer.lstrip()
            if not self.buffer.startswith('{'):
                raise ValueError('Expected a JSON object from Quest')
            try:
                obj, end = self.decoder.raw_decode(self.buffer)
            except json.JSONDecodeError:
                break  # ADB can split a datagram anywhere.
            if not isinstance(obj, dict) or 't' not in obj:
                raise ValueError('Not a Quest pose packet')
            frames.append(self.buffer[:end].encode('ascii'))
            self.buffer = self.buffer[end:]
        return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adb', default='/Applications/Meta Quest Developer Hub.app/Contents/Resources/bin/adb')
    parser.add_argument('--serial', required=True)
    parser.add_argument('--port', type=int, default=5006)
    parser.add_argument('--duration', type=float, default=0, help='0 runs until Ctrl+C')
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error('invalid port')
    command = [args.adb, '-s', args.serial, 'exec-out', 'toybox', 'nc',
               '-u', '-l', '-s', '127.0.0.1', '-p', str(args.port)]
    # Only a loopback destination is permitted. Never point this at a hardware bridge.
    destination = ('127.0.0.1', args.port)
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    child = subprocess.Popen(command, stdout=subprocess.PIPE)
    selector = selectors.DefaultSelector()
    selector.register(child.stdout, selectors.EVENT_READ)
    stream = JsonStream()
    start = last_data = last_report = time.monotonic()
    count = 0
    timed_out = False
    print('SIMULATION ONLY: Quest localhost UDP -> USB -> Mac localhost UDP', flush=True)
    try:
        while not args.duration or time.monotonic()-start < args.duration:
            now = time.monotonic()
            events = selector.select(.05)
            if events:
                data = child.stdout.read1(32768)
                if not data:
                    raise RuntimeError('ADB stream closed; reconnect relay explicitly')
                frames = stream.feed(data)
                for frame in frames:
                    udp.sendto(frame, destination)
                    count += 1
                if frames:
                    last_data = time.monotonic()
                    timed_out = False
            if now-last_data > .3 and not timed_out:
                udp.sendto(b'null', destination)  # Explicit input-loss barrier.
                timed_out = True
            if now-last_report >= 2:
                print(json.dumps({'packets_forwarded': count,
                                  'last_packet_age_s': round(now-last_data, 3),
                                  'waiting': timed_out}), flush=True)
                last_report = now
    except KeyboardInterrupt:
        pass
    finally:
        udp.sendto(b'null', destination)
        udp.close()
        selector.close()
        child.terminate()
        try:
            child.wait(timeout=2)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
        child.stdout.close()


if __name__ == '__main__':
    main()
