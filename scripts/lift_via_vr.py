#!/usr/bin/env python3
"""通过运行中的 vr_real 控制升降（串口被 vr_real 占用时用这个，不抢串口）。

↑/W 按住上升，↓/S 按住下降；终端按键重复有约 0.5 s 初始延迟，故松手后最多续走 0.8 s，
空格可立即停。Q 退出。若嫌续走久，用空格精确停位。
上升时监控双臂力矩：任一关节超过阈值就自动停止上升（不失能、不改模式），仍可下降。
用法: .venv/bin/python scripts/lift_via_vr.py [--j1 16] [--j4 22] [--j6 3.5]
注意：退出时 /ws 断开，vr_real 会把模式切成 hold；若要继续满力矩，退出后再触发 strong。
"""
import argparse, asyncio, glob, json, math, os, select, ssl, sys, termios, time, tty, uuid
from websockets.asyncio.client import connect

LOG = sorted(glob.glob(os.path.join(os.path.dirname(__file__), '..', 'logs', 'vr_real', '*_dual_vr.jsonl')))[-1]
SID = 'lift-' + uuid.uuid4().hex[:6]


def last():
    with open(LOG, 'rb') as f:
        f.seek(0, 2); n = f.tell(); f.seek(max(0, n - 200000)); L = f.read().decode(errors='ignore').splitlines()
    for l in reversed(L):
        if '"kind": "sample"' in l:
            try: return json.loads(l)
            except Exception: pass


def keys():
    out = []
    while select.select([sys.stdin], [], [], 0)[0]:
        d = os.read(0, 16)
        i = 0
        while i < len(d):
            if d[i:i + 3] == b'\x1b[A': out.append('up'); i += 3
            elif d[i:i + 3] == b'\x1b[B': out.append('down'); i += 3
            elif d[i:i + 1] in b'wW': out.append('up'); i += 1
            elif d[i:i + 1] in b'sS': out.append('down'); i += 1
            elif d[i:i + 1] == b' ': out.append('stop'); i += 1
            elif d[i:i + 1] in b'qQ\r\n': out.append('quit'); i += 1
            else: i += 1
    return out


async def main(a):
    lim = {1: a.j1, 4: a.j4, 6: a.j6}
    ctx = ssl._create_unverified_context()
    old = termios.tcgetattr(0); tty.setcbreak(0)
    try:
        async with connect('wss://127.0.0.1:8451/ws', ssl=ctx, origin='https://127.0.0.1:8451', proxy=None) as ws:
            direction = None; hold_until = 0; blocked = None; last_print = 0
            # key repeat: a terminal sends repeats while held; treat a key as held for 0.25 s after the last repeat
            while True:
                for k in keys():
                    if k == 'quit': return
                    if k == 'stop': direction = None; hold_until = 0
                    else: direction = k; hold_until = time.time() + .8   # bridge the terminal key-repeat initial delay (~0.5 s)
                if direction and time.time() > hold_until: direction = None
                r = last()
                if r:
                    worst = max(((abs(r['arms'][s][str(j)]['torque_feedback_nm']), s, j) for s in ('left', 'right') for j in lim), default=None)
                    over = [(s, j, abs(r['arms'][s][str(j)]['torque_feedback_nm'])) for s in ('left', 'right') for j in lim
                            if abs(r['arms'][s][str(j)]['torque_feedback_nm']) > lim[j]]
                    if over and direction == 'up':
                        direction = None; hold_until = 0; blocked = over[0]
                    btn = {}
                    # up_sign=-1 since 2026-11-22 (measured: negative motor velocity raises), so
                    # 'upper' (B/Y) raises -- same as the on-screen banner.
                    if direction == 'up': btn = {'upper': True}
                    elif direction == 'down': btn = {'lower': True}
                    await ws.send(json.dumps({'session': SID, 'controllers': {'left': {'face_buttons': btn}, 'right': {'face_buttons': {}}},
                                              'head': {'valid': False}, 'hands': {'left': False, 'right': False}}))
                    if time.time() - last_print > .4:
                        last_print = time.time()
                        tq = {s: [round(abs(r['arms'][s][str(j)]['torque_feedback_nm']), 1) for j in (1, 4, 6)] for s in ('left', 'right')}
                        g = {s: round(math.degrees(r['arms'][s]['8']['angle_rad']), 1) for s in ('left', 'right')}
                        msg = f"\r模式={r['mode']:7s} 升降={r['lift']['angle_rad']:7.3f} {r['lift']['state']:6s} 动作={direction or '停':4s} " \
                              f"力矩J1/J4/J6 左{tq['left']} 右{tq['right']} 夹爪{g}" + (f"  已因{blocked[0]}J{blocked[1]}={blocked[2]:.1f}Nm停止上升" if blocked else '')
                        sys.stdout.write(msg + ' ' * 6); sys.stdout.flush()
                        if direction != 'up' and not over: blocked = None
                await asyncio.sleep(.08)
    finally:
        termios.tcsetattr(0, termios.TCSADRAIN, old); print()

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--j1', type=float, default=16.); ap.add_argument('--j4', type=float, default=22.); ap.add_argument('--j6', type=float, default=3.5)
    asyncio.run(main(ap.parse_args()))
