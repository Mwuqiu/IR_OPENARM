#!/usr/bin/env python3
"""升降连续运行：打开即持续走，直到按空格或 q 停。不靠按住，躲开终端按键重复空档。

用法:
  .venv/bin/python scripts/lift_run.py up      # 发 'upper' 面键（B/Y）；up_sign=-1，负电机速度=上升
  .venv/bin/python scripts/lift_run.py down    # 发 'lower' 面键（A/X），电机正速度=下降
  .venv/bin/python scripts/lift_run.py upper   # 直接指定面键，排查方向用
  .venv/bin/python scripts/lift_run.py lower

哪个面键对应物理“架子升”，第一次跑时看着平台确认；两个方向脚本都在，挑对的用。
空格 / q / 回车：立即停并退出（vr_real 原地保持高度，不失能、不改模式）。
安全：任一手臂关节力矩超阈值（J1 16 / J4 22 / J6 3.5 Nm，可用 --j1/--j4/--j6 调）
立即停止并退出，无论方向。本脚本只发 /ws 位姿包，strong/重力/保持模式都不受影响。
"""
import argparse, asyncio, glob, json, math, os, select, ssl, sys, termios, time, tty, uuid
from websockets.asyncio.client import connect

LOG = sorted(glob.glob(os.path.join(os.path.dirname(__file__), '..', 'logs', 'vr_real', '*_dual_vr.jsonl')))[-1]
SID = 'liftrun-' + uuid.uuid4().hex[:6]
BTN = {'up': 'upper', 'down': 'lower', 'upper': 'upper', 'lower': 'lower'}


def last():
    with open(LOG, 'rb') as f:
        f.seek(0, 2); n = f.tell(); f.seek(max(0, n - 200000)); L = f.read().decode(errors='ignore').splitlines()
    for l in reversed(L):
        if '"kind": "sample"' in l:
            try: return json.loads(l)
            except Exception: pass


def pressed_stop():
    hit = False
    while select.select([sys.stdin], [], [], 0)[0]:
        d = os.read(0, 16)
        if any(c in d for c in (b' ', b'q', b'Q', b'\r', b'\n', b'\x03')):
            hit = True
    return hit


async def monitor(a, ws, state):
    """Read the log at most a few times a second; never let a read error stop the run."""
    lim = {1: a.j1, 4: a.j4, 6: a.j6}
    while state['run']:
        try:
            r = last()
            if r:
                over = [(s, j, r['arms'][s][str(j)]['torque_feedback_nm']) for s in ('left', 'right') for j in lim
                        if abs(r['arms'][s][str(j)]['torque_feedback_nm']) > lim[j]]
                if over:
                    state['run'] = False; state['reason'] = f"手臂力矩超限 {over[0][0]}J{over[0][1]}={over[0][2]:.1f}Nm"; break
                l = r['lift']
                tq = {s: [round(r['arms'][s][str(j)]['torque_feedback_nm'], 1) for j in (1, 4, 6)] for s in ('left', 'right')}
                g = {s: round(math.degrees(r['arms'][s]['8']['angle_rad']), 1) for s in ('left', 'right')}
                sys.stdout.write(f"\rpos {l['position_rad']:7.2f} {l['state']:6s} vel {l['velocity_rad_s']:5.2f} liftTq {l['torque_feedback_nm']:+.2f} | 臂J1/J4/J6 左{tq['left']} 右{tq['right']} 夹爪{g}   ")
                sys.stdout.flush()
        except Exception as exc:
            sys.stderr.write(f"\n[monitor 读日志出错，已忽略: {exc}]\n")
        await asyncio.sleep(.3)


async def main(a):
    btn = BTN[a.direction]
    ctx = ssl._create_unverified_context()
    old = termios.tcgetattr(0); tty.setcbreak(0)
    state = {'run': True, 'reason': None}
    try:
        async with connect('wss://127.0.0.1:8451/ws', ssl=ctx, origin='https://127.0.0.1:8451', proxy=None) as ws:
            p0 = (last() or {}).get('lift', {}).get('position_rad')
            print(f"连续{a.direction}（面键 {btn}）运行中；空格/q 停。起始 pos={p0}", flush=True)
            mon = asyncio.create_task(monitor(a, ws, state))
            # The send loop never touches the disk: it just streams the hold-button
            # pose packet at a steady 0.08 s so vr_real's 0.3 s input timeout never trips.
            while state['run']:
                try:
                    if pressed_stop():
                        state['run'] = False; state['reason'] = '操作者停止'; break
                    await ws.send(json.dumps({'session': SID, 'controllers': {'left': {'face_buttons': {btn: True}}, 'right': {'face_buttons': {}}},
                                             'head': {'valid': False}, 'hands': {'left': False, 'right': False}}))
                except Exception as exc:
                    state['run'] = False; state['reason'] = f'发送出错 {exc}'; break
                await asyncio.sleep(.08)
            mon.cancel()
            try:
                await ws.send(json.dumps({'session': SID, 'controllers': {'left': {'face_buttons': {}}, 'right': {'face_buttons': {}}},
                                         'head': {'valid': False}, 'hands': {'left': False, 'right': False}}))
            except Exception:
                pass
            p1 = (last() or {}).get('lift', {}).get('position_rad')
            print(f"\n已停：{state['reason']}。pos {p0} -> {p1}", flush=True)
    finally:
        termios.tcsetattr(0, termios.TCSADRAIN, old)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('direction', choices=['up', 'down', 'upper', 'lower'])
    ap.add_argument('--j1', type=float, default=16.); ap.add_argument('--j4', type=float, default=22.); ap.add_argument('--j6', type=float, default=3.5)
    asyncio.run(main(ap.parse_args()))
