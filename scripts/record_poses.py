#!/usr/bin/env python3
"""只读姿态记录器：跟随最新的 vr_real 采样日志，不碰电机、不占串口。

输出到 logs/pose_recording/<时间>_*.jsonl：
  series   10 Hz 全部读数（双臂 J1-J7、夹爪 ID8、升降电机展开角、模式）
  settled  每次“动过 -> 停稳”自动定格一条，并给出相对上一条定格每个关节的变化量

停稳 = 双臂所有关节在 SETTLE_S 秒窗口内最大-最小 < SETTLE_DEG。
动过 = 自上次定格后任一关节窗口变化 > MOVE_DEG。
会话重启（出现更新的日志文件）时自动切换到新文件。Ctrl+C 或 SIGTERM 退出。
"""
import json
import math
import signal
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SETTLE_S, SETTLE_DEG, MOVE_DEG, SERIES_HZ = 1.5, .3, 1., 10.
SIDES = ('left', 'right')


def newest_log():
    files = sorted((ROOT / 'logs' / 'vr_real').glob('*_dual_vr.jsonl'), key=lambda p: p.stat().st_mtime)
    return files[-1] if files else None


def reading(row):
    out = {'mode': row.get('mode'), 'arms': {}}
    for side in SIDES:
        axes = row['arms'][side]
        out['arms'][side] = {f'J{j}': math.degrees(axes[str(j)]['q_rad']) for j in range(1, 8)}
        if '8' in axes:
            out['arms'][side]['ID8'] = math.degrees(axes['8']['angle_rad'])
    if row.get('lift'):
        out['lift_rad'] = row['lift']['position_rad']
    return out


def main():
    stop = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.append(1))
    out_dir = ROOT / 'logs' / 'pose_recording'
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = datetime.now().strftime('%Y%m%d_%H%M%S')
    series = (out_dir / f'{tag}_series.jsonl').open('w')
    settled = (out_dir / f'{tag}_settled.jsonl').open('w')
    print(f'series : {series.name}\nsettled: {settled.name}', flush=True)
    path, fh = None, None
    window, last_series, last_settled, moved, n_settled = deque(), 0., None, True, 0
    while not stop:
        latest = newest_log()
        if latest is not None and latest != path:
            if fh:
                fh.close()
            path, fh = latest, latest.open()
            window.clear()
            print(f'following {path.name}', flush=True)
        line = fh.readline() if fh else ''
        if not line or not line.endswith('\n'):
            if line:  # partial line: rewind and wait for the writer to finish it
                fh.seek(fh.tell() - len(line.encode()))
            time.sleep(.05)
            continue
        if '"kind": "sample"' not in line:
            continue
        row = json.loads(line)
        if not row.get('arms'):
            continue
        now, r = time.time(), reading(row)
        flat = [v for s in SIDES for k, v in r['arms'][s].items() if k.startswith('J')]
        window.append((now, flat, r))
        while window and now - window[0][0] > SETTLE_S:
            window.popleft()
        if now - last_series >= 1 / SERIES_HZ:
            last_series = now
            series.write(json.dumps({'t': datetime.fromtimestamp(now).isoformat(timespec='milliseconds'), **r},
                                    ensure_ascii=False) + '\n')
            series.flush()
        if now - window[0][0] < SETTLE_S - .2:
            continue  # window not yet full
        ranges = [max(c) - min(c) for c in zip(*(w[1] for w in window))]
        spread = max(ranges)
        if spread > MOVE_DEG:
            moved = True
        elif spread < SETTLE_DEG and moved:
            moved = False
            n_settled += 1
            mean = {s: {k: sum(w[2]['arms'][s][k] for w in window) / len(window) for k in r['arms'][s]} for s in SIDES}
            entry = {'n': n_settled, 't': datetime.fromtimestamp(now).isoformat(timespec='seconds'),
                     'mode': r['mode'], 'arms': {s: {k: round(v, 2) for k, v in mean[s].items()} for s in SIDES}}
            if 'lift_rad' in r:
                entry['lift_rad'] = round(r['lift_rad'], 3)
            if last_settled:
                delta = {s: {k: round(mean[s][k] - last_settled[s][k], 2) for k in mean[s]
                             if abs(mean[s][k] - last_settled[s][k]) >= MOVE_DEG} for s in SIDES}
                entry['changed_deg'] = {s: d for s, d in delta.items() if d}
            last_settled = mean
            settled.write(json.dumps(entry, ensure_ascii=False) + '\n')
            settled.flush()
            print(f'#{n_settled} 定格 {entry["t"]}  变化: {entry.get("changed_deg", "（首个基准）")}', flush=True)
    series.close()
    settled.close()
    print('stopped', flush=True)


if __name__ == '__main__':
    sys.exit(main())
