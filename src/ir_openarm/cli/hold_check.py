#!/usr/bin/env python3
"""Read-only inspection or locally authorized static hold test; no pose trajectory."""
import argparse
from contextlib import ExitStack
from datetime import datetime
import json
from pathlib import Path
import threading
import time
from ir_openarm.commissioning.runtime import hardware,metrology,hold_metrics
from ir_openarm.paths import logs_dir, repo_root as _repo_root
ROOT = _repo_root()


def run_hold(b,seconds,stop,write_sample):
    """Caller already obtained local Enter; countdown remains unpowered."""
    rows=[];attempted=False
    result=dict(passed=False)
    try:
        for n in (3,2,1):
            print(f'{n}…仍未使能',flush=True)
            if stop.wait(1):raise RuntimeError('cancelled before enable')
        b.authorize();attempted=True
        if not b.enable(time.monotonic(),interrupt=stop.is_set):raise RuntimeError('enable interrupted')
        period=1/b.config['requested_hz'];measure_start=None
        while not stop.is_set():
            now=time.monotonic();b.cycle([],now,stop.is_set)
            if b.fault or not b.enabled:raise RuntimeError(b.fault or 'disabled')
            if now-b.enable_time>=b.config['ramp_s']+1:
                if measure_start is None:measure_start=now
                row=dict(time_s=now-measure_start,arms=metrology(b),targets={s:a['command'].tolist() for s,a in b.sim.arms.items()})
                rows.append(row);write_sample(row)
                if row['time_s']>=seconds:break
            stop.wait(max(0,period-(time.monotonic()-now)))
        if stop.is_set():raise RuntimeError('operator stopped before hold measurement completed')
        result.update(hold_metrics(rows,seconds))
        print('保持测量结束：'+('通过' if result['passed'] else '未通过')+'。仍在保持，承托后回车退出并失能。',flush=True)
        while not stop.is_set():
            now=time.monotonic();b.cycle([],now,stop.is_set)
            if b.fault or not b.enabled:raise RuntimeError(b.fault or 'disabled while holding')
            stop.wait(max(0,period-(time.monotonic()-now)))
    except (Exception,KeyboardInterrupt) as exc:
        result.update(passed=False,error=f'{type(exc).__name__}: {exc}')
    finally:
        if attempted:
            try:b.disable('static hold exit')
            except Exception as exc:result.update(passed=False,error=f'disable failed: {exc}')
        result.update(enable_attempted=attempted,disabled_confirmed=b.disable_confirmed,fault=b.fault)
        if not attempted or not b.disable_confirmed or b.fault:result['passed']=False
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inspect',action='store_true');p.add_argument('--seconds',type=float,default=15.)
    p.add_argument('--out',type=Path)
    p.add_argument('--no-mirror',action='store_true',help='关闭只读目标/反馈同步窗口')
    args=p.parse_args()
    if not 10<=args.seconds<=60:raise ValueError('hold duration must be 10–60 seconds')
    out=args.out or logs_dir()/'lab_hold'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True,exist_ok=False);stop=threading.Event()
    from ir_openarm.commissioning.evidence import context
    result=dict(backend='hardware',acceptance_step='read_only_preflight' if args.inspect else 'static_hold',passed=False,context=context())
    try:
        with (out/'events.jsonl').open('x') as events,(out/'samples.jsonl').open('x') as samples:
            def log(row):events.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n');events.flush()
            def sample(row):samples.write(json.dumps(row,allow_nan=False)+'\n');samples.flush()
            with ExitStack() as display_stack, hardware(log) as (b,ports):
                result['ports']=ports
                if args.inspect:result.update(passed=True,arms=metrology(b),enabled=False)
                else:
                    from ir_openarm.mirror_process import start_mirror
                    start_mirror(b,None,out/'events.jsonl',display_stack,args.no_mirror)
                    print('双臂静态保持：不会自动前往其他姿态。请承托双臂、清空周围，确保急停可达。',flush=True)
                    print('一次回车确认；3秒未使能倒计时。其他文字取消。运行中回车/Ctrl+C退出并失能。',flush=True)
                    if input().strip():raise RuntimeError('operator cancelled')
                    def watch():
                        try:input()
                        except EOFError:pass
                        finally:stop.set()
                    threading.Thread(target=watch,daemon=True).start()
                    result.update(run_hold(b,args.seconds,stop,sample))
    except (Exception,KeyboardInterrupt) as exc:
        result.update(passed=False,error=f'{type(exc).__name__}: {exc}')
    finally:
        (out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
        print(out/'result.json',flush=True)
    return 0 if result['passed'] else 2


def cli_main():
    from ..terminal_log import run_logged
    raise SystemExit(run_logged(main))


if __name__ == '__main__':
    cli_main()
