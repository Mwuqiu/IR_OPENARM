#!/usr/bin/env python3
"""把双臂J1–J7当前位置写为电机零位；不使能，不更改夹爪零位。"""
import argparse
from contextlib import ExitStack
from datetime import datetime
import json
import math
from pathlib import Path
import time
from zoneinfo import ZoneInfo
from serial.tools import list_ports
from ..ports import resolve_dual_ports
from ..paths import config_dir, logs_dir, repo_root as _repo_root, sim_dir as _sim_dir
from ir_openarm.bus import OpenArmBus
from .set_zero import preflight

IDS = tuple(range(1, 8))


def recheck_all(buses, before):
    """Every arm must remain disabled and still before the first zero write."""
    for side, bus in buses.items():
        for mid in IDS:
            row = bus.status(mid)
            if row is None or row['state_code'] != 0:
                raise RuntimeError(f'{side} J{mid}: 失能状态复核失败，未发送任何设零指令')
            if (not math.isfinite(row['angle_deg']) or
                    not math.isfinite(row['velocity_rad_s']) or
                    abs(row['angle_deg']-before[side][mid]['angle_deg']) > 1.0 or
                    abs(row['velocity_rad_s']) > .1):
                raise RuntimeError(f'{side} J{mid}: 位置变化超过1°或未静止，未发送任何设零指令')


def write_and_verify(buses, audit, save):
    for side, bus in buses.items():
        for mid in IDS:
            audit['attempted'].append({'side':side,'id':mid})
            save()  # Persist attempt BEFORE a possibly interrupted hardware write.
            bus.set_zero(mid)
            audit['sent'].append({'side':side,'id':mid})
            save()
            print(f'{side} J{mid} 已发送设零', flush=True)
    failures=[]
    for side, bus in buses.items():
        audit['after'][side]={}
        for mid in IDS:
            last=None
            for _ in range(10):
                time.sleep(.1)
                last=bus.status(mid)
                if last is not None and (last['state_code'] != 0 or abs(last['angle_deg']) <= 1.):
                    break
            audit['after'][side][mid]=last
            save()
            ok=last is not None and last['state_code']==0 and abs(last['angle_deg']) <= 1.
            print(f'{side} J{mid}: '+(f"{last['angle_deg']:+.3f}° state={last['state_code']}" if last else '无反馈')+(' 通过' if ok else ' 失败'),flush=True)
            if not ok: failures.append(f'{side} J{mid}')
    if failures: raise RuntimeError('设零后验证未全部通过：'+', '.join(failures)+'；先只读检查，不自动重发')
    audit['verified']=True
    save()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=config_dir()/'dual_arm_ports.json')
    args=p.parse_args()
    mapping=resolve_dual_ports(json.loads(args.config.read_text()),list(list_ports.comports()))
    now=datetime.now(ZoneInfo('Asia/Taipei'))
    out=logs_dir()/'zero'/f'{now:%Y%m%d_%H%M%S_%f}_dual_zero.json'
    out.parent.mkdir(parents=True,exist_ok=True)
    audit={'started_at':now.isoformat(),'ports':mapping,'motor_ids':list(IDS),
           'grippers_included':False,'before':{},'attempted':[],'sent':[],'after':{},'verified':False}
    def save(): out.write_text(json.dumps(audit,ensure_ascii=False,indent=2,allow_nan=False))
    save()
    try:
        with ExitStack() as stack:
            buses={s:stack.enter_context(OpenArmBus(v['device'])) for s,v in mapping.items()}
            for side,bus in buses.items():
                print(f'\n{side.upper()} {mapping[side]["device"]}：J1–J7只读预检',flush=True)
                audit['before'][side]=preflight(bus,IDS)
                save()
            print('\n将把两臂当前手动摆放姿态定义为J1–J7的新零位，覆盖旧电机零位；夹爪ID8保持原零位。',flush=True)
            if input('请确认两臂已扶稳并处于你要的机械零位。直接按回车继续，其他文字或Ctrl+C取消：').strip():
                audit['cancelled']=True;return 2
            audit['local_confirmation']=True;save()
            for n in (3,2,1):
                print(f'{n} 秒后写入；保持失能，请托稳双臂。',flush=True);time.sleep(1)
            recheck_all(buses,audit['before'])
            write_and_verify(buses,audit,save)
            print('双臂14个关节设零并回读验证完成，均为失能状态；夹爪零位未改。',flush=True)
            return 0
    except (KeyboardInterrupt,EOFError):
        audit['cancelled']=True
        print('\n已取消/中断；如已有attempted记录，可能部分写入，先只读检查。',flush=True)
        return 130
    except (OSError,RuntimeError,ValueError) as exc:
        audit['error']=str(exc)
        print(f'失败：{exc}；不自动重试设零。',flush=True)
        return 1
    finally:
        audit['finished_at']=datetime.now(ZoneInfo('Asia/Taipei')).isoformat();save()
        print(f'设零审计记录：{out}',flush=True)


def cli_main():
    from ..terminal_log import run_logged
    raise SystemExit(run_logged(main))


if __name__ == '__main__':
    cli_main()
