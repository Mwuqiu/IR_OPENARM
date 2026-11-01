#!/usr/bin/env python3
"""Read-only inspection, bounded hold/sweep acquisition and offline empirical fitting."""
import argparse
from datetime import datetime
from glob import glob
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

from ir_openarm.identification import IdentificationSession, PosePreparationError, collect, fingerprint, settings
from ir_openarm.paths import config_dir, logs_dir, repo_root as _repo_root


def collect_batch(session, directory, load_note, resume=False):
    """Retry pre-enable pose rejection; stop on faults after enable."""
    directory = Path(directory)
    if not resume:
        directory.mkdir(parents=True, exist_ok=False)
    plan = [(f'pose{i:02}', 'train') for i in range(1, 6)] + [(f'check{i:02}', 'validation') for i in range(1, 3)]
    manifest = {'load_note': load_note, 'complete': False, 'completed': [],
                'plan': [{'label': label, 'split': split} for label, split in plan]}
    manifest_path = directory/'batch.json'
    if resume:
        manifest = json.loads(manifest_path.read_text())
        if manifest['load_note'] != load_note:
            raise ValueError('续采负载备注必须与原批次一致')
        from ir_openarm.identification_fit import load_runs
        completed_paths = []
        for label in manifest['completed']:
            old_path = directory / manifest.get('completed_paths', {}).get(label, f'{label}.jsonl')
            completed_paths.append(old_path)
        if completed_paths:
            runs = load_runs(completed_paths)
            if len(runs) != len(completed_paths):
                raise ValueError('已完成记录校验失败，停止续采')
            from ir_openarm.identification import fingerprint
            old_meta = runs[0]['meta']
            current_files = fingerprint([_repo_root()/p if _repo_root() and not Path(p).is_absolute() else Path(p)
                                     for p in old_meta['files']])
            if current_files != old_meta['files'] or old_meta['side'] != session.config['side'] or old_meta['config'] != session.config:
                raise ValueError('模型、负载或配置已变化，不能混合续采')
        manifest.pop('error', None)
    def save():
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    save()
    print(f'批量采集目录：{directory}', flush=True)
    try:
        for index, (label, split) in enumerate(plan, 1):
            if label in manifest['completed']:
                print(f'[{index}/7] {label} 已完成，跳过。', flush=True)
                continue
            while True:
                print(f'\n[{index}/7] {label}（{split}）。确认已失能后，承托并手动摆好不同姿态；按回车开始只读预检，其他文字取消。', flush=True)
                if input().strip():
                    raise RuntimeError('batch cancelled before preflight')
                path = directory/f'{label}.jsonl'
                attempt = 1
                while path.exists():
                    attempt += 1
                    path = directory/f'{label}_attempt{attempt}.jsonl'
                try:
                    collect(session, path, 'hold', label, split, load_note)
                    break
                except PosePreparationError as exc:
                    print(f'尚未使能，本姿态需要调整：{exc}。请承托、向允许范围内部调整并托稳，再按回车重试；已有数据保留。', flush=True)
            manifest['completed'].append(label)
            manifest.setdefault('completed_paths', {})[label] = path.name
            save()
            print(f'{label} 已完成并确认失能。', flush=True)
        manifest['complete'] = True
        save()
        print('7个姿态已采集完成；仍需检查姿态差异、数据质量和独立验证结果。', flush=True)
    except BaseException as exc:
        manifest['error'] = f'{type(exc).__name__}: {exc}'
        save()
        raise
    return directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    for mode in ('inspect', 'hold', 'sweep', 'batch'):
        p=sub.add_parser(mode)
        p.add_argument('--port', default='openarm', help='默认按 USB 身份查找 openarm；也可指定串口路径')
        p.add_argument('--config', type=Path, default=config_dir()/'identification.json')
        if mode == 'batch':
            p.add_argument('--resume', type=Path, help='从现有批次目录继续未完成姿态')
        if mode != 'inspect':
            if mode != 'batch':
                p.add_argument('--label', required=True, help='unique pose/run label')
                p.add_argument('--split', choices=['train','validation'], required=True)
            p.add_argument('--load-note', required=True, help='fixed payload and gripper description')
            p.add_argument('--out', type=Path)
        if mode == 'sweep':
            p.add_argument('--axis', type=int, choices=range(1,8), required=True)
            p.add_argument('--period', type=float, help='>=8 seconds; default 12')
    p=sub.add_parser('fit')
    p.add_argument('logs', nargs='+', help='log paths or quoted glob patterns')
    p.add_argument('--out', type=Path, required=True, help='fresh output folder')
    p.add_argument('--torque-verified', action='store_true', help='use feedback torque only after verifying its scale/sign/repeatability')
    args=parser.parse_args()
    try:
        if args.mode == 'fit':
            from ir_openarm.identification_fit import load_runs, fit_runs, write_report
            paths=[]
            for pattern in args.logs:
                matches=glob(pattern)
                if not matches:
                    raise ValueError(f'no logs matched: {pattern}')
                paths.extend(matches)
            report=fit_runs(load_runs(paths), torque_verified=args.torque_verified)
            write_report(report,args.out)
            print(args.out/'report.md')
            return 0
        config=settings(args.config)
        if args.mode=='sweep' and args.period is not None:
            if not 8 <= args.period <= 60:
                raise ValueError('period must be 8..60 seconds')
            config['sweep_period_s']=args.period
        from ir_openarm.bus import OpenArmBus
        with OpenArmBus(args.port, timeout=.08, retries=2) as bus:
            session=IdentificationSession(bus,config)
            if args.mode=='inspect':
                state=session.preflight(enforce_pose=False)
                diagnostics=session.pose_diagnostics(state)
                pose_ok=all(row['status']=='ok' for row in diagnostics.values())
                gravity=session.gravity.torque({i:state[i]['q_rad'] for i in state}) if pose_ok else None
                print(f'只读诊断（未使能）：{"左臂" if config["side"] == "left" else "右臂"}')
                print('方向/零位与实测限位文件：'+', '.join(str(p) for p in session.mapping_paths))
                if config['side'] == 'right' and not all(p.exists() for p in session.mapping_paths):
                    print('右臂标定尚不完整：缺少文件时使用方向+1、偏移0和右臂模型限位；读数通过不代表实物零位、方向或机械行程已验证。')
                print('关节    电机角°    关节角°    允许运动范围°（含余量）    状态')
                labels={'ok':'正常','inside_margin':'在软限位内，但进入预留余量','outside_limits':'超软限位；核对零位/多圈角度'}
                for i,row in diagnostics.items():
                    lo,hi=row['motion_allowed_deg']
                    print(f'J{i} {row["motor_deg"]:10.2f} {row["joint_deg"]:10.2f} [{lo:7.2f}, {hi:7.2f}]  {labels[row["status"]]}')
                print(json.dumps({'mode':'read_only', 'side':config['side'], 'joints':state,
                                  'joint_degrees':{i:round(state[i]['q_rad']*180/3.141592653589793,2) for i in state},
                                  'gravity_model_nm':gravity, 'selected_limits_rad':session.ranges,
                                  'pose_diagnostics':diagnostics, 'pose_ready_for_motion':pose_ok,
                                  'gravity_note':'suppressed until joint pose/mapping is valid' if not pose_ok else 'model estimate',
                                  'temperature':'unavailable'},ensure_ascii=False,indent=2))
                return 0
            stamp=datetime.now(ZoneInfo('Asia/Taipei')).strftime('%Y%m%d_%H%M%S_%f')
            if args.mode == 'batch':
                if args.resume and args.out:
                    raise ValueError('--resume 与 --out 不能同时指定')
                collect_batch(session, args.resume or args.out or logs_dir()/'identification'/f'batch_{stamp}', args.load_note, resume=bool(args.resume))
                return 0
            path=args.out or logs_dir()/'identification'/f'{args.mode}_{stamp}.jsonl'
            collect(session,path,args.mode,args.label,args.split,args.load_note,getattr(args,'axis',4))
            print(f'已结束并确认失能，日志：{path}')
        return 0
    except (Exception,KeyboardInterrupt) as exc:
        print(f'停止：{exc}',file=sys.stderr)
        return 1


def cli_main():
    from ..terminal_log import run_logged
    raise SystemExit(run_logged(main))


if __name__ == '__main__':
    cli_main()
