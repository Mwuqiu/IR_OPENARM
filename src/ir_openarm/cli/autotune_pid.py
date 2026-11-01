#!/usr/bin/env python3
"""小幅单轴自动PD搜索；保持重力补偿，Ki=0，完成后等待承托确认失能。"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

from ir_openarm.autotune import AutoTuneProgram
from ir_openarm.identification import IdentificationSession, collect, settings
from ir_openarm.paths import config_dir, logs_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', default='openarm')
    parser.add_argument('--axis', type=int, choices=range(1, 8), default=4)
    parser.add_argument('--config', type=Path, default=config_dir()/'identification_trial_20261022.json')
    parser.add_argument('--load-note', default='原夹爪固定开合，无外加负载')
    args = parser.parse_args()
    config = settings(args.config)
    program = AutoTuneProgram(config, args.axis)
    directory = logs_dir()/'autotune'/datetime.now().astimezone().strftime('%Y%m%d_%H%M%S_%f')
    directory.mkdir(parents=True, exist_ok=False)
    print(f'本次目录：{directory}', flush=True)
    print(f'J{args.axis} 自动PD搜索：原参数和4组邻近参数，各做±3°慢速往返；'
          '再用±2°轨迹复测原参数和优胜者。约135秒，其他轴保持原位。', flush=True)
    print('先承托，稳定后才撤承托；无人接触测试数据才有效。测试中回车/Ctrl+C为故障停止并失能，'
          '必须有防坠承托。完成后继续保持，承托后按回车失能。不自动覆盖配置。', flush=True)
    try:
        from ir_openarm.bus import OpenArmBus
        with OpenArmBus(args.port, timeout=.08, retries=2) as bus:
            session = IdentificationSession(bus, config)
            collect(session, directory/'samples.jsonl', 'autotune', 'pid_search',
                    'validation', args.load_note, axis=args.axis, program=program)
        report = program.report()
        (directory/'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
        (directory/'candidate_config.json').write_text(json.dumps(report['candidate_config'], ensure_ascii=False, indent=2)+'\n')
        print(f'已确认失能。结果：{report["status"]}；Ki=0；配置未自动应用。报告：{directory/"report.json"}')
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        (directory/'incomplete.json').write_text(json.dumps({'error': f'{type(exc).__name__}: {exc}',
                'recommendation': None, 'completed_trials': program.results}, ensure_ascii=False, indent=2)+'\n')
        print(f'停止，未生成推荐参数：{exc}；日志：{directory}', file=sys.stderr)
        return 1


def cli_main():
    from ..terminal_log import run_logged
    raise SystemExit(run_logged(main))


if __name__ == '__main__':
    cli_main()
