#!/usr/bin/env python3
"""Plot saved offline diagnostics; no device IO or simulation execution."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    report = json.loads((args.directory/'report.json').read_text())
    cases = [(name, data['arms'][name.split('_')[0]])
             for name, data in report['cases'].items() if name.startswith(('left_', 'right_'))]
    if not cases:
        raise ValueError('requires a synthetic benchmark report')
    fig, axes = plt.subplots(2, 1, figsize=(12, 9), constrained_layout=True)
    x = np.arange(len(cases))
    for offset, key, label in [(-.18, 'filtered_mm', 'Filtered target to FK'),
                               (.18, 'intent_mm', 'Input intent to FK')]:
        axes[0].bar(x+offset, [row[key]['p95'] for _, row in cases], .36, label=label)
    axes[0].set_xticks(x, [name for name, _ in cases], rotation=65, ha='right', fontsize=8)
    axes[0].set_ylabel('Position error p95 (mm)')
    axes[0].legend()
    rows = [json.loads(line) for line in (args.directory/'left_circle_trace.jsonl').read_text().splitlines()]
    rows = [r for r in rows if r['tracking']['left']['engaged']]
    for key, label in [('filtered_target', 'Filtered target to FK'), ('intent', 'Input intent to FK')]:
        errors = [1000*np.linalg.norm(np.array(r['tracking']['left'][key]['position_m'])-
                                      r['tracking']['left']['actual_tcp']['position_m']) for r in rows]
        axes[1].plot([r['receive_s'] for r in rows], errors, label=label)
    axes[1].set(xlabel='Replay time (s)', ylabel='Position error (mm)', title='Left arm circle')
    axes[1].legend()
    for axis in axes:
        axis.grid(axis='y', alpha=.25)
    fig.suptitle('SIMULATION ONLY — small trajectories near ready pose; uncalibrated wrist-origin TCP')
    output = args.directory/'tracking_errors.png'
    fig.savefig(output, dpi=160)
    plt.close(fig)
    print(output.resolve())


if __name__ == '__main__':
    main()
