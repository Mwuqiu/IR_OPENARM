#!/usr/bin/env python3
"""Static inspection of large-motion probe reports and gravity comparison."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    p.add_argument('--comparison',type=Path,required=True)
    args=p.parse_args()
    current=json.loads((args.directory/'report.json').read_text())
    comparison=json.loads((args.comparison/'report.json').read_text())
    keys=list(comparison['cases'])
    fig=plt.figure(figsize=(13,10))
    fig.subplots_adjust(left=.08,right=.94,bottom=.08,top=.90,wspace=.28,hspace=.45)
    ax=fig.add_subplot(221)
    x=np.arange(len(keys))
    for offset,root,layer,label in [(-.3,current,'joint','Current FF / joint'),(-.1,current,'cartesian','Current FF / Cartesian'),
                                  (.1,comparison,'joint','Full gravity / joint'),(.3,comparison,'cartesian','Full gravity / Cartesian')]:
        ax.bar(x+offset,[root['cases'][k].get(layer,{}).get('error_p95_mm',float('nan')) for k in keys],.2,label=label)
    ax.axhline(20,color='red',ls='--',lw=1,label='Acceptance: 20 mm')
    ax.set_xticks(x,keys,rotation=15,ha='right',fontsize=8)
    ax.set_ylabel('TCP intent error p95 (mm)');ax.legend(fontsize=7)
    ax=fig.add_subplot(222,projection='3d')
    path=args.directory/'normal_left_yaw_joint.jsonl'
    rows=[json.loads(x) for x in path.read_text().splitlines()]
    for key,label in [('reference_tcp_m','Requested'),('actual_tcp_m','Actual (current FF)')]:
        points=np.array([r['arms']['left'][key] for r in rows])*1000
        ax.plot(*points.T,label=label)
    ax.set(xlabel='X (mm)',ylabel='Y (mm)',zlabel='Z (mm)',title='Normal-speed left yaw')
    ax.legend(fontsize=8)
    ax=fig.add_subplot(212)
    for folder,layer,label in [(args.directory,'joint','Current FF / joint'),(args.directory,'cartesian','Current FF / Cartesian'),
                              (args.comparison,'joint','Full gravity / joint'),(args.comparison,'cartesian','Full gravity / Cartesian')]:
        rows=[json.loads(x) for x in (folder/f'normal_left_yaw_{layer}.jsonl').read_text().splitlines()]
        ax.plot([r['time_s'] for r in rows],[r['arms']['left']['intent_error_mm'] for r in rows],label=label)
    ax.axhline(50,color='red',ls='--',label='Abort: 50 mm')
    ax.set(xlabel='Time (s)',ylabel='TCP intent error (mm)');ax.legend(fontsize=8)
    ax.grid(alpha=.25)
    fig.suptitle('SIMULATION ONLY — hardware PD/limits; ideal torque plant, no external metrology')
    output=args.directory/'diagnostics.png';fig.savefig(output,dpi=160);plt.close(fig)
    print(output.resolve())


if __name__=='__main__':main()
