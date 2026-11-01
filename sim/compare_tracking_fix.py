#!/usr/bin/env python3
"""Compare immutable before/after tracking reports; assert identical trajectories."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--before',type=Path,required=True)
    p.add_argument('--after',type=Path,required=True)
    args=p.parse_args()
    old=json.loads((args.before/'report.json').read_text())['cases']
    new=json.loads((args.after/'report.json').read_text())['cases']
    # Older reports pooled left/right samples. Recompute their percentiles
    # per arm so one good arm cannot hide a failed arm in this comparison.
    for root,results in [(args.before,old),(args.after,new)]:
        for name,result in results.items():
            for layer in ('joint','cartesian'):
                if layer not in result or 'per_arm_p95_mm' in result[layer]:continue
                sides=('left','right') if '_both_' in name else (name.split('_')[1],)
                rows=[json.loads(line) for line in (root/f'{name}_{layer}.jsonl').read_text().splitlines()]
                per_arm={s:float(np.percentile([r['arms'][s]['intent_error_mm'] for r in rows],95)) for s in sides}
                result[layer]['error_p95_mm']=max(per_arm.values())
                result[layer]['per_arm_p95_mm']=per_arm
    plans=[json.loads((root/'plan.json').read_text()) for root in (args.before,args.after)]
    assert len(old)==len(new)==36
    for a,b in zip(plans[0]['cases'],plans[1]['cases']):
        for key in ('id','nodes_rad','times_s','settle_s'):
            assert a[key]==b[key],f'trajectory changed: {a["id"]} {key}'
        assert a['preflight']==b['preflight'],f'preflight changed: {a["id"]}'
    summary={'same_trajectories_and_preflight':True,'cases':{}}
    for key,rows in [('before',old),('after',new)]:
        tested=[v[layer] for v in rows.values() for layer in ('joint','cartesian') if layer in v]
        summary[key]={'runs':len(tested),'passed':sum(r['passed'] for r in tested),
            'aborted':sum(not r['completed'] for r in tested),
            'worst_p95_mm':max(r['error_p95_mm'] for r in tested),
            'worst_steady_mm':max(r['steady_max_mm'] for r in tested if r['steady_max_mm'] is not None)}
    cases=['normal_both_yaw','normal_both_lift','normal_both_reach','normal_both_diagonal','wide_both_reach']
    for name in cases:
        summary['cases'][name]={tag:{layer:rows[name][layer] for layer in ('joint','cartesian')}
                                for tag,rows in [('before',old),('after',new)]}
    (args.after/'comparison.json').write_text(json.dumps(summary,indent=2)+'\n')
    fig,axes=plt.subplots(2,1,figsize=(11,8),layout='constrained')
    x=np.arange(len(cases))
    for offset,rows,label in [(-.18,old,'Before'),(.18,new,'After')]:
        axes[0].bar(x+offset,[rows[n]['cartesian']['error_p95_mm'] for n in cases],.36,label=label)
    axes[0].set_xticks(x,[s.replace('_',' ') for s in cases],rotation=12,ha='right',fontsize=9)
    axes[0].axhline(20,color='red',ls='--',label='Acceptance 20 mm')
    axes[0].set_ylabel('Worst-arm TCP intent error p95 (mm)');axes[0].legend()
    for root,label in [(args.before,'Before'),(args.after,'After')]:
        rows=[json.loads(line) for line in (root/'normal_both_diagonal_cartesian.jsonl').read_text().splitlines()]
        for side,style in [('left','-'),('right','--')]:
            axes[1].plot([r['time_s'] for r in rows], [r['arms'][side]['intent_error_mm'] for r in rows],
                         style,label=f'{label}: {side}')
    axes[1].set(xlabel='Time (s)',ylabel='TCP intent error (mm)',title='Both arms, same normal-speed diagonal trajectory')
    axes[1].legend()
    for ax in axes:ax.grid(axis='y',alpha=.2)
    fig.suptitle('SIMULATION ONLY — same trajectories, PD, filter and safety thresholds\nBefore p95 for aborted runs includes only data before abort')
    fig.savefig(args.after/'comparison.png',dpi=160);plt.close(fig)
    print(json.dumps({k:v for k,v in summary.items() if k!='cases'},indent=2))


if __name__=='__main__':main()
