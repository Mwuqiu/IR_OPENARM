#!/usr/bin/env python3
"""Compare saved 14-axis tracking and motion plateaus, entirely offline."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read(run):
    plan=json.loads((run/'planned_path.json').read_text());start=None;rows=[]
    for line in (run/'events.jsonl').open():
        r=json.loads(line)
        if r['kind']=='diagnostic_start':start=r['monotonic_s']
        if r['kind'] in ('diagnostic_complete','diagnostic_blocked'):break
        if r['kind']=='sample' and start is not None:rows.append(r)
    t=np.array([r['monotonic_s']-start for r in rows])
    get=lambda side,key:np.degrees(np.array([[r['arms'][side][str(j)][key] for j in range(1,8)] for r in rows]))
    return plan,t,{s:{k:get(s,k) for k in ('q_rad','target_rad')} for s in ('left','right')}


def metrics(plan,t,data):
    result={}
    for s in data:
        result[s]=[]
        for j in range(7):
            phases=[p for p in plan['phases'] if p['joint']==j+1]
            lo,hi=phases[0]['start_s'],phases[-1]['end_s']
            mask=(t>=lo)&(t<=hi);q=data[s]['q_rad'][:,j];ref=data[s]['target_rad'][:,j]
            # Half-second displacement avoids the motor's biased, quantized dq.
            grid=np.arange(lo,hi-.5,.1);actual_delta=np.interp(grid+.5,t,q)-np.interp(grid,t,q)
            desired_delta=np.interp(grid+.5,t,ref)-np.interp(grid,t,ref)
            moving=abs(desired_delta)>.12
            stall=moving&(abs(actual_delta)<.025)
            error=q[mask]-ref[mask]
            result[s].append(dict(joint=j+1,rms_deg=float(np.sqrt(np.mean(error**2))),
                mean_signed_error_deg=float(np.mean(error)),span_ratio=float(np.ptp(q[mask])/np.ptp(ref[mask])),
                stalled_moving_fraction=float(np.sum(stall)/max(1,np.sum(moving))),
                peak_half_second_step_deg=float(max(abs(actual_delta))),
                peak_reference_half_second_step_deg=float(max(abs(desired_delta)))))
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,action='append',required=True)
    p.add_argument('--label',action='append',required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    if len(args.run)!=len(args.label):raise ValueError('one label per run required')
    args.out.mkdir(parents=True,exist_ok=True);fig,axes=plt.subplots(7,2,figsize=(17,22));summary={}
    colors=['#a0a0a0','#2277b8','#249450','#c84c37']
    for n,(run,label) in enumerate(zip(args.run,args.label)):
        plan,t,data=read(run);summary[label]=dict(source=str(run.resolve()),joints=metrics(plan,t,data),
            period_ms_p50_p99_max=np.percentile(np.diff(t)*1000,[50,99,100]).tolist())
        for col,s in enumerate(('left','right')):
            for j in range(7):
                phases=[ph for ph in plan['phases'] if ph['joint']==j+1];lo,hi=phases[0]['start_s'],phases[-1]['end_s'];mask=(t>=lo)&(t<=hi)
                ax=axes[j,col];center=plan['center_rad'][col][j]*180/np.pi
                if n==0:ax.plot(t[mask]-lo,data[s]['target_rad'][mask,j]-center,color='#e68a00',lw=1.6,label='Target')
                ax.plot(t[mask]-lo,data[s]['q_rad'][mask,j]-center,color=colors[n%len(colors)],lw=1.,label=label)
                ax.set_title(f'{s.title()} J{j+1}');ax.set_ylabel('Offset from target center (deg)');ax.grid(alpha=.2)
                if j==0:ax.legend(fontsize=8)
                if j==6:ax.set_xlabel('Time from joint-pair start (s)')
    fig.suptitle('14-axis low-speed tracking | identical commanded amplitudes\nFeedback compared with sent target; plateaus remain visible',fontsize=15)
    fig.tight_layout(rect=(0,0,1,.96));fig.savefig(args.out/'comparison_14_axes.png',dpi=130);plt.close(fig)
    (args.out/'comparison_metrics.json').write_text(json.dumps(summary,indent=2)+'\n')
    for label,r in summary.items():
        joints=[v for side in r['joints'].values() for v in side]
        print(label,json.dumps(dict(mean_rms_deg=float(np.mean([v['rms_deg'] for v in joints])),mean_stalled_moving_fraction=float(np.mean([v['stalled_moving_fraction'] for v in joints])),max_half_second_step_deg=max(v['peak_half_second_step_deg'] for v in joints))))


if __name__=='__main__':main()
