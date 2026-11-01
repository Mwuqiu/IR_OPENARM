#!/usr/bin/env python3
"""Plot all 14 joints from a recorded probe; never opens hardware devices.

Run with: uv run --with matplotlib --with numpy python sim/analyze_probe_tracking.py --run ...
"""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--out',type=Path)
    args=p.parse_args();out=args.out or args.run/'plots';out.mkdir(parents=True,exist_ok=True)
    start=None;blocked=None;duration=None;rows=[]
    for line in (args.run/'events.jsonl').open():
        try:r=json.loads(line)
        except json.JSONDecodeError:continue # running logs may end in a partial write
        if r['kind']=='approach_start':start=r['monotonic_s'];duration=r['plan']['times_s'][-1]
        elif r['kind']=='approach_blocked':blocked=r['monotonic_s']
        elif r['kind']=='sample' and start is not None and blocked is None:rows.append(r)
    if not rows:raise ValueError('No approach samples found')
    t=np.array([r['monotonic_s']-start for r in rows]);dt=np.diff(t)
    metrics={'source':str(args.run.resolve()),'window':'approach including final settling',
             'samples':len(rows),'time_s':float(t[-1]),
             'period_ms_p50_p95_p99_max':(np.percentile(dt,[50,95,99,100])*1000).tolist(),'arms':{}}
    figures={}
    titles={'position':'Position: sent target vs measured feedback',
            'velocity':'Velocity: sent target vs measured feedback',
            'error':'Position error: feedback minus sent target',
            'torque':'Torque: feedforward, estimated PD, estimated total and feedback'}
    for kind in titles:
        fig,axes=plt.subplots(7,2,figsize=(17,23),sharex=True)
        fig.suptitle(titles[kind]+'\nAll 14 joints | recorded hardware approach | '+args.run.name,fontsize=16,y=.995)
        figures[kind]=(fig,axes)
    for col,side in enumerate(('left','right')):
        metrics['arms'][side]=[]
        for j in range(1,8):
            ss=[r['arms'][side][str(j)] for r in rows]
            get=lambda k:np.array([r[k] for r in ss],dtype=float)
            q=np.degrees(get('q_rad'));ref=np.degrees(get('target_rad'));v=np.degrees(get('dq_rad_s'));rv=np.degrees(get('target_velocity_rad_s'));err=q-ref
            settle=t>=duration+2
            steady=float(np.median(err[settle])) if settle.any() else float(err[-1])
            plateau=[];a=0
            for b in range(1,len(t)+1):
                if b<len(t) and abs(q[b]-q[a])<1e-4:continue
                if t[a]>=1 and t[b-1]<=duration-1 and t[b-1]-t[a]>=.15 and abs(ref[b-1]-ref[a])>=.15:
                    plateau.append(dict(start_s=float(t[a]),duration_s=float(t[b-1]-t[a]),target_travel_deg=float(abs(ref[b-1]-ref[a]))))
                a=b
            metrics['arms'][side].append(dict(joint=j,kp=float(ss[-1]['kp']),kd=float(ss[-1]['kd']),
                target_excursion_deg=float(np.ptp(ref)),measured_excursion_deg=float(np.ptp(q)),
                steady_error_deg=steady,peak_error_deg=float(max(abs(err))),
                target_peak_speed_deg_s=float(max(abs(rv))),feedback_peak_speed_deg_s=float(max(abs(v))),
                plateaus=plateau,peak_estimated_torque_nm=float(max(abs(get('command_estimate_nm'))))))
            for kind,(fig,axes) in figures.items():
                ax=axes[j-1,col];ax.set_title(f'{side.title()} J{j} | Kp={ss[-1]["kp"]:g}, Kd={ss[-1]["kd"]:g} | final error {steady:+.2f} deg',fontsize=10)
                if kind=='position':
                    ax.plot(t,ref,label='Sent target',color='#e68a00',lw=1.8);ax.plot(t,q,label='Measured',color='#1769aa',lw=1.2);ax.set_ylabel('deg')
                elif kind=='velocity':
                    ax.plot(t,rv,label='Sent velocity',color='#e68a00',lw=1.8);ax.plot(t,v,label='Feedback velocity',color='#1769aa',lw=1);ax.set_ylabel('deg/s')
                elif kind=='error':
                    ax.axhspan(-np.degrees(.02),np.degrees(.02),color='#5b9e63',alpha=.15,label='Start tolerance +/-1.15 deg')
                    ax.plot(t,err,color='#a32f51',label='Measured - target');ax.axhline(0,color='gray',lw=.6);ax.set_ylabel('deg')
                else:
                    for k,label,color in [('feedforward_nm','Gravity FF','#8c6bb1'),('pd_nm','Estimated PD','#e68a00'),('command_estimate_nm','Estimated total','#238b45'),('torque_feedback_nm','Torque feedback','#1769aa')]:ax.plot(t,get(k),label=label,color=color,lw=1,alpha=.85)
                    ax.set_ylabel('Nm')
                ax.axvline(duration,color='gray',ls='--',lw=.8);ax.grid(alpha=.2)
                if j==1:ax.legend(loc='best',fontsize=8)
                if j==7:ax.set_xlabel('Time from approach start (s); dashed line = end of target motion')
    for kind,(fig,axes) in figures.items():
        fig.tight_layout(rect=(0,0,1,.975));fig.savefig(out/f'all_joints_{kind}.png',dpi=145);fig.savefig(out/f'all_joints_{kind}.pdf');plt.close(fig)
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
    print(out.resolve())

if __name__=='__main__':main()
