#!/usr/bin/env python3
"""Offline all-axis diagnostic charts. Report observed onset torque, not true friction."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);args=p.parse_args()
    out=args.run/'plots';out.mkdir(exist_ok=True)
    plan=json.loads((args.run/'planned_path.json').read_text());start=None;rows=[]
    for line in (args.run/'events.jsonl').open():
        try:r=json.loads(line)
        except json.JSONDecodeError:continue
        if r['kind']=='diagnostic_start':start=r['monotonic_s']
        if r['kind'] in ('diagnostic_complete','diagnostic_blocked'):break
        if r['kind']=='sample' and start is not None:rows.append(r)
    if len(rows)<2:raise ValueError('Not enough diagnostic samples for plotting')
    t=np.array([r['monotonic_s']-start for r in rows]);get=lambda s,j,k:np.array([r['arms'][s][str(j)][k] for r in rows])
    result={'diagnostic_only':True,'source':str(args.run.resolve()),'samples':len(rows),
      'period_ms_p50_p95_p99_max':np.percentile(np.diff(t)*1000,[50,95,99,100]).tolist(),
      'interpretation':'Observed onset torques include gravity-model error, coupling and drive effects; not identified friction coefficients.', 'arms':{}}
    figures={}
    for kind,title in [('position','Position: sent target / feedback'),('velocity','Velocity: sent / feedback'),('torque','Torque during each joint-pair segment'),('full_session','Position across complete diagnostic')]:
        fig,axes=plt.subplots(7,2,figsize=(17,22),sharex=kind=='full_session')
        fig.suptitle('All 14 joints | '+title+'\n'+args.run.name,fontsize=16,y=.995);figures[kind]=(fig,axes)
    for col,s in enumerate(('left','right')):
        result['arms'][s]=[]
        for j in range(1,8):
            phases=[x for x in plan['phases'] if x['joint']==j];lo=phases[0]['start_s'];hi=phases[-1]['end_s']
            mask=(t>=lo-1)&(t<=hi+1);q=np.degrees(get(s,j,'q_rad'));target=np.degrees(get(s,j,'target_rad'))
            item={'joint':j,'target_range_deg':float(np.ptp(target[mask])) if mask.any() else 0.,
                  'feedback_range_deg':float(np.ptp(q[mask])) if mask.any() else 0.,'motions':[]}
            for phase in phases:
                pm=(t>=phase['start_s'])&(t<phase['end_s']);ids=np.flatnonzero(pm)
                if not len(ids):continue
                if phase['name'].endswith('dwell'):
                    last=ids[t[ids]>=phase['end_s']-.5]
                    if len(last):item.setdefault('dwell_errors_deg',{})[phase['name']]=float(np.median((q-target)[last]))
                    continue
                # Relative displacement avoids treating a nonzero encoded dq
                # (zero quantization bias) as true physical breakaway motion.
                dq=q[ids]-q[ids[0]];direction=float(np.sign(target[ids[-1]]-target[ids[0]]))
                crossed=np.flatnonzero(direction*dq>.1)
                onset=None
                for k in crossed:
                    tail=ids[k:];window=tail[t[tail]<=t[ids[k]]+.15]
                    if len(window)>=3 and np.all(direction*(q[window]-q[ids[0]])>.08):onset=int(ids[k]);break
                entry={'phase':phase['name'],'start_s':phase['start_s'],'end_s':phase['end_s'],
                       'recorded_to_end':bool(t[-1]>=phase['end_s']-.1),'moved':onset is not None}
                if onset is not None:
                    before=max(int(ids[0]),onset-1)
                    entry.update(onset_time_s=float(t[onset]),onset_delay_s=float(t[onset]-phase['start_s']),
                      estimated_total_before_onset_nm=float(get(s,j,'command_estimate_nm')[before]),
                      feedback_torque_before_onset_nm=float(get(s,j,'torque_feedback_nm')[before]),
                      estimated_non_gravity_before_onset_nm=float(get(s,j,'command_estimate_nm')[before]-get(s,j,'gravity_model_nm')[before]))
                item['motions'].append(entry)
            result['arms'][s].append(item)
            for kind,(fig,axes) in figures.items():
                ax=axes[j-1,col];m=np.ones(len(t),dtype=bool) if kind=='full_session' else mask
                x=t[m] if kind=='full_session' else t[m]-lo
                if kind in ('position','full_session'):
                    ax.plot(x,target[m],label='Sent target',color='#e68a00');ax.plot(x,q[m],label='Feedback',color='#1769aa');ax.set_ylabel('deg')
                elif kind=='velocity':
                    ax.plot(x,np.degrees(get(s,j,'target_velocity_rad_s')[m]),label='Sent velocity',color='#e68a00');ax.plot(x,np.degrees(get(s,j,'dq_rad_s')[m]),label='Feedback velocity',color='#1769aa');ax.set_ylabel('deg/s')
                else:
                    for key,label,color in [('feedforward_nm','Gravity FF','#8c6bb1'),('pd_nm','PD estimate','#e68a00'),('command_estimate_nm','Total estimate','#238b45'),('torque_feedback_nm','Torque feedback','#1769aa')]:ax.plot(x,get(s,j,key)[m],label=label,color=color,lw=.9)
                    ax.set_ylabel('Nm')
                if kind!='full_session':
                    for phase in phases:ax.axvline(phase['start_s']-lo,color='gray',lw=.5,alpha=.5)
                    ax.set_xlim(-1,hi-lo+1)
                ax.set_title(f'{s.title()} J{j} | target span {item["target_range_deg"]:.2f} deg; measured {item["feedback_range_deg"]:.2f} deg',fontsize=9)
                ax.grid(alpha=.2)
                if j==1:ax.legend(fontsize=7)
                if j==7:ax.set_xlabel('Session time (s)' if kind=='full_session' else 'Time from this joint-pair segment (s)')
    for kind,(fig,axes) in figures.items():
        fig.tight_layout(rect=(0,0,1,.97));fig.savefig(out/f'all_joints_{kind}.png',dpi=145);fig.savefig(out/f'all_joints_{kind}.pdf');plt.close(fig)
    (out/'metrics.json').write_text(json.dumps(result,indent=2)+'\n')
    print(out.resolve())

if __name__=='__main__':main()
