#!/usr/bin/env python3
"""Offline sensitivity study; synthetic friction is not a calibrated digital twin."""
import argparse
import json
import math
from pathlib import Path
import sys
import time
import mujoco
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from ir_openarm.bounded_compensation import BoundedCompensator
from ir_openarm.tracking_probe import SIDES,make_sim,set_q,sample,Clearance


def simulate(plan,bands,biases,friction_scale,strength,out,gains=None,compensation_velocity_scale_rad_s=.015,control_hz=30,compensation_bias_nm=None,physical_bands_nm=None,compensation_width_nm=None):
    sim=make_sim();set_q(sim,np.array(plan['nodes_rad'][0]));sim.release();clear=Clearance(sim)
    if gains is not None:
        sim.config.update(kp=gains['kp'],kd=gains['kd'])
    compensators={s:BoundedCompensator(bands[s],[1.,1.,1.,1.,.3,.3,.2],velocity_scale_rad_s=compensation_velocity_scale_rad_s,bias_nm=compensation_bias_nm[s] if compensation_bias_nm else None,friction_nm=compensation_width_nm[s] if compensation_width_nm else None) for s in SIDES}
    for s in SIDES:
        sim.model.dof_frictionloss[sim.arms[s]['dof']]=friction_scale*np.asarray((physical_bands_nm or bands)[s])
        sim.data.qfrc_applied[sim.arms[s]['dof']]=-np.asarray(biases[s])
    if control_hz not in (30,60):raise ValueError('unsupported simulation control rate')
    dt=1/control_hz;remainder=0.;rows=[];peak_torque=0.;peak_speed=0.;reason=None;gap=.25
    with out.open('x') as trace:
        for n in range(math.ceil((plan['times_s'][-1]+3)/dt)+1):
            t=n*dt;q,v=sample(plan,t);extras={}
            for j,s in enumerate(SIDES):
                a=sim.arms[s];extras[s]=compensators[s].step(q[j]-sim.data.qpos[a['q']],v[j],dt,strength)
            remainder+=dt;steps=int((remainder+1e-10)/sim.model.opt.timestep);remainder-=steps*sim.model.opt.timestep
            for _ in range(steps):
                sim.gravity.qpos[:]=sim.data.qpos;sim.gravity.qvel[:]=0;mujoco.mj_forward(sim.model,sim.gravity)
                for j,s in enumerate(SIDES):
                    a=sim.arms[s];tau=np.asarray(sim.config['kp'])*(q[j]-sim.data.qpos[a['q']])+np.asarray(sim.config['kd'])*(v[j]-sim.data.qvel[a['dof']])+sim.probe_scales[s]*sim.gravity.qfrc_bias[a['dof']]+extras[s]
                    cap=sim.model.actuator_ctrlrange[a['act'],1]
                    if np.any(abs(tau)>cap):reason='torque cap';break
                    peak_torque=max(peak_torque,float(max(abs(tau))));sim.data.ctrl[a['act']]=tau
                if reason:break
                mujoco.mj_step(sim.model,sim.data)
            mujoco.mj_forward(sim.model,sim.data)
            actual=np.array([sim.data.qpos[sim.arms[s]['q']] for s in SIDES]);velocity=np.array([sim.data.qvel[sim.arms[s]['dof']] for s in SIDES]);peak_speed=max(peak_speed,float(np.max(abs(velocity))))
            if not np.isfinite(actual).all() or not np.isfinite(velocity).all():reason='nonfinite'
            if peak_speed>.6:reason='speed above experimental 0.6rad/s'
            for j,s in enumerate(SIDES):
                lo,hi=sim.arms[s]['limits'].T
                if np.any(actual[j]<lo) or np.any(actual[j]>hi):reason='working limit'
            if np.max(abs(actual-q))>.15:reason='tracking envelope'
            if n%3==0:
                gap=min(gap,clear.minimum())
                if gap<.02:reason='model clearance below 20mm'
            row=dict(time_s=t,target=q.tolist(),actual=actual.tolist(),velocity=velocity.tolist(),extra_nm={s:v.tolist() for s,v in extras.items()})
            trace.write(json.dumps(row)+'\n');rows.append(row)
            if reason:break
    t=np.array([r['time_s'] for r in rows]);actual=np.array([r['actual'] for r in rows]);target=np.array([r['target'] for r in rows]);velocity=np.array([r['velocity'] for r in rows]);joint_metrics={s:[] for s in SIDES}
    for j in range(7):
        phases=[p for p in plan['phases'] if p['joint']==j+1];lo=phases[0]['start_s'];hi=phases[-1]['end_s'];active=(t>=lo)&(t<=hi)
        if not active.any():continue
        last=(t>=hi-.5)&(t<=hi)
        for side,s in enumerate(SIDES):
            err=np.degrees(actual[active,side,j]-target[active,side,j]);span=np.ptp(actual[active,side,j]);refspan=np.ptp(target[active,side,j]);
            joint_metrics[s].append(dict(joint=j+1,rms_error_deg=float(np.sqrt(np.mean(err**2))),span_ratio=float(span/refspan),stop_error_deg=float(np.mean(abs(np.degrees(actual[last,side,j]-target[last,side,j])))) if last.any() else None,stop_speed_rad_s=float(np.max(abs(velocity[last,side,j]))) if last.any() else None))
    scores=[r['rms_error_deg'] for ss in joint_metrics.values() for r in ss]
    return dict(synthetic=True,friction_scale=friction_scale,strength=strength,completed=reason is None,stop_reason=reason,peak_speed_rad_s=peak_speed,peak_torque_nm=peak_torque,min_clearance_m=gap,mean_joint_rms_deg=float(np.mean(scores)) if scores else None,joints=joint_metrics)


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);args=p.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    evidence=json.loads((ROOT/'logs/friction_probe_real/20261027_233619_542847/plots/detailed_analysis.json').read_text())
    bands={s:[r['observed_endpoint_torque_band_nm']['halfwidth'] for r in evidence['joints'][s]] for s in SIDES};biases={s:[r['observed_endpoint_torque_band_nm']['midpoint'] for r in evidence['joints'][s]] for s in SIDES}
    # Reuse the exact fixed excitation already used by hardware; start ready.
    plan=json.loads((ROOT/'logs/friction_probe_ready_20261027/ready_plan.json').read_text())
    (args.out/'candidate_bounds.json').write_text(json.dumps(dict(active=False,provisional=True,bands_nm=bands,biases_for_synthetic_model_only=biases,error_scale_rad=.01,velocity_scale_rad_s=.015,rate_nm_s=[1.,1.,1.,1.,.3,.3,.2]),indent=2)+'\n')
    results=[]
    for scale in (.5,1.,1.5):
        for strength in (0.,.5,.75,1.):
            r=simulate(plan,bands,biases,scale,strength,args.out/f'scale_{scale}_strength_{strength}.jsonl');results.append(r)
            print(json.dumps({k:v for k,v in r.items() if k!='joints'}),flush=True)
            (args.out/'summary.json').write_text(json.dumps(dict(synthetic_only=True,hardware_started=False,limitations='Friction and bias inferred from a single bounded cycle; simulations assess sensitivity, not true stability or hardware performance.',results=results),indent=2)+'\n')

if __name__=='__main__':main()
