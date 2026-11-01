"""Bounded dual-arm low-speed diagnostic; no tracking acceptance evidence."""
import argparse
import json
import math
from pathlib import Path
import mujoco
import numpy as np
from ir_openarm.tracking_probe import ROOT,SIDES,Clearance,build_case,digest,make_sim,profile,run_case,sample,set_q
from ir_openarm.probe_approach import plan_approach

AMPLITUDE_DEG=[3.,3.,3.,3.,3.,3.,1.5]
DEFAULT_VALIDATION=ROOT/'logs/friction_probe_start_20261028/validation.json'
FILES=['friction_probe_real.py','sim/friction_probe.py','sim/analyze_friction_probe.py',
       'sim/tracking_probe.py','sim/clearance_parts.py','sim/probe_approach.py','sim/vr_core.py',
       'ir_openarm/vr_hardware.py','ir_openarm/bus.py','ir_openarm/identification.py',
       'gravity_drag.py','ir_openarm/mirror_process.py','sim/hardware_mirror.py',
       'config/vr_hardware.json','config/dual_arm_ports.json','config/gravity_drag_left.json',
       'config/gravity_drag_right.json','config/joint_calibration.json','config/joint_calibration_right.json',
       'joint_ranges.json','joint_ranges_right.json','sim/openarm_v2_teleop.xml','sim/vr_neck_config.json']


def fingerprints():return {f:digest(ROOT/f) for f in FILES}


def validate_artifact(path=DEFAULT_VALIDATION):
    v=json.loads(Path(path).read_text())
    if v.get('schema')!=1 or v.get('diagnostic_only') is not True or v.get('profile')!=profile():
        raise ValueError('diagnostic validation/profile mismatch; rerun offline validation')
    if v.get('files')!=fingerprints():raise ValueError('diagnostic source/config changed; rerun offline validation')
    if not v.get('scenarios') or not all(x.get('passed') is True for x in v['scenarios']):
        raise ValueError('diagnostic offline validation incomplete')
    for r in v['scenarios']:
        if digest(Path(path).parent/r['trace'])!=r['trace_sha256']:
            raise ValueError('diagnostic simulation trace changed')
    return v


def build_plan(sim,clearance=None):
    """Keep the current measured start; never silently recapture after screening."""
    clear=clearance or Clearance(sim)
    ready=build_case(sim,'check','both','yaw')
    approach=plan_approach(sim,ready,clear)
    center=np.array(ready['nodes_rad'][0]);nodes=list(approach['nodes_rad']);times=list(approach['times_s'])
    phases=[dict(name='prepare',joint=None,start_s=0.,end_s=times[-1])]
    def add(q,seconds,name,joint):
        start=times[-1];nodes.append(np.asarray(q).tolist());times.append(start+seconds)
        phases.append(dict(name=name,joint=joint,start_s=start,end_s=times[-1]))
    add(center,5.,'baseline',None)
    for j,amplitude in enumerate(AMPLITUDE_DEG):
        plus=center.copy();minus=center.copy()
        plus[:,j]+=math.radians(amplitude);minus[:,j]-=math.radians(amplitude)
        add(plus,6.,'positive',j+1);add(plus,2.,'positive_dwell',j+1)
        add(minus,12.,'negative',j+1);add(minus,2.,'negative_dwell',j+1)
        add(center,6.,'return',j+1);add(center,2.,'center_dwell',j+1)
    plan=dict(id='dual_low_speed_diagnostic',side='both',stage='check',pattern='diagnostic',
              diagnostic_only=True,nodes_rad=nodes,times_s=times,settle_s=3.,phases=phases,
              amplitude_deg=AMPLITUDE_DEG,center_rad=center.tolist())
    plan['screen']=screen(sim,plan,clear)
    return plan


def phase_at(plan,t):
    for phase in plan['phases']:
        if t<phase['end_s']-1e-9:return phase
    return plan['phases'][-1]


def screen(sim,plan,clearance):
    nodes=np.asarray(plan['nodes_rad']);times=np.asarray(plan['times_s'])
    if nodes.ndim!=3 or nodes.shape[1:]!=(2,7) or not np.isfinite(nodes).all() or not np.isfinite(times).all() or np.any(np.diff(times)<=0):
        raise ValueError('invalid diagnostic path')
    for n,s in enumerate(SIDES):
        lo,hi=sim.arms[s]['limits'].T
        if np.any(nodes[:,n]<lo) or np.any(nodes[:,n]>hi):raise ValueError(f'{s}: diagnostic path outside working interval')
    # Quintic extrema; checked in addition to sampled geometry/Cartesian speed.
    delta=np.max(np.abs(np.diff(nodes,axis=0)),axis=(1,2));duration=np.diff(times)
    speed=float(max(1.875*delta/duration));accel=float(max(5.774*delta/duration**2));jerk=float(max(60*delta/duration**3))
    if speed>.25+1e-9 or accel>.5+1e-9 or jerk>4+1e-9:raise ValueError('diagnostic path exceeds derivative bounds')
    scratch=mujoco.MjData(sim.model);scratch.qpos[:]=sim.data.qpos
    count=math.ceil(times[-1]*120);dt=times[-1]/count;gap=.25;tcp_speed=0.;prior=None
    for t in np.linspace(0,times[-1],count+1):
        set_q(sim,sample(plan,t)[0],scratch);gap=min(gap,clearance.minimum(scratch))
        if gap<.02:raise ValueError(f'diagnostic path clearance {gap*1000:.2f}mm below 20mm at {t:.3f}s')
        tcp=np.array([sim.tcp(s,scratch)[0] for s in SIDES])
        if prior is not None:tcp_speed=max(tcp_speed,float(max(np.linalg.norm(tcp-prior,axis=1)))/dt)
        prior=tcp
    if tcp_speed>.08+1e-6:raise ValueError('diagnostic TCP speed above 0.08m/s')
    return dict(min_clearance_m=gap,peak_joint_speed_rad_s=speed,peak_accel_rad_s2=accel,peak_jerk_rad_s3=jerk,peak_tcp_speed_m_s=tcp_speed,sample_hz=120)


def baseline_ready(sim,plan):
    """Diagnostic drift envelope, NOT the formal tracking-start accuracy gate.

    The original ready target remains unchanged throughout; residuals are data.
    """
    center=np.array(plan['center_rad'])
    return all(np.max(np.abs(sim.data.qpos[sim.arms[s]['q']]-center[n]))<=.08
               and np.max(np.abs(sim.data.qvel[sim.arms[s]['dof']]))<.03
               for n,s in enumerate(SIDES))


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    sim=make_sim();clear=Clearance(sim);scenarios=[]
    # Two real starting configurations and ready itself; no hardware imports.
    starts=[('ready',np.array([sim.arms[s]['home'] for s in SIDES]))]
    for label,run in [('recorded_first','20261027_225904_046852'),('recorded_second','20261027_231537_832136')]:
        for line in (ROOT/'logs/tracking_probe_real'/run/'events.jsonl').open():
            r=json.loads(line)
            if r['kind']=='approach_start':starts.append((label,np.array(r['plan']['nodes_rad'][0])));break
    for label,q in starts:
        set_q(sim,q);plan=build_plan(sim,clear)
        (args.out/f'{label}_plan.json').write_text(json.dumps(plan,indent=2)+'\n')
        trace=f'{label}_sim.jsonl';result=run_case(plan,'joint',args.out/trace)
        row=dict(name=label,screen=plan['screen'],trace=trace,trace_sha256=digest(args.out/trace),**result)
        scenarios.append(row);print(label,json.dumps(row),flush=True)
    validation=dict(schema=1,diagnostic_only=True,hardware_authorized=False,profile=profile(),files=fingerprints(),scenarios=scenarios)
    (args.out/'validation.json').write_text(json.dumps(validation,indent=2)+'\n')
    if not all(x['passed'] for x in scenarios):raise ValueError('offline scenario failed')
    print(args.out/'validation.json')

if __name__=='__main__':main()
