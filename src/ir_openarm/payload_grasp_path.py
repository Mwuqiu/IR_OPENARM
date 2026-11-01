"""Offline grasp-point lift screening. No hardware imports or execution API.

Requires numpy, scipy, mujoco. Input: a vr_real --inspect JSONL log.
"""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import CubicSpline

from ir_openarm.tracking_probe import make_sim, set_q, Clearance
from ir_openarm.vr_core import rotation_vector

SIDES = ('left', 'right')


def build(snapshot, forward=.2, rise=.3, start_q_override=None, wrist_relief=False):
    entries = [json.loads(x) for x in Path(snapshot).read_text().splitlines()]
    meta = next(x for x in entries if x['kind'] == 'meta')
    assert meta['inspect_only']
    frames = next(x['frames'] for x in entries if x['kind'] == 'preflight')
    q0 = np.array([[frames[a][str(i)]['q_rad'] for i in range(1,8)] for a in SIDES])
    if not np.isfinite(q0).all() or any(frames[a][str(i)]['state_code'] for a in SIDES for i in range(1,8)):
        raise ValueError('Expected finite disabled feedback')
    sim = make_sim()
    measured_q = q0.copy()
    if start_q_override is not None:
        q0 = np.asarray(start_q_override,dtype=float)
        if q0.shape!=(2,7) or not np.isfinite(q0).all():
            raise ValueError('Invalid planned start')
    for a in SIDES:
        site = sim.model.site(f'task_{a}_grasp')
        assert site.bodyid == sim.arms[a]['tcp']
        sim.arms[a]['tcp_offset'] = site.pos.copy()
    set_q(sim,q0)
    origins = [tuple(v.copy() for v in sim.tcp(a)) for a in SIDES]
    p0 = np.array([p for p,r in origins])
    relative = p0[1]-p0[0]
    initial_wrist_torque = {}
    for a in SIDES:
        jp,_ = sim.tcp_jacobian(a)
        initial_wrist_torque[a] = float((sim.data.qfrc_bias[sim.arms[a]['dof']]+2.25*9.81*jp[2])[5])
    clearance = Clearance(sim)
    bounds = [(np.minimum(sim.arms[a]['limits'][:,0],q0[n]),
               np.maximum(sim.arms[a]['limits'][:,1],q0[n])) for n,a in enumerate(SIDES)]
    q = q0.copy()
    nodes = []
    warm_nodes = None
    if wrist_relief:
        warm_nodes = build(snapshot,forward,rise,start_q_override,wrist_relief=False)['nodes']
    for u in np.linspace(0,1,121):
        # Lead forwards before raising, avoiding the near-straight elbow's
        # inward radial singularity. Both targets get exactly the same vector.
        delta = np.array([forward*np.sin(u*np.pi/2),0.,rise*(1-np.cos(u*np.pi/2))])
        target = p0+delta
        for n,a in enumerate(SIDES):
            if not u:
                continue
            arm = sim.arms[a]
            previous = q[n].copy()
            def residual(value):
                sim.data.qpos[arm['q']] = value
                mujoco.mj_forward(sim.model,sim.data)
                extra = []
                if wrist_relief:
                    jp,_ = sim.tcp_jacobian(a)
                    tau = sim.data.qfrc_bias[arm['dof']]+2.25*9.81*jp[2]
                    desired = initial_wrist_torque[a]*(1-np.sin(u*np.pi/2))
                    extra = [.02*(tau[5]-desired), .003*tau[6]]
                return np.r_[sim.tcp(a)[0]-target[n], .0002*(value-previous),extra]
            def jacobian(value):
                residual(value)
                return np.vstack((sim.tcp_jacobian(a)[0],.0002*np.eye(7)))
            lo,hi = bounds[n]
            if wrist_relief:
                # Keep a continuous branch and avoid transferring the wrist
                # burden into large J5/J7 rotations.
                nominal=np.asarray(warm_nodes[len(nodes)]['q'])[n]
                radius=.4*np.sin(u*np.pi/2)
                lo=np.maximum(lo,nominal-radius)
                hi=np.minimum(hi,nominal+radius)
                for wrist in (4,6):
                    lo[wrist]=max(lo[wrist],nominal[wrist]-.1*np.sin(u*np.pi/2))
                    hi[wrist]=min(hi[wrist],nominal[wrist]+.1*np.sin(u*np.pi/2))
                def position(value):
                    residual(value)
                    return sim.tcp(a)[0]-target[n]
                def position_jac(value):
                    position(value)
                    return sim.tcp_jacobian(a)[0]
                caps=np.asarray(meta['arm_config'][a]['torque_limit_nm'])
                def effort(value):
                    position(value)
                    jp,_=sim.tcp_jacobian(a)
                    return sim.data.qfrc_bias[arm['dof']]+2.25*9.81*jp[2]
                def objective(value):
                    tau=effort(value)
                    desired=initial_wrist_torque[a]*(1-np.sin(u*np.pi/2))
                    return (tau[5]-desired)**2+.5*tau[6]**2+.1*tau[4]**2+2*np.sum((value-previous)**2)+np.sum((value-nominal)**2)+.03*np.sum((tau/caps)**2)
                candidates=[]
                for seed in (previous,np.asarray(warm_nodes[len(nodes)]['q'])[n]):
                    opt=minimize(objective,np.clip(seed,lo,hi),method='SLSQP',bounds=list(zip(lo,hi)),
                                 constraints=[dict(type='eq',fun=position,jac=position_jac)],
                                 options=dict(maxiter=150,ftol=1e-9))
                    error=float(np.linalg.norm(position(opt.x)))
                    candidates.append((error,objective(opt.x),opt.x.copy()))
                    if error<1e-5:break
                feasible=[c for c in candidates if c[0]<.001]
                q[n]=min(feasible,key=lambda c:c[1])[2] if feasible else min(candidates,key=lambda c:c[0])[2]
            else:
                result = least_squares(residual,np.clip(previous,lo+1e-10,hi-1e-10),
                                       jac=jacobian,bounds=(lo,hi),max_nfev=350,
                                       ftol=1e-11,xtol=1e-11,gtol=1e-11)
                q[n] = result.x
        set_q(sim,q)
        p = np.array([sim.tcp(a)[0] for a in SIDES])
        tau = {}
        for a in SIDES:
            jp,_ = sim.tcp_jacobian(a)
            tau[a] = {str(m): (sim.data.qfrc_bias[sim.arms[a]['dof']]+m*9.81*jp[2]).tolist()
                      for m in (2.25,4.5)}
        nodes.append(dict(u=float(u),q=q.tolist(),target_grasp_m=target.tolist(),actual_grasp_m=p.tolist(),
                          position_error_m=np.linalg.norm(p-target,axis=1).tolist(),
                          separation_error_m=abs(float(np.linalg.norm(p[1]-p[0])-np.linalg.norm(relative))),
                          relative_vector_error_m=float(np.linalg.norm(p[1]-p[0]-relative)),
                          orientation_change_deg=[float(np.degrees(np.linalg.norm(rotation_vector(sim.tcp(a)[1]@origins[n][1].T)))) for n,a in enumerate(SIDES)],
                          clearance_m=clearance.minimum(),static_torque_nm=tau))
    raw_qnodes = np.array([n['q'] for n in nodes])
    qnodes = gaussian_filter1d(raw_qnodes,3.,axis=0,mode='nearest')
    progress = np.linspace(0,1,len(nodes))
    # Restore measured start and solved endpoint without a discontinuity.
    qnodes += (raw_qnodes[0]-qnodes[0])[None,:,:]*(1-progress[:,None,None])**8
    qnodes += (raw_qnodes[-1]-qnodes[-1])[None,:,:]*progress[:,None,None]**8
    for n in range(2):
        qnodes[:,n,:] = np.clip(qnodes[:,n,:],*bounds[n])
    # Quintic path progress gives zero endpoint velocity/acceleration.
    duration = 30.
    ts = np.linspace(0,duration,1801)
    r = ts/duration
    us = 10*r**3-15*r**4+6*r**5
    curve = CubicSpline(progress,qnodes,axis=0)
    commands = curve(us)
    for n in range(2):
        commands[:,n,:] = np.clip(commands[:,n,:],*bounds[n])
    velocity = np.gradient(commands,ts,axis=0)
    acceleration = np.gradient(velocity,ts,axis=0)
    duration *= max(1.,float(np.max(np.abs(velocity)))/.15,
                    float(np.sqrt(np.max(np.abs(acceleration))/.3)),
                    float(np.max(np.abs(velocity[:,:,5])))/.035 if wrist_relief else 1.)*1.05
    # Resample at 60 Hz after slowing, then check that actual output sequence.
    ts = np.linspace(0,duration,int(np.ceil(duration*60))+1)
    r = ts/duration
    commands = curve(10*r**3-15*r**4+6*r**5)
    for n in range(2):
        commands[:,n,:] = np.clip(commands[:,n,:],*bounds[n])
    max_relative = 0.
    max_separation = 0.
    min_gap = .25
    actual_peaks = {a:{str(m):np.zeros(7) for m in (2.25,2.925,4.5)} for a in SIDES}
    for cmd in commands:
        set_q(sim,cmd)
        p = np.array([sim.tcp(a)[0] for a in SIDES])
        max_relative = max(max_relative,float(np.linalg.norm(p[1]-p[0]-relative)))
        max_separation = max(max_separation,abs(float(np.linalg.norm(p[1]-p[0])-np.linalg.norm(relative))))
        min_gap = min(min_gap,clearance.minimum())
        for a in SIDES:
            jp,_ = sim.tcp_jacobian(a)
            for m in (2.25,2.925,4.5):
                actual_peaks[a][str(m)] = np.maximum(actual_peaks[a][str(m)],np.abs(sim.data.qfrc_bias[sim.arms[a]['dof']]+m*9.81*jp[2]))
    velocity = np.gradient(commands,ts,axis=0)
    acceleration = np.gradient(velocity,ts,axis=0)
    caps = {a:np.array(meta['arm_config'][a]['torque_limit_nm']) for a in SIDES}
    peaks = {a:{m:v.tolist() for m,v in actual_peaks[a].items()} for a in SIDES}
    summary = dict(source=str(Path(snapshot).resolve()),forward_m=forward,rise_m=rise,duration_s=duration,wrist_relief=wrist_relief,
                   measured_start_q_rad=measured_q.tolist(),planned_start_q_rad=q0.tolist(),
                   target_point='model task_left/right_grasp; actual strap contact not calibrated',
                   initial_grasp_separation_m=float(np.linalg.norm(relative)),
                   end_rise_m=(np.array(nodes[-1]['actual_grasp_m'])-p0)[:,2].tolist(),
                   max_ik_error_m=float(np.max([n['position_error_m'] for n in nodes])),
                   allowed_model_relative_error_m=.01,max_grasp_separation_error_m=max_separation,
                   interpolated_max_relative_vector_error_m=max_relative,min_robot_clearance_m=min_gap,
                   max_joint_speed_rad_s=float(np.max(np.abs(velocity))),
                   max_joint_acceleration_rad_s2=float(np.max(np.abs(acceleration))),
                   max_orientation_change_deg=np.max([n['orientation_change_deg'] for n in nodes],axis=0).tolist(),
                   max_raw_node_joint_increment_rad=float(np.max(np.abs(np.diff(raw_qnodes,axis=0)))),
                   max_command_increment_rad=float(np.max(np.abs(np.diff(commands,axis=0)))),
                   static_torque_peaks_nm=peaks,torque_caps_nm={a:caps[a].tolist() for a in SIDES},
                   static_within_caps={a:{str(m):bool(np.all(np.array(peaks[a][str(m)])<=caps[a])) for m in (2.25,2.925,4.5)} for a in SIDES},
                   hardware_commands_sent=False,executable=False,
                   limitations=['Geometric and static screen, not loaded closed-loop dynamics',
                                '4.5 kg sharing and strap grip are not measured',
                                'Clearance excludes backpack, straps, table, humans',
                                'Recorded snapshot must be remeasured before any hardware execution'])
    summary['geometric_screen_passed'] = max_relative<.01 and min_gap>=.02
    summary['speed_acceleration_screen_passed'] = summary['max_joint_speed_rad_s']<=.15 and summary['max_joint_acceleration_rad_s2']<=.3
    return dict(summary=summary,nodes=nodes,times_s=ts.tolist(),command_q_rad=commands.tolist())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--snapshot',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--forward',type=float,default=.2)
    p.add_argument('--wrist-relief',action='store_true',help='离线降低按每臂2.25kg估计的J6力矩')
    args = p.parse_args()
    if not np.isfinite(args.forward) or not 0<=args.forward<=.35:
        raise ValueError('forward must be between 0 and .35 m')
    result = build(args.snapshot,args.forward,wrist_relief=args.wrist_relief)
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/'diagnostic_plan.json').write_text(json.dumps(result,indent=2))
    (args.out/'summary.json').write_text(json.dumps(result['summary'],indent=2))
    print(json.dumps(result['summary'],ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
