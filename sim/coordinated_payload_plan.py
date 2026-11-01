"""Offline common-translation IK screen; never enables or commands hardware.

Input is an inspect-only vr_real log containing measured joint coordinates.
Payload is a static flange point load, not a strap/contact/grasp simulation.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from ir_openarm.tracking_probe import Clearance, make_sim, set_q
from ir_openarm.vr_core import rotation_vector

SIDES = ('left', 'right')


def solve_pose(sim, side, seed, position, rotation, lower, upper, orientation_weight=.25):
    a = sim.arms[side]
    q = np.clip(seed, lower, upper)

    def residual(value):
        sim.data.qpos[a['q']] = value
        import mujoco
        mujoco.mj_forward(sim.model, sim.data)
        p, r = sim.tcp(side)
        return np.r_[position-p, orientation_weight*rotation_vector(rotation@r.T)]

    for _ in range(250):
        error = residual(q)
        if np.linalg.norm(error) < 1e-6:
            break
        jp, jr = sim.tcp_jacobian(side)
        jac = np.vstack((jp, orientation_weight*jr))
        free = np.ones(7, dtype=bool)
        step = np.zeros(7)
        for _ in range(8):
            if not free.any():
                break
            j = jac[:, free]
            step[:] = 0
            step[free] = j.T @ np.linalg.solve(j@j.T+1e-5*np.eye(6), error)
            outward = ((q <= lower+1e-9) & (step < 0)) | ((q >= upper-1e-9) & (step > 0))
            if not np.any(free & outward):
                break
            free[outward] = False
        step *= min(1., .06/max(np.max(np.abs(step)), 1e-12))
        improved = False
        for alpha in (1., .5, .25, .125, .0625):
            trial = np.clip(q+alpha*step, lower, upper)
            if np.linalg.norm(residual(trial)) < np.linalg.norm(error)-1e-12:
                q = trial
                improved = True
                break
        if not improved:
            break
    residual(q)
    return q


def plan(source, forward=.1, rise=.3, keep_orientation=True):
    if not math.isfinite(forward) or not math.isfinite(rise) or not 0 < forward <= .2 or not 0 < rise <= .3:
        raise ValueError('Expected forward in (0,.2] and rise in (0,.3] metres')
    entries = [json.loads(line) for line in Path(source).read_text().splitlines()]
    meta = next(r for r in entries if r['kind'] == 'meta')
    if not meta.get('inspect_only'):
        raise ValueError('An inspect-only measured snapshot is required')
    frames = next(r['frames'] for r in entries if r['kind'] == 'preflight')
    q0 = np.array([[frames[a][str(i)]['q_rad'] for i in range(1,8)] for a in SIDES])
    if not np.isfinite(q0).all() or any(frames[a][str(i)]['state_code'] != 0 for a in SIDES for i in range(1,8)):
        raise ValueError('Expected finite, disabled measured joint states')
    sim = make_sim()
    set_q(sim, q0)
    origins = {a: tuple(x.copy() for x in sim.tcp(a)) for a in SIDES}
    relative = origins['right'][0]-origins['left'][0]
    clearance = Clearance(sim)
    lower, upper = {}, {}
    start_limit_exceptions = {}
    for n, a in enumerate(SIDES):
        lo, hi = sim.arms[a]['limits'].T
        start_limit_exceptions[a] = (np.flatnonzero((q0[n]<lo)|(q0[n]>hi))+1).tolist()
        # A screen may explore motion inward from a measured resting pose.
        # These exceptions are explicitly reported, not execution approval.
        lower[a], upper[a] = np.minimum(lo,q0[n]), np.maximum(hi,q0[n])
    q = q0.copy()
    samples = []
    for u in np.linspace(0,1,101):
        delta = np.array([forward,0.,rise])*u
        for n, a in enumerate(SIDES):
            if u:
                q[n] = solve_pose(sim,a,q[n],origins[a][0]+delta,origins[a][1],lower[a],upper[a],
                                  .25 if keep_orientation else 0.)
        set_q(sim,q)
        positions, errors, static = {}, {}, {}
        for a in SIDES:
            p, r = sim.tcp(a)
            positions[a] = p.copy()
            errors[a] = dict(position_m=float(np.linalg.norm(p-origins[a][0]-delta)),
                             rotation_rad=float(np.linalg.norm(rotation_vector(origins[a][1]@r.T))))
            jp,_ = sim.tcp_jacobian(a)
            static[a] = {str(mass): (sim.data.qfrc_bias[sim.arms[a]['dof']]+mass*9.81*jp[2]).tolist()
                         for mass in (0.,2.25,4.5)}
        samples.append(dict(progress=float(u),command_q_rad=q.tolist(),errors=errors,
                            flange_positions_m={a:positions[a].tolist() for a in SIDES},
                            relative_vector_error_m=float(np.linalg.norm(positions['right']-positions['left']-relative)),
                            separation_error_m=abs(float(np.linalg.norm(positions['right']-positions['left'])-np.linalg.norm(relative))),
                            clearance_m=clearance.minimum(),static_torques_by_assumed_side_mass_nm=static))
    failed = [r for r in samples if any(e['position_m']>.001 or (keep_orientation and e['rotation_rad']>math.radians(.5)) for e in r['errors'].values())
              or r['relative_vector_error_m']>.001 or r['clearance_m']<.02]
    trace = np.array([r['command_q_rad'] for r in samples])
    duration = 20.
    # This is a geometric node screen; do not label it a streamed/time-verified plan.
    summary = dict(source=str(Path(source).resolve()),requested_translation_m=[forward,0.,rise],
                   nominal_duration_s=duration,keep_orientation=keep_orientation,flange_tcp_calibrated=False,
                   original_relative_vector_m=relative.tolist(),original_separation_m=float(np.linalg.norm(relative)),
                   start_soft_limit_exceptions=start_limit_exceptions,
                   geometric_screen_passed=not failed,
                   first_failure_progress=failed[0]['progress'] if failed else None,
                   max_position_error_m={a:max(r['errors'][a]['position_m'] for r in samples) for a in SIDES},
                   max_orientation_error_deg={a:math.degrees(max(r['errors'][a]['rotation_rad'] for r in samples)) for a in SIDES},
                   max_relative_vector_error_m=max(r['relative_vector_error_m'] for r in samples),
                   max_separation_error_m=max(r['separation_error_m'] for r in samples),
                   min_robot_clearance_m=min(r['clearance_m'] for r in samples),
                   max_joint_node_increment_rad=float(np.max(np.abs(np.diff(trace,axis=0)))),
                   max_static_torque_if_one_side_takes_all_nm={a:np.max(np.abs(np.array([r['static_torques_by_assumed_side_mass_nm'][a]['4.5'] for r in samples])),axis=0).tolist() for a in SIDES},
                   hardware_commands_sent=False,executable=False,
                   limitations=['No validated strap grip/contact model or payload COM',
                                'No loaded dynamics or closed-loop physical tracking validation',
                                'Flange coordinates; actual strap grasp points are not calibrated',
                                'IK failure means candidate nodes are diagnostic only; never replay them'])
    return dict(summary=summary,samples=samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--forward',type=float,default=.1)
    parser.add_argument('--rise',type=float,default=.3)
    parser.add_argument('--allow-wrist-rotation',action='store_true')
    args = parser.parse_args()
    result = plan(args.snapshot,args.forward,args.rise,not args.allow_wrist_rotation)
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/'candidate_diagnostic_only.json').write_text(json.dumps(result,indent=2))
    (args.out/'summary.json').write_text(json.dumps(result['summary'],indent=2))
    print(json.dumps(result['summary'],ensure_ascii=False,indent=2),flush=True)


if __name__ == '__main__':
    main()
