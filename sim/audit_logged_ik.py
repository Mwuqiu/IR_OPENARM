"""Offline multistart IK audit of recorded targets, without hardware access."""
import json
from pathlib import Path
import numpy as np
import mujoco
from continuous_control import ContinuousDualArmVR
from ir_openarm.vr_core import rotation_vector

ROOT = Path(__file__).resolve().parents[1]


def solve(sim, side, target, seed, position_only):
    a = sim.arms[side]
    lo, hi = a['limits'].T
    q = np.clip(seed, lo+.015, hi-.015)
    data = mujoco.MjData(sim.model)
    data.qpos[:] = sim.data.qpos
    best = None
    for _ in range(350):
        data.qpos[a['q']] = q
        mujoco.mj_forward(sim.model, data)
        p, r = sim.tcp(side, data)
        ep, er = target[0]-p, rotation_vector(target[1]@r.T)
        error = ep if position_only else np.r_[ep, .35*er]
        score = float(np.linalg.norm(error))
        if best is None or score < best['score']:
            best = dict(score=score, position_mm=float(np.linalg.norm(ep)*1000),
                        rotation_deg=float(np.rad2deg(np.linalg.norm(er))),
                        q_rad=q.tolist(), near_limit_joints=(np.flatnonzero(np.minimum(q-lo, hi-q)<.025)+1).tolist())
        if score < .0001:
            break
        jp, jr = sim.tcp_jacobian(side, data)
        jac = jp if position_only else np.vstack([jp, .35*jr])
        step = jac.T@np.linalg.solve(jac@jac.T+.01**2*np.eye(len(error)), error)
        step *= min(1., .1/max(np.max(np.abs(step)), 1e-9))
        q = np.clip(q+step, lo+.015, hi-.015)
    return best


def main():
    source = ROOT/'logs/vr_pick_place/20261026_013428/diagnostics.jsonl'
    rows = [json.loads(line) for line in source.open()]
    sim = ContinuousDualArmVR(ROOT/'sim/vr_pick_place_config.json')
    rng = np.random.default_rng(42)
    result = []
    for side in sim.arms:
        blocked = [(i,r) for i,r in enumerate(rows) if r['continuous']['arms'][side]['state']=='unreachable']
        for k in np.unique(np.linspace(0, len(blocked)-1, 8).astype(int)):
            index, row = blocked[k]
            for s,a in sim.arms.items():
                sim.data.qpos[a['q']] = np.deg2rad(row[s]['joint_deg'])
            mujoco.mj_forward(sim.model, sim.data)
            t = row['continuous']['targets'][side]
            target = np.array(t['position_m']), np.array(t['rotation'])
            a = sim.arms[side]
            lo,hi = a['limits'].T
            seeds = [sim.data.qpos[a['q']].copy(), a['home'].copy()]+[rng.uniform(lo+.03,hi-.03) for _ in range(4)]
            item = dict(sample_index=index, side=side, original=row['continuous']['arms'][side]['check'], target=t)
            for name,pos in [('full_pose',False),('position_only',True)]:
                candidates = [solve(sim,side,target,q,pos) for q in seeds]
                item[name] = min(candidates,key=lambda x:x['score'])
                item[name]['passes_residual'] = item[name]['position_mm']<=5 and (pos or item[name]['rotation_deg']<=3)
            result.append(item)
            print(side,index,'original',item['original'].get('position_mm'),'full',round(item['full_pose']['position_mm'],2),round(item['full_pose']['rotation_deg'],2),'position',round(item['position_only']['position_mm'],2),flush=True)
    out=ROOT/'logs/hold_diagnosis_20261026/ik_audit.json'
    out.write_text(json.dumps(dict(source=str(source),note='16 selected blocked snapshots; six seeds, 350 iterations; logged joint angles rounded to 0.1deg; successful IK is not collision/path feasibility proof; failure is not proof of unreachability',samples=result),indent=2)+'\n')


if __name__ == '__main__':
    main()
