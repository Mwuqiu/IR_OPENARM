"""Finite idle-window check at logged pre-drop poses; no input or hardware."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import time

import mujoco
import mujoco.viewer
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'logs/hold_diagnosis_20261026'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--isolated', action='store_true')
    args = p.parse_args()
    # Use the pre-fix controller in both cases to isolate viewer ownership.
    for name in ('vr_core', 'continuous_control'):
        spec = importlib.util.spec_from_file_location(name, OUT/(name+'.before.py'))
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    from continuous_control import ContinuousDualArmVR
    from viewer_snapshot import ViewerSnapshot
    rows = json.loads((OUT/'status_tcp.json').read_text())
    results = []
    for index in (146, 348):
        sim = ContinuousDualArmVR(ROOT/'sim/vr_pick_place_config.json')
        for side,a in sim.arms.items():
            sim.data.qpos[a['q']] = np.deg2rad(rows[index][side]['joint_deg'])
            opening = rows[index]['continuous']['arms'][side]['gripper_opening']
            for jid,qa in zip(a['fingers'],a['fqa']):
                lo,hi = sim.model.jnt_range[jid]
                sim.data.qpos[qa] = opening*(hi if abs(hi)>abs(lo) else lo)
        mujoco.mj_forward(sim.model,sim.data)
        sim.release()
        display = ViewerSnapshot(sim) if args.isolated else None
        events=[];samples=[]
        with mujoco.viewer.launch_passive(display.model if display else sim.model,
                display.data if display else sim.data, show_left_ui=False,show_right_ui=False) as viewer:
            for n in range(240):
                started=time.monotonic()
                before=sim.data.time
                sim.step(17 if n%3!=2 else 16)
                after_step=sim.data.time
                q=sim.data.qpos.copy()
                if display:display.sync(viewer,sim)
                else:viewer.sync()
                if after_step<before or sim.data.time!=after_step or not np.array_equal(q,sim.data.qpos):
                    events.append(dict(frame=n,before=before,after_step=after_step,after_sync=sim.data.time,
                                       sync_q_change=float(np.max(np.abs(q-sim.data.qpos)))))
                samples.append(dict(t=sim.data.time,warnings=sim.data.warning.number.tolist(),
                    z={s:float(sim.tcp(s)[0][2]) for s in sim.arms},
                    speed=float(np.max(np.abs(sim.data.qvel)))))
                time.sleep(max(0,1/60-(time.monotonic()-started)))
        results.append(dict(index=index,events=events,samples=samples))
    tag='isolated' if args.isolated else 'shared'
    (OUT/f'idle_viewer_{tag}.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps({'mode':tag,'cases':[{'index':r['index'],'events':r['events'],
        'warning_max':np.max([x['warnings'] for x in r['samples']],axis=0).tolist(),
        'last_second_z_range_mm':{s:float(np.ptp([x['z'][s] for x in r['samples'][-60:]])*1000) for s in ['left','right']}}
        for r in results]},indent=2))


if __name__=='__main__':main()
