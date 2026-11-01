#!/usr/bin/env python3
"""Display existing read-only motor-watch logs in MuJoCo; never open a serial port."""
import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import re
import sys
import time
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
ROW=re.compile(r'^0x([0-9a-f]+)\s+\d+\s+([+-]?[\d.]+)\s+[+-]?[\d.]+\s+(\d+)\s+角度读取成功\s*$',re.M)


def parse_snapshot(text):
    for block in reversed(text.split('更新时间：')[1:]):
        rows=ROW.findall(block)
        if len(rows)!=8 or {int(i,16) for i,_,_ in rows}!=set(range(1,9)):
            continue
        try:
            sample_time=datetime.strptime(block.splitlines()[0].strip(),'%Y-%m-%d %H:%M:%S.%f').replace(tzinfo=ZoneInfo('Asia/Taipei')).timestamp()
            angles={int(i,16):float(angle) for i,angle,state in rows}
            if not all(math.isfinite(v) for v in angles.values()):continue
            return {'time':sample_time,'degrees':angles,'disabled':all(int(state)==0 for _,_,state in rows)}
        except ValueError:continue
    return None


def read_snapshot(path):
    with path.open('rb') as f:
        f.seek(max(0,path.stat().st_size-65536))
        return parse_snapshot(f.read().decode('utf-8',errors='ignore'))


def find_log(port):
    for path in sorted((ROOT/'logs/terminal').glob('*_check_motors.log'),reverse=True):
        with path.open() as f:header=f.read(600)
        if f'--port {port} ' in header:return path
    raise ValueError(f'No watch log for {port}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--left-log',type=Path)
    p.add_argument('--right-log',type=Path)
    args=p.parse_args()
    # Import only in the GUI entry; parser tests need no rendering context.
    import mujoco
    from mujoco import viewer
    from serial.tools import list_ports
    from check_dual_motors import resolve_dual_ports
    mapping=resolve_dual_ports(json.loads((ROOT/'config/dual_arm_ports.json').read_text()),list(list_ports.comports()))
    logs={s:getattr(args,s+'_log') or find_log(v['device']) for s,v in mapping.items()}
    # Verify explicit log overrides belong to the intended current port as well.
    for s,path in logs.items():
        with path.open() as f:header=f.read(600)
        if f"--port {mapping[s]['device']} " not in header:raise ValueError(f'{s}: log port mismatch')
    model=mujoco.MjModel.from_xml_path(str(ROOT/'sim/openarm_v2_teleop.xml'))
    model.names # Fail before launch if model cannot load.
    data=mujoco.MjData(model)
    joints={s:[model.joint(f'openarm_{s}_joint{i}').id for i in range(1,8)] for s in logs}
    selection={'side':'left','joint':7}
    def key(code):
        if ord('1')<=code<=ord('7'):selection['joint']=code-ord('0')
        elif code==ord('L'):selection['side']='left'
        elif code==ord('R'):selection['side']='right'
    stamps={s:None for s in logs};baseline={};snapshots={};extents={s:{i:[math.inf,-math.inf] for i in range(1,8)} for s in logs}
    stamp=datetime.now(ZoneInfo('Asia/Taipei')).strftime('%Y%m%d_%H%M%S')
    out=ROOT/'logs/mirror'/f'{stamp}_observations.json'
    out.parent.mkdir(parents=True,exist_ok=True)
    print('READ ONLY: existing log -> model qpos -> mj_forward. No serial access or motor commands.',flush=True)
    print(f'Logs: {logs}\nKeys L/R select arm; 1-7 select joint. Arrow shows MODEL POSITIVE axis (right-hand rule).',flush=True)
    try:
        with viewer.launch_passive(model,data,key_callback=key,show_left_ui=False,show_right_ui=False) as window:
            window.cam.lookat[:]=[.15,0.,.45];window.cam.distance=1.7;window.cam.azimuth=145;window.cam.elevation=-23
            window.opt.sitegroup[:]=0
            while window.is_running():
                labels=[]
                for s,path in logs.items():
                    snap=read_snapshot(path);age=time.time()-snap['time'] if snap else math.inf
                    valid=snap and 0<=age<2 and snap['disabled']
                    labels.append(f'{s.upper()}: '+('LIVE / DISABLED' if valid else 'STALE or NOT DISABLED - FROZEN'))
                    if valid and snap['time']!=stamps[s]:
                        stamps[s]=snap['time'];snapshots[s]=snap;baseline.setdefault(s,snap['degrees'].copy())
                        for i,jid in enumerate(joints[s],1):
                            angle=snap['degrees'][i]
                            # Deliberately +1/zero-offset hypothesis. Do not clamp or auto-flip.
                            data.qpos[model.jnt_qposadr[jid]]=math.radians(angle)
                            extents[s][i][0]=min(extents[s][i][0],angle);extents[s][i][1]=max(extents[s][i][1],angle)
                mujoco.mj_forward(model,data)
                side,i=selection['side'],selection['joint'];snap=snapshots.get(side)
                current=snap['degrees'][i] if snap else 0
                delta=current-baseline.get(side,{}).get(i,current)
                with window.lock():
                    scn=window.user_scn;scn.ngeom=0
                    jid=joints[side][i-1];start=data.xanchor[jid];end=start+.13*data.xaxis[jid]
                    geom=scn.geoms[0]
                    mujoco.mjv_initGeom(geom,mujoco.mjtGeom.mjGEOM_ARROW,[.008,.008,.13],start,[1,0,0,0,1,0,0,0,1],[.2,.95,.6,1])
                    mujoco.mjv_connector(geom,mujoco.mjtGeom.mjGEOM_ARROW,.008,start,end);scn.ngeom=1
                window.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150,mujoco.mjtGridPos.mjGRID_TOPLEFT,
                    'READ-ONLY DUAL ARM MIRROR\n'+ '\n'.join(labels)+f'\nSELECTED {side.upper()} J{i}: {current:+.2f} deg / delta {delta:+.2f}\nL/R: arm | 1-7: joint | green arrow: model positive axis\nMapping +1 assumed; grippers fixed; NO dynamics / NO motor commands', ''))
                window.sync();time.sleep(.05)
    except KeyboardInterrupt:pass
    finally:
        report={'logs':{s:str(p) for s,p in logs.items()},'ports':mapping,
                'mapping':'hypothesis: direction +1, offset 0; not validated by software',
                'observed_extents_deg':{s:{i:v for i,v in ranges.items() if math.isfinite(v[0])} for s,ranges in extents.items()},
                'note':'Observed excursions only, NOT calibrated soft limits. Does not overwrite joint_ranges or calibration.',
                'zero_audit':str(sorted((ROOT/'logs/zero').glob('*_dual_zero.json'))[-1])}
        out.write_text(json.dumps(report,ensure_ascii=False,indent=2));print(f'Observations: {out}',flush=True)


if __name__=='__main__':
    from ir_openarm.terminal_log import run_logged
    raise SystemExit(run_logged(main))
