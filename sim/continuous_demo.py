#!/usr/bin/env python3
"""Offline continuous grip tracking, pinch TCP, grippers and Chinese HUD demo."""
import argparse
import copy
import json
from pathlib import Path
import time

import mujoco
import numpy as np
from PIL import Image

from continuous_control import ContinuousDualArmVR
from ir_openarm.vr_core import SIM_DIR, rotation_vector, rotation_step
from vr_dual import tick
from offline_teleop import ReplayBridge
from teleop_recording import InputRecorder
from preview_demo import neutral
from target_gizmos import draw_targets
from vr_hud import VRHud


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    sim=ContinuousDualArmVR(SIM_DIR/'vr_continuous_config.json')
    sim.model.vis.global_.offwidth=1000;sim.model.vis.global_.offheight=720
    bridge=ReplayBridge();recorder=InputRecorder(args.out/'input.jsonl');hud=VRHud()
    n=-1;trace=[];cycles=[];states=[];pictures={}
    camera=mujoco.MjvCamera();camera.distance=1.7;camera.azimuth=25;camera.elevation=-38;camera.lookat[:]=[.3,-.02,.42]
    options=mujoco.MjvOption();options.sitegroup[:]=0
    with mujoco.Renderer(sim.model,height=720,width=1000) as renderer:
        def snapshot(name):
            renderer.update_scene(sim.data,camera=camera,scene_option=options)
            draw_targets(renderer.scene,sim)
            picture=Image.fromarray(renderer.render())
            overlay=hud.render(sim.status(),340)
            picture.paste(overlay,(picture.width-overlay.width-12,12))
            picture.save(args.out/(name+'.png'));pictures[name]=picture
            states.append({'name':name,'status':sim.status()})

        def feed(packet=None):
            nonlocal n
            n+=1;t=n/60;p=copy.deepcopy(packet or neutral());p.update(sequence=n,sample_time_s=t)
            started=time.perf_counter();bridge.frames=[(p,t)]
            tick(sim,bridge,t,1/60,recorder=recorder)
            sim.step(round((n+1)*1000/60)-round(n*1000/60));mujoco.mj_forward(sim.model,sim.data)
            cycles.append((time.perf_counter()-started)*1000)
            trace.append({'receive_s':t,'mode':sim.mode,'tracking':sim.trace()})

        snapshot('01_calibration')
        for _ in range(75):feed()
        assert sim.calibration_count==1
        snapshot('02_ready')
        start={s:tuple(v.copy() for v in sim.tcp(s)) for s in sim.arms}
        goal=mujoco.MjData(sim.model);goal.qpos[:]=sim.data.qpos
        for side,a in sim.arms.items():goal.qpos[a['q']]+=[.08 if side=='left' else -.08,.01,.03,-.12,.02,.06,.18]
        mujoco.mj_forward(sim.model,goal)
        anchor=neutral()
        for c in anchor['controllers'].values():c['grip']=True
        feed(anchor)
        for k in range(1,121):
            packet=copy.deepcopy(anchor);u=k/120
            for side in sim.arms:
                tp,tr=sim.tcp(side,goal);p0,r0=start[side];b=sim.fixed_basis
                packet['controllers'][side]['position']=(np.array(anchor['controllers'][side]['position'])+b.T@(tp-p0)*u).tolist()
                rv=rotation_vector(tr@r0.T);r=rotation_step(rv,np.linalg.norm(rv)*u)
                q=np.empty(4);mujoco.mju_mat2Quat(q,(b.T@r@b).ravel())
                packet['controllers'][side]['quaternion']=np.roll(q,-1).tolist()
            feed(packet)
        for _ in range(120):feed(packet)
        snapshot('03_following')
        errors={s:{'position_mm':float(np.linalg.norm(sim.tcp(s)[0]-sim.preview_targets[s][0])*1000),
                   'rotation_deg':float(np.linalg.norm(rotation_vector(sim.preview_targets[s][1]@sim.tcp(s)[1].T))*180/np.pi)} for s in sim.arms}
        for c in packet['controllers'].values():c['trigger']=1.
        for _ in range(100):feed(packet)
        snapshot('04_closed')
        closed={s:sim.gripper_opening(s) for s in sim.arms}
        for c in packet['controllers'].values():c['trigger']=0.
        for _ in range(100):feed(packet)
        snapshot('05_open')
        opened={s:sim.gripper_opening(s) for s in sim.arms}
        bad=copy.deepcopy(packet)
        for c in bad['controllers'].values():c['position']=(np.array(c['position'])+sim.fixed_basis.T@np.array([.2,0,0])).tolist()
        for _ in range(6):feed(bad)
        snapshot('06_unreachable')
        blocked={s:sim.status()['continuous']['arms'][s]['state'] for s in sim.arms}
        for _ in range(30):feed(packet)
        for c in packet['controllers'].values():c['grip']=False
        for _ in range(30):feed(packet)
        snapshot('07_hold')
        overview=Image.new('RGB',(2000,1440))
        for image,xy in zip(['03_following','04_closed','05_open','06_unreachable'],[(0,0),(1000,0),(0,720),(1000,720)]):overview.paste(pictures[image],xy)
        overview.save(args.out/'overview.png')
    recorder.close()
    report={'simulation_only':True,'calibration_count':sim.calibration_count,'target_errors':errors,
            'closed_opening':closed,'opened_opening':opened,'blocked_states':blocked,
            'control_cycle_ms':{'p50':float(np.percentile(cycles,50)),'p95':float(np.percentile(cycles,95)),'max':max(cycles)},
            'face_button_actions':0,'gripper_tcp_definition':'fixed nominal grasp centre at model grasp site; not finger-tip midpoint at every aperture'}
    (args.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    (args.out/'states.json').write_text(json.dumps(states,ensure_ascii=False,indent=2)+'\n')
    (args.out/'trace.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in trace))
    print(json.dumps(report,indent=2));print(args.out.resolve())


if __name__=='__main__':main()
