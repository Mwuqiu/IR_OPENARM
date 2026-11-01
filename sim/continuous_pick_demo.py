#!/usr/bin/env python3
"""Exercise cube pick/place through the same continuous VR packet path, without hardware."""
import argparse
import copy
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from continuous_control import ContinuousDualArmVR
from offline_teleop import ReplayBridge
from preview_demo import neutral
from target_gizmos import draw_targets
from teleop_recording import InputRecorder
from ir_openarm.vr_core import SIM_DIR
from vr_dual import tick
from vr_hud import VRHud


def run(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    sim=ContinuousDualArmVR(SIM_DIR/'vr_pick_place_config.json')
    bridge=ReplayBridge();recorder=InputRecorder(out/'input.jsonl')
    n=-1;states=[];max_torque=0.;attach_step_displacement=None
    packet=neutral();previous_cube=sim.data.xpos[sim.task.cube].copy()
    sim.model.vis.global_.offwidth=1100;sim.model.vis.global_.offheight=800
    camera=mujoco.MjvCamera();camera.distance=1.55;camera.azimuth=30;camera.elevation=-40
    camera.lookat[:]=[.32,.05,.36]
    options=mujoco.MjvOption();options.sitegroup[:]=0
    hud=VRHud()
    with mujoco.Renderer(sim.model,height=800,width=1100) as renderer:
        def feed(p):
            nonlocal n,max_torque,attach_step_displacement,previous_cube
            n+=1;t=n/60;sample=copy.deepcopy(p);sample.update(sequence=n,sample_time_s=t)
            bridge.frames=[(sample,t)];tick(sim,bridge,t,1/60,recorder=recorder)
            for _ in range(round((n+1)*1000/60)-round(n*1000/60)):
                was_held=sim.task.held_by
                sim.step();mujoco.mj_forward(sim.model,sim.data)
                cube=sim.data.xpos[sim.task.cube].copy()
                if not was_held and sim.task.held_by:
                    attach_step_displacement=float(np.linalg.norm(cube-previous_cube))
                previous_cube=cube
                for a in sim.arms.values():
                    max_torque=max(max_torque,float(np.max(np.abs(sim.data.ctrl[a['fact']]))))

        def snapshot(name):
            renderer.update_scene(sim.data,camera=camera,scene_option=options)
            draw_targets(renderer.scene,sim)
            picture=Image.fromarray(renderer.render());overlay=hud.render(sim.status(),350)
            picture.paste(overlay,(picture.width-overlay.width-10,10));picture.save(out/(name+'.png'))
            states.append({'name':name,'status':sim.status()})
            print(name,sim.task.status(),sim.target_checks,flush=True)

        for _ in range(75):feed(packet)
        assert sim.calibration_count==1
        snapshot('01_ready')
        packet['controllers']['left']['grip']=True;feed(packet)
        origin=sim.tcp('left')[0].copy()
        controller_origin=np.array(packet['controllers']['left']['position'])
        desired=origin.copy()

        def move(target,seconds=2.5,contact=False):
            nonlocal desired
            start=desired.copy();target=np.array(target)
            for k in range(1,round(seconds*60)+1):
                u=k/round(seconds*60);u=u*u*(3-2*u)
                desired=start+(target-start)*u
                packet['controllers']['left']['position']=(controller_origin+sim.fixed_basis.T@(desired-origin)).tolist()
                feed(packet)
            for _ in range(45):feed(packet)
            assert sim.target_checks['left']['accepted'],sim.target_checks
            error=float(np.linalg.norm(sim.tcp('left')[0]-target))
            if contact:
                print('Contact approach residual m:',error,flush=True)
            else:
                assert error<.006,(sim.tcp('left')[0],target)

        cube=sim.data.xpos[sim.task.cube].copy()
        move(cube+[0,0,.06]);move(cube,contact=True)
        assert sim.task.held_by is None
        snapshot('02_aligned')
        packet['controllers']['left']['trigger']=1.
        for _ in range(100):feed(packet)
        assert sim.task.held_by=='left',sim.task.status()
        snapshot('03_grasped')
        move(cube+[0,0,.16]);assert sim.data.xpos[sim.task.cube][2]>.43
        snapshot('04_lifted')
        # Keep the existing joint-margin guard: the higher basket centre pose
        # reaches J2/J6 limits at this orientation. This point is inside the
        # basket opening and keeps the cube above the rim before release.
        move([.42,.12,.48],4)
        assert not sim.task.success
        snapshot('05_over_basket')
        packet['controllers']['left']['trigger']=0.
        for _ in range(150):feed(packet)
        assert sim.task.held_by is None and sim.task.success,sim.task.status()
        snapshot('06_success')
        assert attach_step_displacement is not None and attach_step_displacement<.002
        assert max_torque<=.6+1e-9
    recorder.close()
    report={'simulation_only':True,'success':sim.task.success,'calibration_count':sim.calibration_count,
            'grasp_mode':'two_finger_contact_assist','attach_step_displacement_m':attach_step_displacement,
            'max_finger_motor_torque_nm':max_torque,'final_task':sim.task.status(),
            'input_frames':n+1,'simulated_duration_s':sim.data.time}
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    (out/'states.json').write_text(json.dumps(states,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True)
    run(parser.parse_args().out)
