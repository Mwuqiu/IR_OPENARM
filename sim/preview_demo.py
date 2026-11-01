#!/usr/bin/env python3
"""Bounded offline preview/execute demonstration. No headset, server or CAN IO."""
import argparse
import copy
import json
import math
from pathlib import Path
import time

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from preview_control import PreviewDualArmVR
from ir_openarm.vr_core import SIM_DIR, rotation_vector
from vr_dual import tick
from offline_teleop import ReplayBridge
from teleop_recording import InputRecorder
from target_gizmos import draw_targets


def neutral():
    return {'session':'offline-preview', 'reference_epoch':0,
            'head':{'position':[0,1.6,0], 'quaternion':[0,0,0,1]},
            'controllers':{s:{'position':[x,1.2,-.4], 'quaternion':[0,0,0,1], 'grip':False, 'trigger':0}
                           for s,x in [('left',-.22),('right',.22)]}}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    sim=PreviewDualArmVR(SIM_DIR/'vr_preview_config.json')
    sim.model.vis.global_.offwidth=720
    sim.model.vis.global_.offheight=560
    bridge=ReplayBridge();recorder=InputRecorder(args.out/'input.jsonl')
    n=-1;frames=[];trace=[];command_speeds=[];peak_clearance=1.
    camera=mujoco.MjvCamera();camera.distance=1.65;camera.azimuth=25;camera.elevation=-40
    camera.lookat[:]=[.24,0,.40]
    options=mujoco.MjvOption();options.sitegroup[:]=0
    font=ImageFont.truetype('/System/Library/Fonts/STHeiti Light.ttc',20)
    small=ImageFont.truetype('/System/Library/Fonts/STHeiti Light.ttc',16)
    with mujoco.Renderer(sim.model,height=560,width=720) as renderer:
        def picture(title,subtitle):
            renderer.update_scene(sim.data,camera=camera,scene_option=options)
            draw_targets(renderer.scene,sim)
            canvas=Image.new('RGB',(720,650),'#101a26')
            canvas.paste(Image.fromarray(renderer.render()),(0,74))
            draw=ImageDraw.Draw(canvas);draw.text((20,12),title,font=font,fill='#e9f1fa')
            draw.text((20,43),subtitle,font=small,fill='#aebed0')
            draw.text((20,620),'亮轴：目标姿态   暗短轴：当前末端   红 X / 绿 Y / 蓝 Z',font=small,fill='#aebed0')
            return canvas

        def feed(packet=None,action=None):
            nonlocal n,peak_clearance
            n+=1;t=n/60
            p=copy.deepcopy(packet or neutral());p.update(sequence=n,sample_time_s=t)
            bridge.frames=[(p,t)]
            if action:
                bridge.frames.append(({'session':'offline-console','action':action,'request_id':f'{action}-{n}'},t))
            tick(sim,bridge,t,1/60,recorder=recorder)
            sim.step(round((n+1)*1000/60)-round(n*1000/60));mujoco.mj_forward(sim.model,sim.data)
            trace.append({'receive_s':t,'physics_s':sim.data.time,'mode':sim.mode,'tracking':sim.trace()})
            if sim.mode=='executing':
                command_speeds.append(max(float(np.max(np.abs(a['velocity']))) for a in sim.arms.values()))
                peak_clearance=min(peak_clearance,sim.clearance.minimum())

        for _ in range(30):feed()
        feed(action='calibrate_neutral')
        for _ in range(70):feed()
        feed(action='calibrate_finish')
        assert sim.mode=='preview',sim.last_action
        feed();q_before=sim.data.qpos.copy();tcp_before={s:sim.tcp(s)[0].copy() for s in sim.arms}
        start=copy.deepcopy(sim.preview_targets);goals=mujoco.MjData(sim.model);goals.qpos[:]=sim.data.qpos
        for side,a in sim.arms.items():
            goals.qpos[a['q']]+=[.24 if side=='left' else -.24, .02, .04, -.28, .04, .10, .05]
        mujoco.mj_forward(sim.model,goals)
        edit=neutral()
        for c in edit['controllers'].values():c['grip']=True
        feed(edit)
        for k in range(1,46):
            u=k/45;packet=copy.deepcopy(edit)
            for side in sim.arms:
                target=sim.tcp(side,goals);p0,r0=start[side];b=sim.fixed_basis
                packet['controllers'][side]['position']=(np.array(edit['controllers'][side]['position'])+u*b.T@(target[0]-p0)).tolist()
                rv=rotation_vector(target[1]@r0.T)
                from ir_openarm.vr_core import rotation_step
                delta=rotation_step(rv,np.linalg.norm(rv)*u)
                q=np.empty(4);mujoco.mju_mat2Quat(q,(b.T@delta@b).ravel())
                packet['controllers'][side]['quaternion']=np.roll(q,-1).tolist()
            feed(packet)
            if k%3==0:frames.append(picture('① 手柄拖动目标 · 双臂保持','未按 A，机械臂不会追随彩色坐标系'))
        for c in packet['controllers'].values():c['grip']=False
        for _ in range(18):feed(packet)
        validation,_=sim.validate_targets();assert validation['accepted'],validation
        sim.preview_validation=validation;sim.validated_revision=sim.preview_revision
        before=picture('① 目标已经摆好 · 机械臂仍保持','两侧握把已松开；A 执行这两个目标，B 停止')
        before.save(args.out/'preview.png');frames.extend([before.copy() for _ in range(20)])
        hold_drift={s:float(np.linalg.norm(sim.tcp(s)[0]-tcp_before[s])*1000) for s in sim.arms}
        hold_joint_drift=float(np.max(np.abs(sim.data.qpos-q_before)))
        started=time.perf_counter();feed(packet,action='preview_execute');preflight_ms=(time.perf_counter()-started)*1000
        assert sim.mode=='checking',sim.last_action
        check_cycles=[]
        for _ in range(85):
            if sim.mode!='checking':break
            started=time.perf_counter();feed(packet);check_cycles.append((time.perf_counter()-started)*1000)
        assert sim.mode=='executing',sim.last_action
        duration=sim.startup.duration;execution_start=sim.data.time
        for k in range(600):
            feed(packet)
            if k%3==0:frames.append(picture('② 按 A 后 · 双臂执行确认目标','目标保持固定，机械臂沿平滑关节轨迹前往目标'))
            if sim.mode=='preview':break
        assert sim.mode=='preview','transition did not complete'
        after=picture('③ 执行完成 · 两个末端到达目标','下一轮：握把重新编辑，松开后再次按 A')
        after.save(args.out/'executed.png');frames.extend([after.copy() for _ in range(30)])
        montage=Image.new('RGB',(1440,650));montage.paste(before,(0,0));montage.paste(after,(720,0))
        montage.save(args.out/'comparison.png')
        frames[0].save(args.out/'preview_execute.gif',save_all=True,append_images=frames[1:],duration=50,loop=0,optimize=True)
    recorder.close()
    (args.out/'trace.jsonl').write_text(''.join(json.dumps(row,allow_nan=False)+'\n' for row in trace))
    report={'simulation_only':True,'hardware_verified':False,'calibration':'neutral static, 1s, explicit confirm',
        'preview_hold_drift_mm':hold_drift,'preview_hold_joint_drift_rad':hold_joint_drift,
        'commit_control_cycle_ms':preflight_ms,'path_check_max_control_cycle_ms':max(check_cycles),'path_check_cycles':len(check_cycles),'planned_motion_s':duration,
        'execution_including_settle_s':sim.data.time-execution_start,
        'max_command_speed_rad_s':max(command_speeds),'sampled_actual_min_mesh_clearance_m':peak_clearance,
        'final_mode':sim.mode,'arms':{}}
    for side in sim.arms:
        p,r=sim.tcp(side);target=sim.preview_targets[side]
        report['arms'][side]={'requested_translation_mm':float(np.linalg.norm(target[0]-start[side][0])*1000),
            'position_error_mm':float(np.linalg.norm(target[0]-p)*1000),
            'rotation_error_deg':float(np.linalg.norm(rotation_vector(target[1]@r.T))*180/math.pi)}
    (args.out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report,indent=2));print(args.out.resolve())


if __name__=='__main__':main()
