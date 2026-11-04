#!/usr/bin/env python3
"""Simulation-only left J5 sweep, other joint targets held at zero."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import time
import mujoco
import numpy as np
from ir_openarm.vr_core import DualArmVR, SIM_DIR
from ir_openarm.joint_trajectory import quintic


def create():
    sim = DualArmVR(task='teleop', start_at_zero=True)
    sim.startup = None
    sim.mode = 'hold'
    return sim


def segments(sim):
    lo, hi = sim.arms['left']['limits'][4]
    return [(1., 0., 0., 'ZERO'), (5., 0., lo, 'ZERO -> LOWER'),
            (1., lo, lo, 'LOWER LIMIT'), (9., lo, hi, 'LOWER -> UPPER'),
            (1., hi, hi, 'UPPER LIMIT'), (5., hi, 0., 'UPPER -> ZERO'),
            (2., 0., 0., 'ZERO / COMPLETE')]


def apply(sim, t):
    for duration, start, end, phase in segments(sim):
        if t <= duration:
            q, v = quintic(np.array([start]), np.array([end]), max(0., t), duration)
            break
        t -= duration
    else:
        q, v, phase = [0.], [0.], 'ZERO / COMPLETE'
    for side, arm in sim.arms.items():
        arm['command'] = np.zeros(7)
        arm['velocity'] = np.zeros(7)
        if side == 'left':
            arm['command'][4], arm['velocity'][4] = q[0], v[0]
    return phase


def camera(sim, detail=False):
    cam = mujoco.MjvCamera()
    cam.lookat[:] = (sim.data.xpos[sim.model.body('openarm_left_link6').id]
                     if detail else [.15, 0., .43])
    cam.distance = .46 if detail else 1.7
    cam.azimuth = 145
    cam.elevation = -18 if detail else -23
    return cam


def render(sim, out):
    from PIL import Image, ImageDraw, ImageFont
    out.mkdir(parents=True, exist_ok=True)
    fps, width, height = 20, 1280, 720
    duration = sum(s[0] for s in segments(sim))
    video = out/'left_j5_soft_limits.mp4'
    encoder = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo',
        '-pix_fmt', 'rgb24', '-s', f'{width}x{height}', '-r', str(fps), '-i', '-',
        '-an', '-c:v', 'libx264', '-crf', '20', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(video)], stdin=subprocess.PIPE)
    sim.model.vis.global_.offwidth = 640
    sim.model.vis.global_.offheight = 640
    option = mujoco.MjvOption(); option.sitegroup[:] = 0
    # Tint the left wrist in this transient model to make J5's rotating assembly visible.
    for geom in ('openarm_left_link5_visual', 'openarm_left_link6_visual', 'openarm_left_ee_base_link_visual'):
        sim.model.geom_rgba[sim.model.geom(geom).id] = [.2, .8, .65, 1.]
    font = ImageFont.truetype('/System/Library/Fonts/Menlo.ttc', 20)
    samples=[]
    try:
        with mujoco.Renderer(sim.model, height=640, width=640) as renderer:
            for frame in range(round(duration*fps)+1):
                t = frame/fps
                while sim.data.time+1e-8 < t:
                    apply(sim, sim.data.time)
                    sim.step()
                phase = apply(sim, t)
                canvas = Image.new('RGB', (width,height), '#101925')
                for detail, x in ((False,0),(True,640)):
                    renderer.update_scene(sim.data, camera=camera(sim,detail), scene_option=option)
                    canvas.paste(Image.fromarray(renderer.render()), (x,40))
                draw=ImageDraw.Draw(canvas)
                actual=math.degrees(sim.data.qpos[sim.arms['left']['q'][4]])
                target=math.degrees(sim.arms['left']['command'][4])
                draw.text((16,10),f'ZERO POSE | LEFT J5 | {t:04.1f}/{duration:.0f}s | {phase}',font=font,fill='white')
                draw.text((660,53),'LEFT WRIST CLOSE-UP',font=font,fill='#8ce5c3')
                draw.rectangle((0,680,1280,720),fill='#101925')
                draw.text((16,690),f'J5 actual {actual:+07.2f} deg | target {target:+07.2f} deg | limits [-90, +90] | SIM ONLY',font=font,fill='#8ce5c3')
                encoder.stdin.write(canvas.tobytes())
                samples.append({'t_s':t, 'phase':phase, 'target_deg':target, 'joint_deg':{s:np.rad2deg(sim.data.qpos[a['q']]).tolist() for s,a in sim.arms.items()}})
                if frame in (0,120,320,480): canvas.save(out/f'frame_{frame:04d}.png')
                if frame % 100 == 0: print(f'Render {t:.0f}/{duration:.0f}s',flush=True)
    finally:
        encoder.stdin.close()
        code=encoder.wait()
    if code: raise RuntimeError(f'ffmpeg failed: {code}')
    j5=[s['joint_deg']['left'][4] for s in samples]
    report={'simulation_only':True,'duration_s':duration,'fps':fps,'model':str(sim.model_path),
            'limits_rad':sim.arms['left']['limits'][4].tolist(),
            'j5_actual_extent_deg':[min(j5),max(j5)],
            'max_j5_tracking_error_deg':max(abs(s['joint_deg']['left'][4]-s['target_deg']) for s in samples),
            'max_other_joint_deviation_deg':max(abs(q) for s in samples for side,qs in s['joint_deg'].items() for i,q in enumerate(qs) if side!='left' or i!=4),
            'final_joint_deg':samples[-1]['joint_deg'],'body_collision_enabled':False,'video':str(video)}
    (out/'samples.json').write_text(json.dumps(samples))
    (out/'report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)
    if report['max_j5_tracking_error_deg']>2 or report['max_other_joint_deviation_deg']>1:
        raise RuntimeError('tracking check failed')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--viewer',action='store_true')
    parser.add_argument('--out',type=Path,default=SIM_DIR/'motion_preview'/'left_j5_limits')
    args=parser.parse_args();sim=create()
    if not args.viewer:
        render(sim,args.out);return
    from mujoco import viewer
    with viewer.launch_passive(sim.model,sim.data) as window:
        cam=camera(sim)
        window.cam.lookat[:]=cam.lookat
        for key in ('distance','azimuth','elevation'):setattr(window.cam,key,getattr(cam,key))
        window.opt.sitegroup[:]=0
        begin=time.monotonic();duration=sum(s[0] for s in segments(sim))
        print('SIMULATION ONLY: zero -> J5 lower -> upper -> zero. Close window to exit.',flush=True)
        while window.is_running():
            now=time.monotonic()-begin
            while sim.data.time<now:
                apply(sim,min(sim.data.time,duration));sim.step()
            window.sync();time.sleep(.01)

if __name__=='__main__':main()
