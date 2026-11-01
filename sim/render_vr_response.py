#!/usr/bin/env python3
"""Render saved offline response traces; no devices or physics rerun."""
import argparse
import json
import subprocess
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw
from ir_openarm.tracking_probe import make_sim, set_q, SIDES


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    args=parser.parse_args()
    sim=make_sim();w,h=384,320;fps=15
    camera=mujoco.MjvCamera()
    camera.lookat[:]=[.05,0,.45]
    camera.distance,camera.azimuth,camera.elevation=1.65,140,-20
    path=args.source/'comparison.mp4'
    process=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24',
        '-s',f'{3*w}x{h+60}','-r',str(fps),'-i','-','-an','-c:v','libx264',
        '-pix_fmt','yuv420p','-threads','2','-movflags','+faststart',str(path)],stdin=subprocess.PIPE)
    try:
        with mujoco.Renderer(sim.model,height=h,width=w) as renderer:
            for case in ('yaw','diagonal'):
                rows={}
                for name in ('baseline','response_35'):
                    data=json.loads((args.source/f'{name}_{case}.json').read_text())
                    rows[name]={side:[r for r in data if r['side']==side] for side in SIDES}
                times=np.array([r['t'] for r in rows['baseline']['left']])
                for t in np.arange(0,times[-1],1/fps):
                    k=min(int(np.searchsorted(times,t)),len(times)-1)
                    canvas=Image.new('RGB',(3*w,h+60),'#132334')
                    draw=ImageDraw.Draw(canvas)
                    panels=[('baseline','reference_q_rad','TARGET'),
                            ('baseline','actual_q_rad','OLD: 0.08 rad/s'),
                            ('response_35','actual_q_rad','CANDIDATE: 0.35 rad/s')]
                    for col,(name,key,label) in enumerate(panels):
                        q=np.array([rows[name][side][k][key] for side in SIDES])
                        set_q(sim,q);renderer.update_scene(sim.data,camera=camera)
                        canvas.paste(Image.fromarray(renderer.render()),(col*w,60))
                        draw.text((col*w+10,8),label,fill='white')
                        draw.text((col*w+10,27),f'{case} | {t:.2f}s | 1x speed | SIMULATION',fill='#a6c5de')
                        if col:
                            e=[rows[name][side][k]['error_mm'] for side in SIDES]
                            draw.text((col*w+10,44),f'TCP gap L {e[0]:.1f} / R {e[1]:.1f} mm',fill='#ffce89')
                    if case=='yaw' and abs(t-1.)<.02:
                        canvas.save(args.source/'comparison.jpg')
                    process.stdin.write(canvas.tobytes())
    finally:
        process.stdin.close()
        if process.wait()!=0:raise RuntimeError('ffmpeg failed')
    print(path.resolve())


if __name__=='__main__':main()
