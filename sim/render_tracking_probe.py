#!/usr/bin/env python3
"""Render saved reference/actual joints side by side; no physics rerun or devices."""
import argparse
import json
from pathlib import Path
import subprocess
import mujoco
import numpy as np
from PIL import Image,ImageDraw
from ir_openarm.tracking_probe import make_sim,set_q,SIDES


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('trace',type=Path)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    if args.out.exists():raise ValueError('output already exists')
    rows=[json.loads(line) for line in args.trace.read_text().splitlines()]
    sim=make_sim()
    camera=mujoco.MjvCamera()
    camera.lookat[:]=[.05,0,.45];camera.distance=1.7;camera.azimuth=140;camera.elevation=-20
    fps=15;w,h=640,480
    process=subprocess.Popen(['ffmpeg','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w*2}x{h+50}',
        '-r',str(fps),'-i','-','-an','-c:v','libx264','-pix_fmt','yuv420p','-crf','23',str(args.out)],stdin=subprocess.PIPE)
    stamps=np.array([r['time_s'] for r in rows])
    try:
        with mujoco.Renderer(sim.model,height=h,width=w) as renderer:
            for k,t in enumerate(np.arange(0,stamps[-1],1/fps)):
                row=rows[min(np.searchsorted(stamps,t),len(rows)-1)]
                canvas=Image.new('RGB',(w*2,h+50),'#16202c')
                for col,key,title in [(0,'reference_q_rad','REQUESTED'),(1,'actual_q_rad','SIMULATED ACTUAL')]:
                    q=np.array([row['arms'][s][key] for s in SIDES]);set_q(sim,q)
                    renderer.update_scene(sim.data,camera=camera)
                    canvas.paste(Image.fromarray(renderer.render()),(col*w,50))
                    draw=ImageDraw.Draw(canvas)
                    draw.text((col*w+14,10),f'{title} | {t:.2f}s | SIMULATION ONLY',fill='white')
                draw=ImageDraw.Draw(canvas)
                draw.text((w+14,30),
                    f"L TCP error: {row['arms']['left']['intent_error_mm']:.1f} mm | "
                    f"R TCP error: {row['arms']['right']['intent_error_mm']:.1f} mm",fill='#ffbf69')
                if k==len(np.arange(0,stamps[-1],1/fps))//2:
                    canvas.save(args.out.with_suffix('.jpg'))
                process.stdin.write(canvas.tobytes())
    finally:
        process.stdin.close()
        if process.wait()!=0:raise RuntimeError('ffmpeg failed')
    print(args.out.resolve())


if __name__=='__main__':main()
