"""Render a saved offline grasp path; no hardware or physics commands."""
import argparse
import json
from pathlib import Path
import subprocess

import mujoco
import numpy as np
from PIL import Image,ImageDraw
from ir_openarm.tracking_probe import make_sim,set_q


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan',type=Path)
    args=parser.parse_args()
    d=json.loads(args.plan.read_text());out=args.plan.parent
    s=make_sim();times=np.array(d['times_s']);commands=np.array(d['command_q_rad'])
    for a in ('left','right'):
        s.arms[a]['tcp_offset']=s.model.site(f'task_{a}_grasp').pos.copy()
    cameras=[]
    for azimuth in (140,40):
        camera=mujoco.MjvCamera();camera.lookat[:]=[.1,0,.42];camera.distance=1.55
        camera.azimuth=azimuth;camera.elevation=-16;cameras.append(camera)
    w,h=480,400;fps=15;nframes=180
    video=out/'preview.mp4'
    proc=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{2*w}x{h+60}',
        '-r',str(fps),'-i','-','-an','-c:v','libx264','-pix_fmt','yuv420p','-crf','22',str(video)],stdin=subprocess.PIPE)
    stills=[];gif=[]
    try:
        with mujoco.Renderer(s.model,height=h,width=w) as renderer:
            for k,t in enumerate(np.linspace(0,times[-1],nframes)):
                q=np.stack([np.interp(t,times,commands[:,a,j]) for a in range(2) for j in range(7)]).reshape(2,7)
                set_q(s,q);points=[s.tcp(a)[0].copy() for a in ('left','right')]
                image=Image.new('RGB',(2*w,h+60),'#14202f');draw=ImageDraw.Draw(image)
                draw.text((12,8),f'J6 relief candidate | MODEL PREVIEW ONLY | {t:.1f} / {times[-1]:.1f} s',fill='white')
                draw.text((12,28),f'Grasp spacing {np.linalg.norm(points[1]-points[0])*1000:.1f} mm | Playback accelerated | Cyan: left; orange: right',fill='#b7d9ef')
                for c,camera in enumerate(cameras):
                    renderer.update_scene(s.data,camera=camera)
                    for pt,color in zip(points,[(.1,.8,1.,1.),(1.,.55,.15,1.)]):
                        g=renderer.scene.geoms[renderer.scene.ngeom]
                        mujoco.mjv_initGeom(g,mujoco.mjtGeom.mjGEOM_SPHERE,np.array([.012]*3),pt,np.eye(3).ravel(),np.array(color))
                        renderer.scene.ngeom+=1
                    image.paste(Image.fromarray(renderer.render()),(c*w,60))
                proc.stdin.write(image.tobytes())
                if k in (0,nframes//2,nframes-1):
                    image.save(out/f'frame_{k:03d}.png');stills.append(image.copy())
                if k%3==0:gif.append(image.resize((640,307)))
    finally:
        proc.stdin.close()
        if proc.wait()!=0:raise RuntimeError('ffmpeg failed')
    montage=Image.new('RGB',(2*w,(h+60)*3),'white')
    for n,img in enumerate(stills):montage.paste(img,(0,n*(h+60)))
    montage.save(out/'keyframes.jpg',quality=90)
    gif[0].save(out/'preview.gif',save_all=True,append_images=gif[1:],duration=200,loop=0)
    print(video.resolve(),flush=True)


if __name__=='__main__':main()
