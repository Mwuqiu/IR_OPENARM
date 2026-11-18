"""Render a schema-2 sync route in MuJoCo (model preview only; no hardware)."""
import argparse, json, subprocess
from pathlib import Path
import mujoco, numpy as np
from PIL import Image, ImageDraw
from ir_openarm.tracking_probe import make_sim, set_q

SIDES = ('left', 'right')
import json as _json
cal = _json.load(open(str(Path(__file__).resolve().parent.parent / 'config/vr_grippers_20261118.json')))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('route', type=Path)
    ap.add_argument('--out', type=Path, default=None)
    a = ap.parse_args()
    d = json.loads(a.route.read_text())
    out = a.out or a.route.parent
    P = {s: np.array(d['paths'][s]) for s in SIDES}
    # shared progress: arc length normalized per side, advance both by one p in [0,1]
    arc = {s: np.concatenate([[0.], np.cumsum(np.abs(np.diff(P[s], axis=0)).max(axis=1))]) for s in SIDES}
    s_sim = make_sim()
    j7lim = d.get('j7_limit_rad', {})
    cams = []
    for az in (140, 40):
        c = mujoco.MjvCamera(); c.lookat[:] = [.1, 0, .42]; c.distance = 1.7; c.azimuth = az; c.elevation = -14; cams.append(c)
    w, h = 480, 400; fps = 20; nframes = 160
    video = out / 'ascent_preview.mp4'
    proc = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                             '-s', f'{2*w}x{h+70}', '-r', str(fps), '-i', '-', '-an', '-c:v', 'libx264',
                             '-pix_fmt', 'yuv420p', '-crf', '22', str(video)], stdin=subprocess.PIPE)
    gif = []; stills = []
    try:
        with mujoco.Renderer(s_sim.model, height=h, width=w) as r:
            for k, p in enumerate(np.linspace(0, 1, nframes)):
                q = np.zeros((2, 7))
                for i, s in enumerate(SIDES):
                    x = p * arc[s][-1]
                    q[i] = np.stack([np.interp(x, arc[s], P[s][:, j]) for j in range(7)])
                set_q(s_sim, q)
                # Set gripper (ID8) angle -> finger joints
                for i, sd in enumerate(SIDES):
                    ev = d.get('events', {}).get(sd, [])
                    g0 = d.get('start_grip', {}).get(sd, 0)
                    # determine grip state at progress p
                    state = g0
                    for e in sorted(ev, key=lambda e: e['u']):
                        if p >= e['u']: state = e['goal']
                    # state 1=open, 0=closed; map to finger joint angle
                    cal_data = cal['arms'][sd]
                    id8 = cal_data['open_rad'] if state else cal_data['closed_rad']
                    # linear map: ID8 open -> finger fully open, closed -> finger 0
                    op, cl = cal_data['open_rad'], cal_data['closed_rad']
                    frac = (id8 - cl) / (op - cl) if abs(op - cl) > 1e-6 else 0.
                    for fi in s_sim.arms[sd]['fingers']:
                        lo, hi = s_sim.model.jnt_range[np.where(s_sim.model.jnt_qposadr==fi)[0][0]]
                        s_sim.data.qpos[fi] = lo + frac * (hi - lo)
                mujoco.mj_forward(s_sim.model, s_sim.data)
                img = Image.new('RGB', (2*w, h+70), '#14202f'); dr = ImageDraw.Draw(img)
                dr.text((12, 8), f'仅上升 · J7->机械限位(同步) · 仅模型预览 · 进度 {p*100:4.0f}%', fill='white')
                j7 = {s: np.degrees(q[i, 6]) for i, s in enumerate(SIDES)}
                dr.text((12, 28), f"J7 左 {j7['left']:+6.1f}° (限位 {np.degrees(j7lim.get('left',0)):+.0f})  右 {j7['right']:+6.1f}° (限位 {np.degrees(j7lim.get('right',0)):+.0f})", fill='#b7d9ef')
                dr.text((12, 48), f"J1 左 {np.degrees(q[0,0]):+6.1f}°  右 {np.degrees(q[1,0]):+6.1f}°  青=左 橙=右", fill='#b7d9ef')
                for c, cam in enumerate(cams):
                    r.update_scene(s_sim.data, camera=cam)
                    img.paste(Image.fromarray(r.render()), (c*w, 70))
                proc.stdin.write(img.tobytes())
                if k % 4 == 0:
                    gif.append(img.resize((620, 303)))
                if k in (0, nframes//2, nframes-1):
                    stills.append(img.copy())
    finally:
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError('ffmpeg failed')
    gif[0].save(out/'ascent_preview.gif', save_all=True, append_images=gif[1:], duration=120, loop=0)
    mont = Image.new('RGB', (2*w, (h+70)*3), 'white')
    for n, im in enumerate(stills):
        mont.paste(im, (0, n*(h+70)))
    mont.save(out/'ascent_keyframes.jpg', quality=90)
    print((out/'ascent_preview.gif').resolve())
    print((out/'ascent_keyframes.jpg').resolve())


if __name__ == '__main__':
    main()
