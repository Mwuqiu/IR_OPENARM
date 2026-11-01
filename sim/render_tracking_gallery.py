#!/usr/bin/env python3
"""Render a device-free gallery from a saved probe matrix (no physics rerun)."""
import argparse
import json
import subprocess
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ir_openarm.tracking_probe import SIDES, make_sim, set_q

STAGES = {'check': '小幅检查', 'normal': '正常幅度', 'wide': '大幅度'}
ARMS = {'left': '左臂', 'right': '右臂', 'both': '双臂'}
PATTERNS = {'yaw': '摆动 · J1', 'lift': '抬升 · J2', 'reach': '伸缩 · J4', 'diagonal': '组合 · J1/J2/J4'}
COLORS = [(0.25, 0.78, 1., 1.), (1., 0.6, 0.22, 1.)]


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def render(sim, renderer, camera, source, out, case, fps):
    rows = {layer: read_rows(source / f"{case['id']}_{layer}.jsonl")
            for layer in ('joint', 'cartesian')}
    stamps = {layer: np.array([r['time_s'] for r in trace]) for layer, trace in rows.items()}
    duration = min(t[-1] for t in stamps.values())
    paths = [np.array([r['arms'][s]['reference_tcp_m'] for r in rows['joint']])
             for s in SIDES]
    fontpath = '/System/Library/Fonts/STHeiti Medium.ttc'
    font = ImageFont.truetype(fontpath, 19)
    small = ImageFont.truetype(fontpath, 15)
    w, h, header = 480, 400, 100
    video = out / f"{case['id']}.mp4"
    temp = video.with_suffix('.partial.mp4')
    process = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo',
        '-pix_fmt', 'rgb24', '-s', f'{w*3}x{h+header}', '-r', str(fps), '-i', '-',
        '-an', '-c:v', 'libx264', '-threads', '2', '-pix_fmt', 'yuv420p',
        '-crf', '22', '-movflags', '+faststart', str(temp)], stdin=subprocess.PIPE)
    times = np.arange(0, duration + 0.5/fps, 1/fps)
    try:
        for frame, t in enumerate(times):
            current = {layer: trace[min(np.searchsorted(stamps[layer], t, side='right')-1,
                                        len(trace)-1)] for layer, trace in rows.items()}
            canvas = Image.new('RGB', (w*3, h+header), '#111e2c')
            draw = ImageDraw.Draw(canvas)
            title = f"{STAGES[case['stage']]} / {ARMS[case['side']]} / {PATTERNS[case['pattern']]}"
            draw.text((14, 7), f'{title}     {t:05.2f} / {duration:.2f}s    仿真回放 · 原速', font=font, fill='white')
            draw.text((1120, 9), '蓝色＝左臂    橙色＝右臂', font=small, fill='#c6d4e4')
            panels = [('joint', 'reference_q_rad', '① 规划目标'),
                      ('joint', 'actual_q_rad', '② 关节伺服 · 仿真反馈'),
                      ('cartesian', 'actual_q_rad', '③ 经 IK 控制 · 仿真反馈')]
            for col, (layer, key, label) in enumerate(panels):
                row = current[layer]
                set_q(sim, np.array([row['arms'][s][key] for s in SIDES]))
                renderer.update_scene(sim.data, camera=camera)
                scene = renderer.scene
                for i, side in enumerate(SIDES):
                    if case['side'] not in (side, 'both'):
                        continue
                    points = paths[i][np.linspace(0, len(paths[i])-1, 65, dtype=int)]
                    for a, b in zip(points, points[1:]):
                        if np.linalg.norm(b-a) < 1e-6:
                            continue
                        geom = scene.geoms[scene.ngeom]
                        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CAPSULE,
                            np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.array(COLORS[i]))
                        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, .002, a, b)
                        scene.ngeom += 1
                canvas.paste(Image.fromarray(renderer.render()), (col*w, header))
                draw.text((col*w+14, 39), label, font=font, fill='#e0edfc')
                if col:
                    errors = '   '.join(f"{'左' if s=='left' else '右'} {row['arms'][s]['intent_error_mm']:.1f} mm" for s in SIDES)
                    draw.text((col*w+14, 70), f'末端距规划目标：{errors}', font=small, fill='#ffd097')
                else:
                    draw.text((14, 70), '细线＝完整目标路径；各段平滑往返，末尾保持', font=small, fill='#b7ccdf')
            if frame == len(times)//2:
                canvas.save(video.with_suffix('.jpg'))
            process.stdin.write(canvas.tobytes())
    finally:
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError(f'ffmpeg failed: {case["id"]}')
    temp.rename(video)
    print(f"Rendered {case['id']} ({duration:.2f}s)", flush=True)


def gallery(out, plan, report):
    data = []
    for c in plan['cases']:
        result = report['cases'][c['id']]
        data.append(dict(id=c['id'], stage=c['stage'], side=c['side'], pattern=c['pattern'],
            title=f"{ARMS[c['side']]} · {PATTERNS[c['pattern']]}",
            accepted=c['preflight']['accepted'], reasons=c['preflight']['reasons'],
            duration=c['times_s'][-1]+c['settle_s'],
            speed=c['preflight']['peak_tcp_speed_m_s']*100,
            excursion=c['preflight']['max_excursion_m']*100,
            gap=c['preflight']['clearance_m']*1000,
            joint=result.get('joint', {}).get('error_p95_mm'),
            cartesian=result.get('cartesian', {}).get('error_p95_mm')))
    template = Path(__file__).with_name('tracking_gallery.html').read_text()
    (out/'index.html').write_text(template.replace('__CASES_JSON__', json.dumps(data, ensure_ascii=False)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--fps', type=int, default=15)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plan = json.loads((args.source/'plan.json').read_text())
    report = json.loads((args.source/'report.json').read_text())
    sim = make_sim()
    for i in range(sim.model.ngeom):
        name = sim.model.geom(i).name or ''
        for side, tint in [('left', [.61, .84, 1., 1.]), ('right', [1., .78, .54, 1.])]:
            if f'_{side}_' in name:
                sim.model.geom_rgba[i] = tint
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [.05, 0, .45]
    camera.distance, camera.azimuth, camera.elevation = 1.65, 140, -20
    with mujoco.Renderer(sim.model, height=400, width=480) as renderer:
        for c in plan['cases']:
            if c['preflight']['accepted']:
                render(sim, renderer, camera, args.source, args.out, c, args.fps)
    gallery(args.out, plan, report)
    print(args.out.resolve()/'index.html', flush=True)


if __name__ == '__main__':
    main()
