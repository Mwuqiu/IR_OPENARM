#!/usr/bin/env python3
"""Dual-arm choreography using the same model, home and PD physics as VR. Simulation only."""
import argparse
import json
import math
from pathlib import Path
import time

import mujoco
import numpy as np

from ir_openarm.vr_core import DualArmVR, SIM_DIR
from ir_openarm.joint_trajectory import quintic


class Choreography:
    def __init__(self, sim, path=SIM_DIR/'dual_motion.json', ready_only=False):
        self.sim = sim
        self.segments = []
        self.duration = 0.
        previous = {s: sim.data.qpos[a['q']].copy() for s, a in sim.arms.items()}
        frames = json.loads(Path(path).read_text())['frames']
        if ready_only:
            frames = [{'name': '准备完成', 'duration_s': 2, 'left': 'home', 'right': 'home'}]
        if any(np.max(np.abs(previous[s]-a['home'])) > 1e-8 for s, a in sim.arms.items()):
            frames = [{'name': '零位到VR准备姿态', 'duration_s': sim.config.get('startup_duration_s', 12),
                       'left': 'home', 'right': 'home'}]+frames
        for frame in frames:
            duration = float(frame['duration_s'])
            if not math.isfinite(duration) or duration <= 0:
                raise ValueError('invalid segment duration')
            end = {}
            for side, arm in sim.arms.items():
                end[side] = (arm['home'].copy() if frame[side] == 'home'
                             else np.asarray(frame[side], dtype=float))
                if end[side].shape != (7,) or not np.isfinite(end[side]).all():
                    raise ValueError('invalid keyframe')
                lo, hi = arm['limits'].T
                if np.any(end[side] < lo+.035) or np.any(end[side] > hi-.035):
                    raise ValueError(f'{side}: keyframe outside limits')
                delta = np.abs(end[side]-previous[side])
                if np.max(1.875*delta/duration) > sim.config['max_joint_speed_rad_s']:
                    raise ValueError('segment exceeds configured speed')
                if np.max((10/math.sqrt(3))*delta/duration**2) > sim.config['max_joint_accel_rad_s2']:
                    raise ValueError('segment exceeds configured acceleration')
            self.segments.append((self.duration, duration, frame['name'], previous, end))
            self.duration += duration
            previous = end
        if not self.segments:
            raise ValueError('empty choreography')

    def sample(self, t):
        t = float(np.clip(t, 0., self.duration))
        segment = self.segments[-1]
        for candidate in self.segments:
            if t < candidate[0]+candidate[1]:
                segment = candidate
                break
        start, duration, name, before, after = segment
        return name, {s: quintic(before[s], after[s], t-start, duration) for s in before}

    def apply(self, t):
        name, targets = self.sample(t)
        for side, (q, velocity) in targets.items():
            self.sim.arms[side]['command'] = q
            self.sim.arms[side]['velocity'] = velocity
        return name


def camera():
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [.20, 0., .46]
    cam.distance = 1.7
    cam.azimuth = 145
    cam.elevation = -23
    return cam


def evaluate(sim, motion, out, render=False):
    """Run actual PD/gravity physics; save tracking and workspace observations."""
    out.mkdir(parents=True, exist_ok=True)
    from PIL import Image, ImageDraw
    sim.model.vis.global_.offwidth = 960
    sim.model.vis.global_.offheight = 640
    renderer = mujoco.Renderer(sim.model, height=640, width=960) if render else None
    options = mujoco.MjvOption()
    options.sitegroup[:] = 0
    frames, samples = [], []
    maximum_error = maximum_velocity = 0.
    minimum_tip_z = minimum_tip_separation = math.inf
    last_name = None
    phase_index = 0
    start_time = sim.data.time
    next_frame = 0.
    try:
        for k in range(round(motion.duration/sim.model.opt.timestep)+1):
            t = k*sim.model.opt.timestep
            name = motion.apply(t)
            if k % 20 == 0:
                tips = [sim.data.site_xpos[sim.model.site(f'task_{s}_grasp').id].copy() for s in sim.arms]
                minimum_tip_z = min(minimum_tip_z, *(p[2] for p in tips))
                minimum_tip_separation = min(minimum_tip_separation, np.linalg.norm(tips[0]-tips[1]))
                for arm in sim.arms.values():
                    q = sim.data.qpos[arm['q']]
                    lo, hi = arm['limits'].T
                    if np.any(q < lo-1e-6) or np.any(q > hi+1e-6):
                        raise RuntimeError('actual joint exceeded model limits')
                    maximum_error = max(maximum_error, float(np.max(np.abs(q-arm['command']))))
                    maximum_velocity = max(maximum_velocity, float(np.max(np.abs(sim.data.qvel[arm['dof']]))))
                samples.append({'t_s': round(t, 3), 'phase': name,
                                'joint_rad': {s: sim.data.qpos[a['q']].tolist() for s, a in sim.arms.items()}})
            if renderer and t+1e-9 >= next_frame:
                renderer.update_scene(sim.data, camera=camera(), scene_option=options)
                picture = Image.fromarray(renderer.render())
                draw = ImageDraw.Draw(picture)
                draw.rectangle((0, 0, 960, 34), fill=(18, 27, 38))
                draw.text((16, 10), f'DUAL ARM DEMO | {t:04.1f} / {motion.duration:.0f}s | SIMULATION', fill='white')
                frames.append(picture)
                if last_name != name:
                    picture.save(out/f'phase_{phase_index:02}.png')
                    phase_index += 1
                if k == 0:
                    picture.save(out/'start_pose.png')
                last_name = name
                next_frame += .2
            if k < round(motion.duration/sim.model.opt.timestep):
                sim.step()
        final_error = max(float(np.max(np.abs(sim.data.qpos[a['q']]-a['home']))) for a in sim.arms.values())
        report = {'simulation_only': True, 'duration_s': motion.duration,
                  'task': sim.task_name,
                  'model': str(sim.model_path), 'elapsed_physics_s': sim.data.time-start_time,
                  'max_tracking_error_deg': math.degrees(maximum_error),
                  'max_actual_joint_speed_deg_s': math.degrees(maximum_velocity),
                  'final_home_error_deg': math.degrees(final_error),
                  'min_grasp_site_height_m': float(minimum_tip_z),
                  'min_grasp_site_separation_m': float(minimum_tip_separation),
                  'body_collision_enabled': False,
                  'note': 'Tip observations do not certify whole-arm collision clearance or hardware safety.',
                  'home_deg': {s: np.rad2deg(a['home']).tolist() for s, a in sim.arms.items()},
                  'phases': [segment[2] for segment in motion.segments]}
        if renderer:
            frames[-1].save(out/'vr_ready.png')
            frames[0].save(out/'dual_motion.gif', save_all=True, append_images=frames[1:],
                           duration=200, loop=0, optimize=True)
        (out/'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
        (out/'samples.json').write_text(json.dumps(samples, ensure_ascii=False))
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if maximum_error > math.radians(6) or final_error > math.radians(1):
            raise RuntimeError('tracking verification failed')
        return report
    finally:
        if renderer:
            renderer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--render', action='store_true', help='save ready pose and animated GIF')
    parser.add_argument('--task', choices=['teleop', 'pick-place'], default='teleop')
    parser.add_argument('--mode', choices=['demo', 'ready'], default='demo')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    sim = DualArmVR(task=args.task, start_at_zero=args.task == 'teleop')
    sim.startup = None  # This runner owns the same quintic trajectory explicitly.
    motion = Choreography(sim, ready_only=args.mode == 'ready')
    if args.headless or args.render:
        evaluate(sim, motion, args.out or SIM_DIR/'motion_preview'/f'{args.task}_{args.mode}', render=args.render)
        return
    from mujoco import viewer
    print(f'纯仿真：{args.task}，{motion.duration:.0f}秒动作，结束保持VR准备姿态；关窗退出。', flush=True)
    with viewer.launch_passive(sim.model, sim.data) as window:
        cam = camera()
        for key in ('distance', 'azimuth', 'elevation'):
            setattr(window.cam, key, getattr(cam, key))
        window.cam.lookat[:] = cam.lookat
        begin = time.monotonic()
        phase = None
        while window.is_running():
            now = time.monotonic()
            target_time = min(now-begin, motion.duration)
            while sim.data.time < now-begin:
                name = motion.apply(min(sim.data.time, target_time))
                if name != phase:
                    print(name, flush=True)
                    phase = name
                sim.step()
            window.sync()
            time.sleep(.01)


if __name__ == '__main__':
    main()
