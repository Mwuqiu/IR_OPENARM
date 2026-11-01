#!/usr/bin/env python3
"""Quest 3S controls the pinned complete OpenArm dual-arm MuJoCo simulation."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import time

import mujoco
import numpy as np

from ir_openarm.vr_core import DualArmVR, SIM_DIR
from cameras import CAMERAS
from ir_openarm.control_clock import PhysicsClock
from ir_openarm.input_batch import coalesce_inputs
from ir_openarm.simulation_factory import create_sim


def tick(sim, bridge, now, dt, native=None, recorder=None, diagnostics=None):
    # Expire previous ownership before accepting packets received after a pause.
    if now - sim.last_receive > sim.config['input_timeout_s'] and any(a['engaged'] for a in sim.arms.values()):
        sim.connection_lost()
    packets = bridge.drain()
    if native is not None:
        packets = [(p, t) for p, t in packets if isinstance(p, dict) and 'action' in p]
        packets += native.drain()
        packets.sort(key=lambda frame: frame[1])
    if diagnostics is not None:diagnostics.capture(packets)
    if recorder is not None:
        recorder.capture(sim, packets, now)
    # Explicit stop/disable wins over later inputs in the same batch.
    stops = [(p, t) for p, t in packets if isinstance(p, dict) and p.get('action') in ('disable', 'stop', 'hold', 'input_pause')]
    if stops:
        p, t = next(((p,t) for p,t in reversed(stops) if p['action']=='disable'), stops[-1])
        sim.accept(p, now)
        bridge.status(sim.status())
        return
    packets = coalesce_inputs(packets)
    fresh_pose = any(isinstance(p, dict) and 'action' not in p and now-t <= sim.config['input_timeout_s'] for p,t in packets)
    for packet, received in packets:
        if packet is None:
            sim.connection_lost()
            continue
        if now - received > sim.config['input_timeout_s']:
            if isinstance(packet, dict) and 'action' not in packet and not fresh_pose:
                sim.connection_lost()
            continue
        try:
            sim.accept(packet, received)
        except (ValueError, TypeError, KeyError):
            sim.connection_lost()
    sim.update(now, dt)
    bridge.status(sim.status())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=SIM_DIR / 'vr_config.json')
    parser.add_argument('--task', choices=['teleop', 'pick-place'], help='teleop: empty scene, zero-to-ready startup; pick-place: table task')
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--port', type=int, default=8443)
    parser.add_argument('--headless-check', action='store_true')
    parser.add_argument('--no-viewer',action='store_true',help='keep simulation and HTTPS camera streams running without a desktop viewer; Ctrl+C stops')
    parser.add_argument('--input-source', choices=['webxr', 'native'], default='webxr')
    parser.add_argument('--native-host', default='127.0.0.1', help='simulation UDP binding; use LAN IP for Quest')
    parser.add_argument('--native-port', type=int, default=5006)
    parser.add_argument('--native-key', type=Path, help='optional signed native protocol, same as physical input')
    parser.add_argument('--native-client-host', help='LAN address exported to Quest connection.json')
    parser.add_argument('--camera-fps', type=float, default=30.)
    parser.add_argument('--no-wrist-views', action='store_true',help='hide desktop wrist views in continuous mode')
    parser.add_argument('--record-input', type=Path, help='canonical JSONL, starts after startup with released grips')
    parser.add_argument('--diagnostics',type=Path,help='simulation transport/timing JSONL; no control changes')
    args = parser.parse_args()
    selected_task = args.task or json.loads(args.config.read_text()).get('task', 'teleop')
    sim = create_sim(args.config, task=args.task, start_at_zero=selected_task == 'teleop')
    if not 1 <= args.camera_fps <= 60:
        raise ValueError('camera-fps must be in [1,60]')
    if args.input_source == 'native' and sim.fixed_basis is None:
        raise ValueError('native input requires fixed reference config, e.g. sim/vr_neck_config.json')
    sim.config['input_source'] = args.input_source
    if args.headless_check:
        startup_seconds = 0.
        if sim.startup is not None:
            while sim.startup is not None:
                sim.step(100)
            startup_seconds = sim.data.time
        start = sim.data.qpos.copy()
        sim.step(2000)
        arm_indices = np.concatenate([a['q'] for a in sim.arms.values()])
        drift = float(np.max(np.abs(sim.data.qpos[arm_indices] - start[arm_indices])))
        print(json.dumps({'model': str(sim.model_path), 'mujoco': mujoco.__version__,
                          'task': sim.task_name, 'zero_to_ready_physics_s': startup_seconds,
                          'joints': sim.model.njnt, 'actuators': sim.model.nu,
                          'hold_drift_rad_2s': drift, 'finite': bool(np.isfinite(sim.data.qpos).all())}, indent=2))
        return 0 if drift < 0.02 else 1
    from ir_openarm.vr_server import BrowserBridge, local_ip
    from mujoco import viewer as mjviewer
    bridge = BrowserBridge(args.host, args.port)
    bridge.start()
    if args.input_source == 'native':
        print(f'电脑浏览器打开 https://{local_ip()}:{args.port} 作为控制面板；Quest 运行原生应用，无需进入网页沉浸式。', flush=True)
    else:
        print(f'Quest 浏览器打开 https://{local_ip()}:{args.port}，确认本地证书，点击进入 VR。', flush=True)
    if sim.config.get('interaction_mode') == 'continuous':
        print('仅仿真：开始时双手松握静止自动校准一次；握把按住连续跟随，松开保持。A/B/X/Y无动作。仿真角落显示中文状态。', flush=True)
    elif hasattr(sim, 'preview_targets'):
        print('仅仿真：X静止采样→Y确认朝向；握把编辑目标→松开冻结；A执行双臂目标，B停止。电脑打开 ?console=1，Quest打开 ?input=1。', flush=True)
    else:
        print('先松开两侧握把，再按住控制；扳机张开夹爪。松手/断线保持。仅仿真，'+('Ctrl+C退出。' if args.no_viewer else '关窗退出。'), flush=True)
    if sim.startup:
        print('空场景：从双臂零位用12秒平滑进入VR准备姿态，稳定后才接受握把输入。', flush=True)
    native = cameras = recorder = diagnostics = None
    try:
        if args.diagnostics:
            from live_diagnostics import LiveDiagnostics
            diagnostics=LiveDiagnostics(args.diagnostics)
        from camera_worker import CameraWorker
        continuous_view = sim.config.get('interaction_mode') == 'continuous'
        from viewer_snapshot import ViewerSnapshot
        display = ViewerSnapshot(sim) if continuous_view and not args.no_viewer else None
        wrist_views = continuous_view and not args.no_viewer and not args.no_wrist_views
        camera_width = 384 if wrist_views else 640
        cameras = CameraWorker(sim.model_path,width=camera_width,height=camera_width*3//4)
        if args.record_input:
            from teleop_recording import InputRecorder
            recorder = InputRecorder(args.record_input)
        if args.input_source == 'native':
            if args.native_key:
                from secure_native import SecureNativeReceiver,credential
                key=credential(args.native_key)
                native=SecureNativeReceiver(key,args.native_host,args.native_port)
                path=native.export_client(SIM_DIR/'.vr-runtime/native-client.json',key,args.native_client_host or local_ip())
                print(f'Quest模拟连接配置：{path}（本次启动有效）',flush=True)
            else:
                from native_input import NativeUDP
                native = NativeUDP(args.native_host, args.native_port)
            print(f'仅仿真原生输入：{native.address}；固定参考系，等待先松开再握住。', flush=True)
        def viewer_key(key):
            action = 'recalibrate' if key == ord('C') else 'reset_task' if key == ord('R') and sim.task else None
            if continuous_view and action:
                with bridge.lock:
                    bridge.frames.append(({'session':'viewer','action':action,
                        'request_id':f'viewer-{time.monotonic_ns()}'},time.monotonic()))
        with (nullcontext(None) if args.no_viewer else mjviewer.launch_passive(
                display.model if display else sim.model, display.data if display else sim.data,
                show_left_ui=not continuous_view, show_right_ui=not continuous_view,
                key_callback=viewer_key if continuous_view else None)) as viewer:
            from vr_hud import VRHud
            hud = VRHud() if sim.config.get('interaction_mode') == 'continuous' else None
            if viewer is not None:
                viewer.cam.distance = 1.65
                # For heading calibration, view from behind the robot: +X
                # goes forward into the scene, +Y appears on screen left.
                viewer.cam.azimuth = 25 if hasattr(sim, 'preview_targets') else 0 if sim.heading_calibration is not None else 220
                viewer.cam.elevation = -40 if sim.heading_calibration is not None else -28
                viewer.cam.lookat[:] = [.25, .05, .39]
                if continuous_view:
                    viewer.cam.azimuth = 0
                    viewer.cam.elevation = -60
                    viewer.cam.lookat[:] = [.3, 0, .40]
            last = time.monotonic()
            clock = PhysicsClock(sim.model.opt.timestep)
            next_image = 0.0
            while viewer is None or viewer.is_running():
                now = time.monotonic()
                elapsed = now-last
                dt = min(elapsed, 0.05)
                last = now
                tick(sim, bridge, now, dt, native, recorder, diagnostics)
                steps = clock.advance(elapsed)
                if steps:
                    try:
                        sim.step(steps)
                    except RuntimeError as exc:
                        if diagnostics:
                            # Automatic reset leaves finite reset-state data;
                            # preserve preceding control cycles before exiting.
                            try:
                                diagnostics.record_flight(sim.status(),time.monotonic(),str(exc))
                            except (ValueError, TypeError):
                                pass  # Nonfinite state must not hide the original fault.
                        raise
                if viewer is not None:
                    if hasattr(sim, 'preview_targets'):
                        from target_gizmos import draw_targets
                        with viewer.lock():
                            draw_targets(viewer.user_scn, sim, clear=True)
                    if hud is not None:
                        hud.update(viewer, sim.status(), now,camera_frames=bridge.camera_frames,
                                   camera_timestamp=bridge.camera_timestamp,camera_error=cameras.error,
                                   wrist_cameras=wrist_views)
                    if display is not None:
                        display.sync(viewer, sim)
                    else:
                        viewer.sync()
                web_cameras = bridge.camera_requested(now)
                if now >= next_image and (wrist_views or web_cameras):
                    cameras.submit(sim, now, CAMERAS if web_cameras else ('left_wrist','right_wrist'))
                    fps = min(args.camera_fps,12.) if wrist_views else args.camera_fps
                    next_image = now+1/fps
                rendered = cameras.poll()
                if rendered:
                    with bridge.lock:
                        bridge.camera_frames = rendered['frames']
                        bridge.frame_jpeg = rendered['frames'].get('chest')
                        bridge.camera_timestamp = rendered['snapshot_time']
                status = sim.status()
                status['timing'] = {**clock.status(), 'period_ms': elapsed*1000,
                    'camera_render_requested': wrist_views or web_cameras,
                    'camera_error': cameras.error, 'camera_age_ms': (now-bridge.camera_timestamp)*1000 if bridge.camera_timestamp else None}
                if native is not None and hasattr(native,'status'):status['native']=native.status()
                if diagnostics:
                    status['network']=diagnostics.snapshot(now,bridge.owner)
                    diagnostics.write(status,now)
                bridge.status(status)
                time.sleep(max(0., 1 / sim.config['control_hz'] - (time.monotonic() - now)))
    except KeyboardInterrupt:
        pass
    finally:
        if cameras is not None: cameras.close()
        if native is not None: native.close()
        if recorder is not None: recorder.close()
        if diagnostics is not None: diagnostics.close()
        bridge.close()
    return 0


if __name__ == '__main__':
    import sys
    sys.path.insert(0, str(SIM_DIR.parent))
    from ir_openarm.terminal_log import run_logged
    raise SystemExit(run_logged(main))
