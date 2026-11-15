#!/usr/bin/env python3
"""键盘双臂遥操作（替代 VR 输入）。默认仿真；--hardware 接真机双臂。

真机流程与 vr_real 相同：只读预检 → 本地一次回车 + 3 秒倒计时 → 在当前位置渐入
保持（不自动运动）→ 0 回准备姿态（关节在软限位外时先自动慢速回区）→ 回车开始
跟随 → 键盘操作 → 空格保持 → 9 回零位 → Esc 退出并确认双臂失能。
仿真加 --from-zero 可从零位按同样的按键顺序演练。
macOS 带窗口仿真请用：.venv/bin/mjpython -m ir_openarm.cli.keyboard_teleop
"""
import argparse
from contextlib import ExitStack, nullcontext
from datetime import datetime
import json
import sys
import time

import mujoco
import numpy as np

from ..keyboard_teleop import KEY_CARD, KEYMAP, SIDES, KeyboardTeleop, TerminalKeys, make_keyboard_sim
from ..paths import config_dir, logs_dir

TRACKING_FILES = {'smooth': 'vr_tracking_tuned.json', 'responsive': 'vr_tracking_responsive_sim.json'}


class StatusLine:
    def __init__(self):
        self.last = None

    def show(self, text):
        if text != self.last:
            sys.stdout.write('\r\033[K' + text)
            sys.stdout.flush()
            self.last = text

    def newline(self):
        if self.last is not None:
            sys.stdout.write('\n')
            sys.stdout.flush()
        self.last = None


def collect(keys, teleop, now):
    """Read pending keys; returns (packets, quit)."""
    packets, quit_ = [], False
    for key in keys.read(0.):
        if key == 'quit':
            quit_ = True
            break
        packets += teleop.handle(key, now)
    packets.append(teleop.packet(now))
    return packets, quit_


def draw_targets(viewer, sim):
    scene = viewer.user_scn
    scene.ngeom = 0
    for s in SIDES:
        a = sim.arms[s]
        if not a['engaged'] or a['target'] is None or scene.ngeom >= scene.maxgeom:
            continue
        mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([.012, 0, 0]),
                            np.asarray(a['target'][0]), np.eye(3).ravel(),
                            np.array([.2, .9, .8, .7], dtype=np.float32))
        scene.ngeom += 1


def rear_camera(cam):
    """View from behind the robot, matching the key directions:
    W/I go into the screen (+X), A/J go screen-left (+Y)."""
    cam.azimuth, cam.elevation, cam.distance = 0, -40, 1.5
    cam.lookat[:] = [.3, 0, .4]


def run_sim(args):
    from ..keyboard_hud import hud_state
    sim = make_keyboard_sim(start_at_zero=False, from_zero=args.from_zero)
    sim.config['input_source'] = 'keyboard'
    teleop = KeyboardTeleop(sim)
    hud = None
    if args.no_viewer:
        viewer_ctx = nullcontext(None)
    else:
        from mujoco import viewer as mjviewer
        try:
            from ..keyboard_hud import KeyboardHud
            hud = KeyboardHud()
        except ImportError:
            print('未安装 Pillow：窗口内不显示操作说明（pip install Pillow）。')

        def wrong_window(keycode):
            # Keys typed into the MuJoCo window never drive the arms (no Shift
            # info, and they collide with the viewer's own shortcuts); flag it.
            teleop.wrong_window_at = time.monotonic()
        try:
            viewer_ctx = mjviewer.launch_passive(sim.model, sim.data, show_left_ui=False, show_right_ui=False,
                                                 key_callback=wrong_window)
        except RuntimeError as exc:
            print(f'无法打开仿真窗口：{exc}\nmacOS 请用 .venv/bin/mjpython -m ir_openarm.cli.keyboard_teleop，'
                  '或加 --no-viewer 只看状态行。', flush=True)
            return 2
    from ..control_clock import PhysicsClock
    print('仅仿真：键盘控制双臂。窗口左上角是操作说明，青色小球=当前末端目标。按键请在本终端输入。')
    if args.from_zero:
        print('从零位开始（与真机上电一致）：先按 0 回准备姿态，到位后按回车开始跟随。')
    print(KEY_CARD, flush=True)
    status = StatusLine()
    clock = PhysicsClock(sim.model.opt.timestep)
    period = 1 / sim.config['control_hz']
    with TerminalKeys() as keys, viewer_ctx as viewer:
        if viewer is not None:
            rear_camera(viewer.cam)
            # Undo visualization toggles from stray keys typed into the window
            # (render flags such as wireframe are not exposed and cannot be).
            vis_flags = viewer.opt.flags.copy()
        last = time.monotonic()
        while viewer is None or viewer.is_running():
            now = time.monotonic()
            elapsed, last = now - last, now
            packets, quit_ = collect(keys, teleop, now)
            if quit_:
                break
            for p in packets:
                try:
                    sim.accept(p, now)
                except (ValueError, TypeError, KeyError):
                    sim.connection_lost()
            sim.update(now, min(elapsed, .05))
            steps = clock.advance(elapsed)
            if steps:
                sim.step(steps)
            if viewer is not None:
                with viewer.lock():
                    viewer.opt.flags[:] = vis_flags
                    draw_targets(viewer, sim)
                if hud is not None:
                    hud.update(viewer, hud_state(teleop, '仿真'), now)
                viewer.sync()
            status.show(teleop.status_line())
            time.sleep(max(0., period - (time.monotonic() - now)))
    status.newline()
    print('仿真结束。')
    return 0


class ReadySequencer:
    """Hardware '0': bounded recovery into the working interval, then ready.

    Power-on zero can leave a joint a few degrees outside its soft limit (left
    J4 sags below +2 deg), where the backend correctly rejects 'ready'. This
    runs the same monotone-inward recovery as the probes first, non-blocking,
    so Space (hold) still cancels it at any time.
    """
    def __init__(self, backend, teleop):
        self.backend, self.teleop = backend, teleop
        self.pending_ready = False

    def filter(self, packets):
        out = []
        for p in packets:
            action = p.get('action')
            if action == 'hold':
                self.pending_ready = False
            ramped = time.monotonic() - (self.backend.enable_time or 0.) >= self.backend.config['ramp_s']
            if action == 'ready' and self.backend.enabled and self.backend.transition is None and ramped:
                from ..probe_approach import start_recovery
                try:
                    moves = start_recovery(self.backend)
                except ValueError as exc:
                    self.teleop.message = '未执行：' + str(exc)
                    self.teleop.pending_request = None
                    continue
                if moves:
                    self.pending_ready = True
                    self.teleop.pending_request = None
                    self.teleop.message = ('关节在软限位外：先慢速回到工作区间（'
                                           + '、'.join(f'{"左" if s == "left" else "右"}J{j}' for s, j in moves)
                                           + '），随后自动去准备姿态…')
                    continue
            out.append(p)
        return out

    def follow_up(self):
        """After a finished recovery, the ready request to send next cycle."""
        b = self.backend
        if not self.pending_ready or b.transition is not None:
            return []
        self.pending_ready = False
        if b.motion_inhibit or b.sim.mode != 'hold' or not b.enabled:
            return []
        return [self.teleop._action('ready')]


def run_hardware(args):
    from serial.tools import list_ports
    from ..bus import OpenArmBus
    from ..drag_session import GravityDragSession
    from ..identification import settings
    from ..keyboard_hud import hud_state
    from ..mirror_process import start_mirror
    from ..ports import resolve_dual_ports
    from ..vr_hardware import validate_config
    from ..vr_tracking_profile import load_tracking_profile, tracking_backend
    c = validate_config(json.loads((config_dir() / 'vr_hardware.json').read_text()))
    tracking = None
    if args.tracking != 'default':
        c, tracking = load_tracking_profile(c, config_dir() / TRACKING_FILES[args.tracking])
    configs = {s: settings(config_dir() / f'gravity_drag_{s}.json') for s in SIDES}
    ports = resolve_dual_ports(json.loads((config_dir() / 'dual_arm_ports.json').read_text()),
                               list(list_ports.comports()))
    path = logs_dir() / 'keyboard_teleop' / f'{datetime.now():%Y%m%d_%H%M%S_%f}_dual.jsonl'
    path.parent.mkdir(parents=True, exist_ok=True)
    attempted = False
    exit_code = 0
    status = StatusLine()
    with path.open('x') as out, ExitStack() as stack:
        def log(row):
            out.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            out.flush()
        log({'kind': 'meta', 'backend': 'hardware', 'input_source': 'keyboard', 'ports': ports,
             'config': c, 'tracking_profile': tracking, 'arm_config': configs,
             'keymap': {k: list(v) for k, v in KEYMAP.items()}})
        poll = tracking['status_poll_interval_s'] if tracking else .002
        sessions = {s: GravityDragSession(stack.enter_context(OpenArmBus(
            ports[s]['device'], timeout=.08, retries=2, status_poll_interval_s=poll)), configs[s]) for s in SIDES}
        kinematics = make_keyboard_sim(start_at_zero=False)
        kinematics.config['input_source'] = 'keyboard'
        backend = tracking_backend(sessions, kinematics, c, log, tracking)
        backend.gravity_fallback = True  # position-guard trips: hold in place, stay enabled
        backend.preflight()
        teleop = KeyboardTeleop(backend.sim, last_action=lambda: backend.last_action)
        teleop.message = '本地授权后在当前位置保持。渐入完成后按 0 回准备姿态。'
        last_hud = None

        def log_hud():
            nonlocal last_hud
            state = hud_state(teleop, '真机')
            if state != last_hud:
                log({'kind': 'keyboard_hud', 'monotonic_s': time.monotonic(), 'state': state})
                last_hud = state
        log_hud()  # before the mirror opens, so it starts with the keyboard panel
        mirror = start_mirror(backend, None, path, stack, args.no_mirror)
        label = {'default': '默认保守档', 'smooth': '空载顺滑跟踪档（10/28 真机验证）',
                 'responsive': '快速响应候选档（仅仿真筛选，须现场空载验证）'}[args.tracking]
        print(f'真机双臂键盘遥操作；控制参数：{label}，{c["requested_hz"]:g}Hz。日志：{path}')
        if mirror:
            print('同步窗口：灰色模型=真机编码器实测姿态，青色骨架=已下发目标；左上角=键盘操作说明。')
        print(KEY_CARD)
        sequencer = ReadySequencer(backend, teleop)
        try:
            if not args.authorized:
                print('请托稳双臂。一次回车授权：3秒未使能倒计时后在当前位置渐入保持，不会自动运动。其他文字取消。',
                      flush=True)
                if input().strip():
                    return 1
            for n in (3, 2, 1):
                print(f'{n}…仍未使能', flush=True)
                time.sleep(1)
            backend.authorize()
            attempted = True
            if not backend.enable(time.monotonic()):
                print('使能已取消，双臂失能。')
                return 1
            teleop.message = f'已接管当前位置，{c["ramp_s"]:g}秒渐入；完成后按 0 回准备姿态。'
            print(teleop.message + '空格随时保持；Esc 退出并失能。按键请在本终端输入。', flush=True)
            period = 1 / c['requested_hz']
            with TerminalKeys() as keys:
                while True:
                    tick = time.monotonic()
                    packets, quit_ = collect(keys, teleop, tick)
                    if quit_:
                        break
                    packets = sequencer.filter(packets) + sequencer.follow_up()
                    backend.cycle([(p, tick) for p in packets], now=tick)
                    if backend.fault:
                        status.newline()
                        print(f'故障已锁定并失能：{backend.fault}')
                        exit_code = 2
                        break
                    if not backend.enabled:
                        status.newline()
                        print('双臂已失能。')
                        break
                    log_hud()
                    if mirror:
                        mirror.check()
                    status.show(teleop.status_line())
                    time.sleep(max(0., period - (time.monotonic() - tick)))
        except KeyboardInterrupt:
            pass
        finally:
            status.newline()
            if attempted or backend.enabled:
                backend.disable('local keyboard exit')
            log({'kind': 'end', 'enable_attempted': attempted, 'disabled_confirmed': backend.disable_confirmed,
                 'fault': backend.fault, 'reanchors': teleop.reanchors})
            if attempted and not backend.disable_confirmed:
                raise RuntimeError('未确认双臂失能，请承托并按硬件停止流程处理')
        print(f'退出；双臂失能确认={backend.disable_confirmed}；日志：{path}')
    return exit_code


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--hardware', action='store_true', help='连接真机双臂（默认仅仿真）')
    p.add_argument('--tracking', choices=('default', 'smooth', 'responsive'), default='smooth',
                   help='真机控制参数档：smooth=10/28 空载验证档（默认）；responsive=仅仿真筛选的快速候选')
    p.add_argument('--authorized', action='store_true', help='用户已明确授权免回车；保留3秒倒计时')
    p.add_argument('--from-zero', action='store_true', help='仿真从零位、保持状态开始，演练真机上电流程')
    p.add_argument('--no-viewer', action='store_true', help='仿真不开窗口，仅状态行')
    p.add_argument('--no-mirror', action='store_true', help='真机不开只读同步窗口')
    args = p.parse_args()
    return run_hardware(args) if args.hardware else run_sim(args)


def cli_main():
    from ..terminal_log import run_logged
    raise SystemExit(run_logged(main))


if __name__ == '__main__':
    cli_main()
