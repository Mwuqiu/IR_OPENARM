"""Bounded acquisition using the existing Controller lifecycle and safety layer.

First-stage empirical gravity/friction assessment, not full inertial identification.
The collector never applies fitted coefficients. All records use joint coordinates.
"""
import hashlib
import json
import math
from pathlib import Path
import threading
import time

import numpy as np

from .controller import Controller
from .gravity import GravityModel
from .paths import config_dir, repo_root, sim_dir
from .safety import ArmState
from .vendor.damiao.DM_CAN import DM_variable

IDS = tuple(range(1, 8))


class PosePreparationError(RuntimeError):
    """Pose/velocity rejection; frame retains evidence before cleanup changes it."""
    def __init__(self, message, frame=None):
        super().__init__(message)
        self.frame = frame


def settings(path=None):
    c = json.loads(Path(path or (config_dir() / 'identification.json')).read_text())
    if c['side'] not in ('left', 'right'):
        raise ValueError('side must be left/right')
    passive = c.get('passive_joints', [])
    if (not isinstance(passive, list) or any(type(i) is not int or i not in IDS for i in passive)
            or len(set(passive)) != len(passive)):
        raise ValueError('passive_joints must contain distinct joint ids 1..7')
    for name, upper in (('kp', 150), ('kd', 10), ('torque_limit_nm', 40)):
        values = np.asarray(c[name], dtype=float)
        allow_zero = name == 'kp' and c.get('control_mode') == 'gravity_drag'
        if values.shape != (7,) or not np.isfinite(values).all() or np.any(values < 0 if allow_zero else values <= 0) or np.any(values > upper):
            raise ValueError(f'invalid {name}')
    if c.get('control_mode') == 'gravity_drag' and any(c['kp']):
        raise ValueError('gravity_drag requires kp=0 on every joint')
    for name in ('velocity_limit_rad_s', 'tracking_limit_deg', 'limit_margin_deg',
                 'max_feedback_age_s', 'max_cycle_s', 'requested_hz', 'ramp_s',
                 'settle_s', 'record_s', 'sweep_amplitude_deg', 'sweep_period_s', 'sweep_cycles'):
        if not isinstance(c[name], (int, float)) or not math.isfinite(c[name]) or c[name] <= 0:
            raise ValueError(f'invalid {name}')
    if not 0 < c['gravity_scale'] <= 1.2 or c['record_s'] > 30 or c['sweep_cycles'] not in (1, 2, 3):
        raise ValueError('scale/duration/cycles outside acquisition bounds')
    if 'gravity_scales' in c:
        scales = np.asarray(c['gravity_scales'], dtype=float)
        if scales.shape != (7,) or not np.isfinite(scales).all() or np.any(scales <= 0) or np.any(scales > 1.2):
            raise ValueError('gravity_scales must contain seven values in (0, 1.2]')
    if c['requested_hz'] > 100 or c['max_cycle_s'] > .3 or c['max_feedback_age_s'] > .3:
        raise ValueError('rate/feedback timeout outside acquisition bounds')
    if c['sweep_amplitude_deg'] > 5 or c['sweep_period_s'] < 8:
        raise ValueError('sweep amplitude <=5 deg, period >=8s')
    return c


def fingerprint(paths):
    root = repo_root()
    result = {}
    for p in paths:
        p = Path(p)
        if not p.exists():
            continue
        try:
            key = str(p.relative_to(root)) if root else str(p.resolve())
        except ValueError:
            key = str(p.resolve())
        result[key] = hashlib.sha256(p.read_bytes()).hexdigest()
    return result


def _default_log(message):
    print(message, flush=True)


def _default_confirm(prompt):
    """stdin 确认：回车继续，输入任意文字或 Ctrl+C/EOF 取消。"""
    _default_log(prompt)
    try:
        return not input().strip()
    except (EOFError, KeyboardInterrupt):
        return False


def _default_stop_watcher(stop, support_ready, release_confirmed):
    """stdin 停止监听：首次回车=停止，承托就绪后回车=确认释放。"""
    try:
        input()
    except EOFError:
        stop.set()
        return
    if support_ready.is_set():
        release_confirmed.set()
    else:
        stop.set()


class IdentificationSession(Controller):
    def __init__(self, bus, config, confirm=None, log=None):
        self.config = config
        # 交互回调注入：CLI 传 stdin 实现，ROS/自动化传自定义实现。
        self.confirm = confirm or _default_confirm
        self.log = log or _default_log
        super().__init__(bus, kp=dict(zip(IDS, config['kp'])), kd=dict(zip(IDS, config['kd'])))
        passive = config.get('passive_joints', [])
        if (not isinstance(passive, (list, tuple, set))
                or any(type(i) is not int or i not in IDS for i in passive)
                or len(set(passive)) != len(passive)):
            raise ValueError('passive_joints must contain joint ids 1..7')
        self.passive_joints = frozenset(passive)
        self.passive_event = None
        self._passive_events = set()
        self._passive_cache = {}
        dual_xml = (sim_dir() or config_dir()) / 'openarm_v2_dual.xml' if (sim_dir() or config_dir()) else None
        self.gravity = GravityModel(model_path=dual_xml, scale=1.,
                                    side=config['side'], joint_prefix=f'openarm_{config["side"]}_')
        if not self.gravity.available:
            raise RuntimeError(f'gravity model unavailable: {getattr(self.gravity, "_reason", "unknown")}')
        # JointModel's legacy reference table is right-side only. Preserve measured
        # limits and calibration, intersect against the actual selected-side MJCF.
        reference = json.loads((config_dir() / 'openarm_v2_reference.json').read_text())
        # Legacy files contain left-arm measurements. Never apply them to right.
        self.mapping_paths = ([config_dir() / 'joint_ranges.json', config_dir() / 'joint_calibration.json']
                              if config['side'] == 'left' else
                              [config_dir() / 'joint_ranges_right.json', config_dir() / 'joint_calibration_right.json'])
        measured_path, calibration_path = self.mapping_paths
        measured = json.loads(measured_path.read_text()).get('joints', {}) if measured_path.exists() else {}
        calib = json.loads(calibration_path.read_text()).get('joints', {}) if calibration_path.exists() else {}
        for i in IDS:
            spec = self.model[i]
            jid = self.gravity.model.joint(f'openarm_{config["side"]}_joint{i}').id
            lo, hi = map(float, self.gravity.model.jnt_range[jid])
            # Do not reuse limits already intersected with the opposite arm.
            m, cal = measured.get(str(i), {}), calib.get(str(i), {})
            direction = cal.get('direction', 1)
            offset = float(cal.get('offset_rad', 0.))
            if direction not in (-1, 1) or not math.isfinite(offset):
                raise ValueError(f'J{i}: invalid selected-side calibration')
            spec.direction, spec.offset_rad = direction, offset
            # Operator-taught ranges are authoritative (they ARE the measured
            # physical travel on this rig); the model range only fills gaps.
            # Calibration may still narrow, never widen beyond measurement.
            spec.lower_rad = m.get('min_rad', lo)
            spec.upper_rad = m.get('max_rad', hi)
            spec.lower_rad = max(spec.lower_rad, cal.get('lower_rad', spec.lower_rad))
            spec.upper_rad = min(spec.upper_rad, cal.get('upper_rad', spec.upper_rad))
            if spec.lower_rad >= spec.upper_rad:
                raise ValueError(f'J{i}: empty selected-side limit intersection')
        self.safety.limit_margin_rad = math.radians(config['limit_margin_deg'])
        self.safety.max_tracking_error_rad = math.radians(config['tracking_limit_deg'])
        self.ranges = {i: (self.model[i].lower_rad, self.model[i].upper_rad) for i in IDS}
        for i in IDS:
            effort = reference['joints'][f'joint{i}']['effort_nm']
            if config['torque_limit_nm'][i-1] > effort:
                raise ValueError(f'J{i}: acquisition torque limit exceeds model effort')

    def _passive_notice(self, kind, i, **extra):
        key = (kind, i, extra.get('state_code') if kind == 'passive_joint_state' else None)
        if key in self._passive_events:
            return
        self._passive_events.add(key)
        if self.passive_event is not None:
            self.passive_event(kind, side=self.config['side'], joint=i, **extra)
        else:
            self.log(f'{self.config["side"]} J{i} passive {kind}: {extra}')

    def preflight(self, enforce_pose=True):
        for i in IDS:
            found = self.bus.inspect(i)
            if i not in self.bus.known or not found.get('connected'):
                raise RuntimeError(f'J{i}: inspect failed: {found}')
            self.bus.verify_model_limits(i)
            mode = self.bus.read_param(i, DM_variable.CTRL_MODE)
            if mode is None or int(mode) != 1:
                raise RuntimeError(f'J{i}: requires MIT mode; current={mode}; no mode writes performed')
        state = self.read_frame(expected_state=0)
        if enforce_pose:
            self.check_pose(state)
        return state

    def check_pose(self, state):
        for i, row in state.items():
            if i in self.passive_joints:
                continue
            try:
                self.model[i].check(row['q_rad'], self.safety.limit_margin_rad)
            except ValueError as exc:
                raise PosePreparationError(str(exc), frame=state) from exc

    def pose_diagnostics(self, state):
        result = {}
        for i, row in state.items():
            spec = self.model[i]
            if i in self.passive_joints:
                result[str(i)] = {'status':'passive', 'motor_deg':math.degrees(row['angle_rad']),
                                  'joint_deg':math.degrees(row['q_rad']),
                                  'limits_deg':[math.degrees(spec.lower_rad),math.degrees(spec.upper_rad)],
                                  'motion_allowed_deg':[math.degrees(spec.lower_rad+self.safety.limit_margin_rad),
                                                        math.degrees(spec.upper_rad-self.safety.limit_margin_rad)]}
                continue
            status = ('outside_limits' if not spec.within_limits(row['q_rad']) else
                      'inside_margin' if not spec.within_limits(row['q_rad'], self.safety.limit_margin_rad) else 'ok')
            result[str(i)] = {'status':status, 'motor_deg':math.degrees(row['angle_rad']),
                              'joint_deg':math.degrees(row['q_rad']),
                              'limits_deg':[math.degrees(spec.lower_rad),math.degrees(spec.upper_rad)],
                              'motion_allowed_deg':[math.degrees(spec.lower_rad+self.safety.limit_margin_rad),
                                                    math.degrees(spec.upper_rad-self.safety.limit_margin_rad)]}
        return result

    def read_frame(self, expected_state, check_velocity=True):
        result = {}
        for i in IDS:
            begin = time.monotonic()
            st = self.bus.status(i, timeout=.025)
            end = time.monotonic()
            if st is None:
                if i in self.passive_joints and expected_state == 1 and i in self._passive_cache:
                    row = dict(self._passive_cache[i], carried=True, passive_feedback_stale=True)
                    result[i] = row
                    self._passive_notice('passive_feedback_stale', i)
                    continue
                raise RuntimeError(f'J{i}: no fresh feedback; refusing further commands')
            if i not in self.passive_joints and st['state_code'] != expected_state:
                raise RuntimeError(f'J{i}: state={st["state_code"]}, expected={expected_state}')
            if i in self.passive_joints and st['state_code'] != 0:
                self._passive_notice('passive_joint_state', i, state_code=st['state_code'])
            values = [st['angle_rad'], st.get('velocity_rad_s'), st.get('torque_feedback_nm'), st.get('feedback_monotonic_s')]
            if any(v is None or not math.isfinite(v) for v in values):
                raise RuntimeError(f'J{i}: invalid feedback')
            spec = self.model[i]
            result[i] = dict(q_rad=spec.motor_to_joint(st['angle_rad']),
                             dq_rad_s=spec.direction * st['velocity_rad_s'],
                             torque_feedback_nm=spec.direction * st['torque_feedback_nm'],
                             feedback_monotonic_s=st['feedback_monotonic_s'],
                             query_s=end-begin, temperature_c=st.get('temperature_c'),
                             state_code=st['state_code'], angle_rad=st['angle_rad'])
        now = time.monotonic()
        for i, row in result.items():
            row['feedback_age_s'] = now - row['feedback_monotonic_s']
            if row.get('passive_feedback_stale'):
                continue
            if row['feedback_age_s'] > self.config['max_feedback_age_s']:
                if i in self.passive_joints and expected_state == 1 and i in self._passive_cache:
                    row['passive_feedback_stale'] = True
                    self._passive_notice('passive_feedback_stale', i, age_s=row['feedback_age_s'])
                    continue
                raise RuntimeError(f'J{i}: feedback age exceeded')
            if check_velocity and abs(row['dq_rad_s']) > self.config['velocity_limit_rad_s']:
                if i in self.passive_joints:
                    continue
                raise PosePreparationError(f'J{i}: actual velocity exceeded ({row["dq_rad_s"]:+.3f} rad/s; limit {self.config["velocity_limit_rad_s"]:.3f})', frame=result)
            if i in self.passive_joints:
                self._passive_cache[i] = dict(row)
        return result

    def command_frame(self, frame, targets, velocities, scale):
        if self.state != ArmState.ENABLED:
            raise RuntimeError('controller is not enabled')
        now = time.monotonic()
        g = self.gravity.torque({i: frame[i]['q_rad'] for i in IDS})
        pending, rows = [], {}
        # Validate every joint before sending any command in this frame.
        for i in IDS:
            row, spec = frame[i], self.model[i]
            if i in self.passive_joints:
                values = [row.get('q_rad'), row.get('angle_rad'), row.get('dq_rad_s'), row.get('torque_feedback_nm'), row.get('feedback_monotonic_s')]
                if any(v is None or not math.isfinite(v) for v in values):
                    raise RuntimeError(f'J{i}: invalid passive feedback')
                pending.append((i, 0., 0., float(row['angle_rad']), 0., 0.))
                rows[str(i)] = {**row, 'target_rad':row['q_rad'], 'target_velocity_rad_s':0.,
                                'kp':0., 'kd':0., 'gravity_model_nm':g[i], 'pd_nm':0.,
                                'feedforward_nm':0., 'command_estimate_nm':0., 'passive':True,
                                'motor_position_field_rad':row['angle_rad']}
                continue
            if now-row['feedback_monotonic_s'] > self.config['max_feedback_age_s']:
                raise RuntimeError(f'J{i}: feedback became stale before command')
            spec.check(row['q_rad'], self.safety.limit_margin_rad)
            reason = self.safety.check_feedback(i, row, targets[i])
            if reason:
                raise RuntimeError(f'J{i}: {reason.value}')
            qm = self.safety.validate_command(i, targets[i])
            pd = self.kp[i]*(targets[i]-row['q_rad']) + self.kd[i]*(velocities[i]-row['dq_rad_s'])
            joint_scale = self.config.get('gravity_scales', [self.config['gravity_scale']]*7)[i-1]
            ff = (scale/self.config['gravity_scale'])*joint_scale*g[i]
            total = pd+ff
            cap = self.config['torque_limit_nm'][i-1]
            # Bound the predicted torque at this feedback point; the motor's
            # internal PD may change between packets. This is not a hardware torque cap.
            if abs(total) > cap or abs(ff) > cap:
                raise RuntimeError(f'J{i}: predicted torque/ff exceeds {cap}Nm; abort, no silent clipping')
            pending.append((i, self.kp[i], self.kd[i], qm, velocities[i]/spec.direction, ff/spec.direction))
            rows[str(i)] = {**row, 'target_rad': targets[i], 'target_velocity_rad_s': velocities[i],
                            'kp': self.kp[i], 'kd': self.kd[i],
                            'gravity_model_nm': g[i], 'pd_nm': pd, 'feedforward_nm': ff,
                            'command_estimate_nm': total}
        for i, kp, kd, qm, dq, tau in pending:
            self.bus.control_mit(i, kp, kd, qm, dq=dq, tau=tau)
        return rows


def sweep(t, amplitude_rad, period_s):
    """One-sided cosine round trip: starts/ends at captured pose with zero speed."""
    w = 2*math.pi/period_s
    return .5*amplitude_rad*(1-math.cos(w*t)), .5*amplitude_rad*w*math.sin(w*t)


def collect(session, path, mode, label, split, load_note, axis=4, stop=None, program=None,
            confirm=None, log=None, stop_watcher=None):
    """采集主流程；交互全部经回调注入（默认保持 stdin/print 行为）。

    confirm(prompt)->bool：使能前人工确认；log(str)：进度提示；
    stop_watcher(stop, support_ready, release_confirmed)：在守护线程中运行的停止监听。
    ROS/自动化场景传入自定义实现（无 stdin）。
    """
    c = session.config
    confirm = confirm or session.confirm
    log = log or session.log
    stop_watcher = stop_watcher or _default_stop_watcher
    stop = stop or threading.Event()
    pre = session.preflight()
    start = {i: pre[i]['q_rad'] for i in IDS}
    if mode == 'sweep':
        session.model[axis].check(start[axis]+math.radians(c['sweep_amplitude_deg']), session.safety.limit_margin_rad)
    # No enable operation before the caller's explicit confirmation.
    stamp = time.time()
    meta = {'schema': 1, 'kind': 'meta', 'timestamp': stamp, 'mode': mode,
            'label': label, 'split': split, 'load_note': load_note, 'side': c['side'], 'config': c,
            'axis': axis if mode == 'sweep' else None, 'start_rad': start,
            'torque_source': 'driver current-based estimate; not output torque sensor',
            'temperature_source': 'not decoded by vendored driver; null, monitor externally',
            'files': fingerprint([config_dir() / 'robot.json', *session.mapping_paths,
                                  *(([sim_dir() / 'openarm_v2_dual.xml',
                                      sim_dir() / 'assets/openarm_v2/manifest.json']) if sim_dir() else [])]),
            'joint_mapping': {str(i): {'direction': session.model[i].direction, 'offset_rad': session.model[i].offset_rad,
                                      'limits': session.ranges[i]} for i in IDS}}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    attempted, error, disabled, samples = False, None, False, 0
    disable_errors = []
    disable_warnings = []
    disabled_feedback = None
    original_error = None
    fault_frame = None
    frame = None
    meta_written = False
    with path.open('x') as out:
        try:
            log(f'本次 {mode}，重力比例 {c["gravity_scale"]}；负载：{load_note}；姿态：{label}。')
            if 'gravity_scales' in c:
                log(f'逐轴重力比例 J1–J7：{c["gravity_scales"]}（覆盖统一比例，渐入生效）')
            if mode == 'drag':
                log('拖动补偿：Kp=0，仅重力+阻尼，不锁定起始姿态。请持续承托至record阶段，再慢速拖动；补偿未标定，松手不保证悬停。')
                log('回车/Ctrl+C或保护触发会失能；请保留防坠支撑，结束先承托再回车。')
            else:
                log('请承托手臂；退出将失能。稳定后才撤承托，记录阶段不可有人手/支撑接触；不稳立即回车停止。')
            if not confirm(f'本次将使能{"左臂" if c["side"] == "left" else "右臂"}。承托好手臂，按回车确认；Ctrl+C 或输入其他文字取消：'):
                raise RuntimeError('cancelled before enabling')
            log('确认已收到；仍未使能。请重新托稳，倒计时结束后'+('进入重力+阻尼模式，不锁位置。' if mode == 'drag' else '采集当前位置作为保持目标。'))
            for remaining in (3, 2, 1):
                if stop.is_set():
                    raise RuntimeError('operator stop before enabling')
                log(f'{remaining}…')
                time.sleep(1.)
            if stop.is_set():
                raise RuntimeError('operator stop before enabling')
            # Human input may require releasing/repositioning a supporting hand.
            # Capture the target only now; never command the pre-confirmation pose.
            check = session.read_frame(expected_state=0)
            start = {i: check[i]['q_rad'] for i in IDS}
            session.check_pose(check)
            if program is not None:
                program.prepare(session, start)
                meta['program'] = program.description()
            if mode == 'sweep':
                session.model[axis].check(start[axis]+math.radians(c['sweep_amplitude_deg']), session.safety.limit_margin_rad)
            meta['preconfirmation_rad'] = meta['start_rad']
            meta['start_rad'] = start
            meta['capture_timestamp'] = time.time()
            meta['target_captured_after_confirmation'] = True
            out.write(json.dumps(meta, ensure_ascii=False)+'\n'); out.flush()
            meta_written = True
            attempted = True  # cleanup includes partial-enable failures
            session.enable()
            support_ready = threading.Event()
            release_confirmed = threading.Event()
            threading.Thread(target=stop_watcher, args=(stop, support_ready, release_confirmed), daemon=True).start()
            t0 = last = time.monotonic()
            startup = c['ramp_s']+c['settle_s']
            record = (program.duration_s if program is not None else
                      c['record_s'] if mode in ('hold', 'drag') else c['sweep_period_s']*c['sweep_cycles'])
            previous_phase = None
            while not stop.is_set() and not release_confirmed.is_set():
                tick = time.monotonic(); elapsed = tick-t0
                if tick-last > c['max_cycle_s']:
                    raise RuntimeError('control-cycle deadline missed')
                last = tick
                frame = None
                frame = session.read_frame(expected_state=1)
                if time.monotonic()-tick > c['max_cycle_s']:
                    raise RuntimeError('feedback cycle took too long')
                phase = ('ramp' if elapsed < c['ramp_s'] else
                         'settle' if elapsed < startup else
                         'record' if elapsed < startup+record else 'await_support')
                if phase != previous_phase:
                    if phase == 'await_support':
                        support_ready.set()
                        log(('拖动观察结束，仍为重力+阻尼，不锁位置。' if mode == 'drag' else '采集完成，继续使能保持。')+'请先可靠承托手臂，再按回车确认失能；不要离开。故障仍会立即失能。')
                    else:
                        log(f'阶段：{phase}'+(('；渐入已完成，可以慢速手动拖动。' if mode == 'drag' else '；开始记录，保持无人接触。') if phase=='record' else '；观察稳定性，不稳按回车。'))
                    previous_phase = phase
                scale = c['gravity_scale'] * .5*(1-math.cos(math.pi*min(1.,elapsed/c['ramp_s'])))
                target, velocity = dict(start), dict.fromkeys(IDS, 0.)
                if mode == 'sweep' and phase == 'record':
                    offset, speed = sweep(elapsed-startup, math.radians(c['sweep_amplitude_deg']), c['sweep_period_s'])
                    target[axis] += offset; velocity[axis] = speed
                if program is not None and phase in ('record', 'await_support'):
                    target, velocity = program.step(session, frame, start, elapsed-startup)
                rows = session.command_frame(frame, target, velocity, scale)
                if program is not None:
                    program.observe(elapsed-startup, phase, rows)
                out.write(json.dumps({'kind':'sample', 't_s':elapsed, 'phase':phase,
                                      'cycle_s': time.monotonic()-tick, 'joints':rows})+'\n')
                out.flush(); samples += 1
                time.sleep(max(0., 1/c['requested_hz']-(time.monotonic()-tick)))
            if stop.is_set():
                raise RuntimeError('operator stop; excluded from fit')
        except BaseException as exc:
            original_error = exc
            fault_frame = getattr(exc, 'frame', None) or frame
            error = f'{type(exc).__name__}: {exc}'
        finally:
            if not meta_written:
                meta['target_captured_after_confirmation'] = False
                out.write(json.dumps(meta, ensure_ascii=False)+'\n'); out.flush()
            if attempted:
                for i in IDS:
                    try:
                        session.bus.disable(i)
                    except Exception as exc:
                        disable_errors.append(f'J{i}: {type(exc).__name__}: {exc}')
                try:
                    disabled_feedback = session.read_frame(expected_state=0, check_velocity=False)
                    disabled = True
                    for i, row in disabled_feedback.items():
                        if abs(row['dq_rad_s']) > c['velocity_limit_rad_s']:
                            warning = f'J{i} 已确认失能，但仍有运动：{row["dq_rad_s"]:.3f} rad/s，请可靠承托。'
                            disable_warnings.append(warning)
                            log(warning)
                except Exception as exc:
                    disabled = False
                    disable_errors.append(f'失能回读：{type(exc).__name__}: {exc}')
            else:
                disabled = True
            out.write(json.dumps({'kind':'end', 'complete':error is None and disabled,
                                  'error':error, 'fault_frame':fault_frame, 'disabled_confirmed':disabled,
                                  'disable_errors':disable_errors, 'disable_warnings':disable_warnings,
                                  'disabled_feedback':disabled_feedback,
                                  'samples':samples}, ensure_ascii=False)+'\n')
    if not disabled:
        raise RuntimeError(f'未确认全臂失能，立即承托并按硬件停止流程处理！详情：{disable_errors}；日志 {path}')
    if error:
        if not attempted and isinstance(original_error, PosePreparationError):
            raise original_error
        raise RuntimeError(f'{error}; partial log saved: {path}')
    return path
