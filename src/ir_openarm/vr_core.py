"""Quest -> relative TCP -> 7-DoF DLS IK -> limited targets -> MIT-like physics.

Simulation only. No serial/CAN, hardware configuration or motor imports.
"""
import json
import math
from collections import deque
from pathlib import Path

import mujoco
import numpy as np

from .paths import sim_dir as _sim_dir

SIM_DIR = _sim_dir() or Path(__file__).resolve().parent  # repo sim/; package dir fallback


def rotation_vector(matrix):
    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, np.asarray(matrix).ravel())
    if quat[0] < 0:
        quat = -quat
    norm = np.linalg.norm(quat[1:])
    return quat[1:] * (2 * math.atan2(norm, quat[0]) / norm) if norm > 1e-9 else 2 * quat[1:]


def rotation_step(vector, angle):
    norm = np.linalg.norm(vector)
    quat, matrix = np.empty(4), np.empty(9)
    axis = vector/norm if norm > 1e-9 else np.array([1., 0., 0.])
    mujoco.mju_axisAngle2Quat(quat, axis, angle)
    mujoco.mju_quat2Mat(matrix, quat)
    return matrix.reshape(3, 3)


def pose(packet):
    """Browser position xyz, quaternion xyzw; reject corrupt or missing poses."""
    if not isinstance(packet, dict):
        raise ValueError('pose must be an object')
    if packet.get('tracking_valid') is False or packet.get('emulated_position') is True:
        raise ValueError('pose is not actively tracked')
    p = np.asarray(packet['position'], dtype=float)
    q = np.asarray(packet['quaternion'], dtype=float)
    if p.shape != (3,) or q.shape != (4,) or not np.isfinite(p).all() or not np.isfinite(q).all():
        raise ValueError('invalid pose')
    norm = np.linalg.norm(q)
    if norm < 0.5 or norm > 1.5 or np.linalg.norm(p) > 100:
        raise ValueError('invalid quaternion/position')
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, np.roll(q / norm, 1))
    return p, matrix.reshape(3, 3)


class DualArmVR:
    def __init__(self, config_path=SIM_DIR / 'vr_config.json', task=None, start_at_zero=False, config_overrides=None):
        config_path = Path(config_path)
        self.config = json.loads(config_path.read_text())
        if config_overrides is not None:
            self.config.update(config_overrides)
        self.fixed_basis = None
        if self.config.get('reference_mode', 'head_yaw') == 'fixed':
            basis = np.asarray(self.config['reference_basis'], dtype=float)
            if (basis.shape != (3, 3) or not np.isfinite(basis).all()
                or not np.allclose(basis @ basis.T, np.eye(3), atol=1e-6)
                or not np.isclose(np.linalg.det(basis), 1., atol=1e-6)):
                raise ValueError('reference_basis must be a proper rotation')
            self.fixed_basis = basis
        elif self.config.get('reference_mode', 'head_yaw') not in ('head_yaw', 'calibrated'):
            raise ValueError('unknown reference mode')
        self.heading_calibration = None
        if self.config.get('reference_mode') == 'calibrated':
            from .heading_calibration import HeadingCalibration
            self.heading_calibration = HeadingCalibration(self.config.get('calibration_method', 'motion'))
        self.task_name = task or self.config.get('task', 'teleop')
        if self.task_name not in ('teleop', 'pick-place'):
            raise ValueError('task must be teleop or pick-place')
        if task is not None:
            self.config['model'] = {'teleop': 'openarm_v2_teleop.xml', 'pick-place': 'openarm_v2_dual.xml'}[task]
        self.model_path = config_path.parent / self.config['model']
        self.model = mujoco.MjModel.from_xml_path(str(self.model_path))
        self.model.opt.timestep = 1 / self.config['physics_hz']
        self.data = mujoco.MjData(self.model)
        self.ik = mujoco.MjData(self.model)
        self.gravity = mujoco.MjData(self.model)
        self.jac_position = np.zeros((3, self.model.nv))
        self.jac_rotation = np.zeros((3, self.model.nv))
        self.arms = {}
        self.session = None
        self.basis = None
        self.input_sequence = None
        self.input_sample_time = None
        self.reference_epoch = None
        self.dropped_input = 0
        for side in ('left', 'right'):
            names = [f'openarm_{side}_joint{i}' for i in range(1, 8)]
            jids = np.array([self.model.joint(n).id for n in names])
            q = self.model.jnt_qposadr[jids]
            dof = self.model.jnt_dofadr[jids]
            act = np.array([self.model.actuator(n + '_mot').id for n in names])
            fingers = [self.model.joint(f'openarm_{side}_finger_joint{i}').id for i in (1, 2)]
            fqa = self.model.jnt_qposadr[fingers]
            fdof = self.model.jnt_dofadr[fingers]
            fact = [self.model.actuator(f'openarm_{side}_finger_joint{i}_mot').id for i in (1, 2)]
            limits = self.model.jnt_range[jids].copy()
            home = np.array(self.config[f'home_{side}_rad'])
            initial = np.zeros(7) if start_at_zero else home.copy()
            self.data.qpos[q] = initial
            self.arms[side] = dict(q=q, dof=dof, act=act, limits=limits, home=home,
                                   tcp=self.model.body(f'openarm_{side}_ee_base_link').id,
                                   fqa=fqa, fdof=fdof, fact=fact, fingers=fingers,
                                   command=initial.copy(), velocity=np.zeros(7),
                                   origin=None, released=False, engaged=False, grip_target=0.0,
                                   target=None, error_m=0.0, error_rad=0.0)
            self.arms[side]['ik_seed'] = initial.copy()
            tool = self.config.get('tcp_frames', {}).get(side, {})
            position = tool.get('position_m')
            if position is None:
                # Default control point = model pinch centre between the two
                # fingers (site task_<side>_grasp, child of ee_base_link), not
                # the flange. An explicit position_m (e.g. installed by the
                # TCP pivot calibration) always takes precedence.
                sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, f'task_{side}_grasp')
                position = (self.model.site_pos[sid].tolist()
                            if sid >= 0 and self.model.site_bodyid[sid] == self.arms[side]['tcp'] else [0, 0, 0])
            offset, orientation = pose({'position': position,
                                       'quaternion': tool.get('quaternion_xyzw', [0, 0, 0, 1])})
            if np.linalg.norm(offset) > .5:
                raise ValueError('TCP offset exceeds 0.5m')
            self.arms[side].update(tcp_offset=offset, tcp_rotation=orientation,
                                   tcp_calibrated=tool.get('calibrated') is True,
                                   intent_target=None, ik_target=None, diagnostics={})
            self.arms[side].update(tracking_pause=None, motion_block=None,
                                  trigger_input_valid=False, trigger_value=0.)
        mujoco.mj_forward(self.model, self.data)
        self.last_receive = -math.inf
        from .pick_place import PickPlaceTask
        self.task = PickPlaceTask(self) if mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, 'task_cube') >= 0 else None
        self.startup = None
        self.mode = 'hold' if self.heading_calibration is not None else 'vr'
        self.last_action = None
        self.action_history = deque(maxlen=64)
        if start_at_zero:
            if self.task is not None:
                raise ValueError('zero startup belongs to the empty teleop scene; table task starts ready')
            from .joint_trajectory import ReadyTransition
            self.startup = ReadyTransition(self, self.config.get('startup_duration_s', 12.))
            if self.heading_calibration is not None:
                self.startup.completion_mode = 'hold'
            self.mode = 'moving_ready'

    @property
    def enabled(self):
        return self.mode != 'disabled'

    def allowed_actions(self):
        actions = ['status']
        if not self.enabled:
            return actions+['enable']
        actions += ['hold', 'stop', 'disable']
        if self.startup is None:
            actions += ['gravity', 'vr', 'ready']
            if self.heading_calibration is not None:
                actions += ['calibrate_start', 'calibrate_finish']
                if self.heading_calibration.basis is None:
                    actions.remove('vr')
            if self.task is None:
                actions.append('zero')
            if self.task:
                actions.append('reset_task')
        return actions

    def control_action(self, action, request_id=None, now=None):
        if request_id is not None:
            if not isinstance(request_id, str) or len(request_id) > 128:
                raise ValueError('invalid request id')
            if request_id in self.action_history:
                return
            self.action_history.append(request_id)
        if action == 'status':
            return
        try:
            if action not in self.allowed_actions():
                raise ValueError('当前状态不允许此操作；失能后请先使能，桌面任务不允许回零。')
            if action in ('calibrate_start', 'calibrate_finish'):
                self.release()
                self.mode = 'hold'
                if now is None:
                    raise ValueError('朝向校准需要实时输入时间。')
                if action == 'calibrate_start':
                    self.heading_calibration.begin(now)
                    self.fixed_basis = self.basis = None
                else:
                    self.fixed_basis = self.heading_calibration.finish(now)
                    self.basis = self.fixed_basis.copy()
            elif action in ('ready', 'zero'):
                if any(np.max(np.abs(self.data.qvel[a['dof']])) > .15 for a in self.arms.values()):
                    raise ValueError('请先保持并等待手臂停稳，再执行姿态切换。')
                from .joint_trajectory import JointTransition
                targets = {s: (np.zeros(7) if action == 'zero' else a['home'].copy()) for s, a in self.arms.items()}
                delta = max(float(np.max(np.abs(targets[s]-self.data.qpos[a['q']]))) for s, a in self.arms.items())
                duration = max(12., 1.875*delta/.2, math.sqrt((10/math.sqrt(3))*delta/.5))
                transition = JointTransition(self, duration, targets, action, 'hold')
                self.release()
                self.startup = transition
                self.mode = f'moving_{action}'
            elif action == 'reset_task':
                self.release()
                self.task.reset()
            else:
                self.startup = None
                self.release()
                self.mode = {'enable': 'hold', 'hold': 'hold', 'stop': 'hold',
                             'gravity': 'gravity', 'vr': 'vr', 'disable': 'disabled'}[action]
                if action == 'disable':
                    self.data.ctrl[:] = 0.
            self.last_action = {'id': request_id, 'action': action, 'ok': True, 'message': '已执行', 'time_s': self.data.time}
        except ValueError as exc:
            self.last_action = {'id': request_id, 'action': action, 'ok': False, 'message': str(exc), 'time_s': self.data.time}
        print('控制台事件：'+json.dumps(self.last_action, ensure_ascii=False), flush=True)

    def connection_lost(self):
        if self.enabled:
            self.startup = None
            self.release()
            self.mode = 'hold'
        else:
            self.release()

    def tcp(self, side, data=None):
        data = self.data if data is None else data
        a = self.arms[side]
        bid = a['tcp']
        r = data.xmat[bid].reshape(3, 3)
        return data.xpos[bid] + r @ a['tcp_offset'], r @ a['tcp_rotation']

    def tcp_jacobian(self, side, data=None):
        """Jacobian at the same configured tool point used by FK and IK."""
        data = self.data if data is None else data
        p, _ = self.tcp(side, data)
        mujoco.mj_jac(self.model, data, self.jac_position, self.jac_rotation,
                     p, self.arms[side]['tcp'])
        dof = self.arms[side]['dof']
        return self.jac_position[:, dof].copy(), self.jac_rotation[:, dof].copy()

    def release(self):
        """Input loss/session reset requires observing released grip before rearming."""
        for a in self.arms.values():
            a.update(origin=None, released=False, engaged=False, target=None,
                     intent_target=None, ik_target=None, diagnostics={},
                     tracking_pause=None, motion_block=None, trigger_input_valid=False)
            a['velocity'][:] = 0
            a['command'] = self.data.qpos[a['q']].copy()
            a['ik_seed'] = a['command'].copy()

    def accept(self, packet, now):
        if not isinstance(packet, dict) or not isinstance(packet.get('session'), str):
            raise ValueError('missing session')
        if 'action' in packet:
            self.control_action(packet['action'], packet.get('request_id'), now=now)
            return
        if self.heading_calibration is not None:
            if self.heading_calibration.ingest(packet, now):
                self.fixed_basis = self.basis = None
                self.connection_lost()
            if self.heading_calibration.basis is None:
                return
        if self.startup is not None or self.mode != 'vr':
            return  # Discard input during startup; require a fresh clutch afterward.
        if packet['session'] != self.session:
            self.release()
            self.session = packet['session']
            self.basis = None
            self.input_sequence = self.input_sample_time = None
            self.reference_epoch = packet.get('reference_epoch')
        elif packet.get('reference_epoch') != self.reference_epoch:
            self.connection_lost()
            self.reference_epoch = packet.get('reference_epoch')
            return  # A changed XR origin requires explicit VR re-entry.
        seq, stamp = packet.get('sequence'), packet.get('sample_time_s')
        if seq is not None and (type(seq) is not int or seq < 0):
            raise ValueError('invalid input sequence')
        if stamp is not None and (not isinstance(stamp, (int, float)) or not math.isfinite(stamp)):
            raise ValueError('invalid source timestamp')
        if ((seq is not None and self.input_sequence is not None and seq <= self.input_sequence)
            or (stamp is not None and self.input_sample_time is not None and stamp <= self.input_sample_time)):
            self.dropped_input += 1
            return  # Repeated values must not refresh the pose timeout.
        self.input_sequence, self.input_sample_time = seq, stamp
        self.last_receive = now
        controllers = packet.get('controllers', {})
        if not isinstance(controllers, dict):
            raise ValueError('invalid controllers')
        for side, a in self.arms.items():
            controller = controllers.get(side)
            try:
                if not isinstance(controller, dict):
                    raise ValueError('controller missing')
                p, rot = pose(controller)
            except (ValueError, KeyError, TypeError):
                # Latch on tracking loss, not on every subsequent invalid frame.
                if a['engaged']:
                    a['command'] = self.data.qpos[a['q']].copy()
                a.update(origin=None, released=False, engaged=False, target=None, ik_target=None)
                a['trigger_input_valid']=False
                a['velocity'][:] = 0
                a['ik_seed'] = a['command'].copy()
                continue
            trigger=controller.get('trigger',0.)
            a['trigger_input_valid']=(controller.get('trigger_valid',True) is True
                and type(trigger) in (int,float) and math.isfinite(trigger) and 0<=trigger<=1)
            a['trigger_value']=float(trigger) if a['trigger_input_valid'] else 0.
            grip = controller.get('grip') is True
            if not grip:
                if a['engaged']:
                    a['command'] = self.data.qpos[a['q']].copy()
                    a['velocity'][:] = 0
                a.update(origin=None, released=True, engaged=False, target=None, ik_target=None,tracking_pause=None)
                a['ik_seed'] = a['command'].copy()
                continue
            if not a['released']:
                continue
            if self.basis is None:
                if self.fixed_basis is not None:
                    self.basis = self.fixed_basis.copy()
            if self.basis is None:
                try:
                    _, head_rot = pose(packet['head'])
                    forward = head_rot @ np.array([0., 0., -1.])
                    forward[1] = 0
                    if np.linalg.norm(forward) < 0.1:
                        continue
                    forward /= np.linalg.norm(forward)
                    up = np.array([0., 1., 0.])
                    self.basis = np.stack([forward, np.cross(up, forward), up])
                except (ValueError, KeyError, TypeError):
                    continue
            if a['origin'] is None:
                tp, tr = self.tcp(side)
                a['origin'] = (p, rot, tp, tr)
                a['target'] = (tp.copy(), tr.copy())
            a['engaged'] = True
            p0, r0, tp, tr = a['origin']
            delta = self.basis @ (p - p0) * self.config['position_scale']
            desired_rotation = self.basis @ rot @ r0.T @ self.basis.T @ tr
            a['intent_target'] = (tp + delta, desired_rotation)
            delta *= min(1.0, self.config['max_translation_m'] / max(np.linalg.norm(delta), 1e-9))
            a['raw_target'] = (tp + delta, desired_rotation)
            trigger = controller.get('trigger', 0.0)
            if isinstance(trigger, (int, float)) and math.isfinite(trigger):
                a['grip_target'] = float(np.clip(trigger, 0, 1))

    def solve(self, side, target, iterations=14, damping=.025, rotation_weight=.35, gate_m=.005):
        """Local position-first IK seeded from the last solution.

        Position is the primary task; orientation is solved in its null space
        and faded out while the position residual exceeds gate_m. Joints
        pinned at a working limit and pushed further out leave the solve, so
        the remaining joints take over instead of the stalled one absorbing
        the iteration budget. The best iterate (position first, then
        orientation) is returned. Replayed real VR logs (2026-10-29): when a
        wrist joint (left J7: ~15 deg range) saturated, the former weighted
        6-D DLS traded position for orientation and paused the arm.
        Bounded increments and the mild home bias are unchanged.
        """
        a = self.arms[side]
        # Warm-start from the last solved pose, independently of the slower
        # motor command. Keep the seed local after physical tracking lag.
        q = np.clip(a['ik_seed'], a['command']-.25, a['command']+.25)
        self.ik.qpos[:] = self.data.qpos
        jp, jr = self.jac_position, self.jac_rotation
        lo, hi = a['limits'].T
        lo_m, hi_m = lo + 0.015, hi - 0.015
        best = None
        for n in range(iterations + 1):
            self.ik.qpos[a['q']] = q
            mujoco.mj_forward(self.model, self.ik)
            p, r = self.tcp(side, self.ik)
            e_p = target[0] - p
            e_r = rotation_vector(target[1] @ r.T)
            score = (round(float(np.linalg.norm(e_p)), 5), float(np.linalg.norm(e_r)))
            if best is None or score < best[0]:
                best = (score, q.copy())
            if n == iterations or (score[0] < 2e-4 and score[1] < 3e-3):
                break
            mujoco.mj_jac(self.model, self.ik, jp, jr, p, a['tcp'])
            Jp0, Jr0 = jp[:, a['dof']].copy(), jr[:, a['dof']].copy()
            gate = max(0., 1. - score[0] / gate_m)
            free = np.ones(7)
            for _ in range(2):  # active set: drop joints pushed into a limit
                Jp, Jr = Jp0 * free, Jr0 * free
                pinv_p = Jp.T @ np.linalg.inv(Jp @ Jp.T + damping**2 * np.eye(3))
                dq1 = pinv_p @ e_p
                Np = np.diag(free) - pinv_p @ Jp
                JrN = Jr @ Np
                dq2 = Np @ JrN.T @ np.linalg.solve(JrN @ JrN.T + (10 * damping)**2 * np.eye(3),
                                                   rotation_weight * e_r - Jr @ dq1)
                dq2 *= min(1., .05 / max(np.linalg.norm(dq2), 1e-9))
                # Home bias in the EXACT null space of both tasks: projecting it
                # with the damped inverse leaked into orientation (replay of
                # 2026-10-29 logs: orientation p95 5.8 deg vs 0.8 deg exact).
                J = np.vstack([Jp, Jr])
                bias = (np.diag(free) - np.linalg.pinv(J, rcond=1e-3) @ J) @ (0.01 * (a['home'] - q))
                step = dq1 + gate * dq2 + bias
                pushing = ((q <= lo_m + 1e-9) & (step < 0)) | ((q >= hi_m - 1e-9) & (step > 0))
                if not np.any(pushing & (free > 0)):
                    break
                free[pushing] = 0.
            step *= min(1., 0.10 / max(np.max(np.abs(step)), 1e-9))
            q = np.clip(q + step, lo_m, hi_m)
        q = best[1]
        a['ik_seed'] = q.copy()
        self.ik.qpos[a['q']] = q
        mujoco.mj_forward(self.model, self.ik)
        solved_p, solved_r = self.tcp(side, self.ik)
        a['diagnostics']['ik_error_m'] = float(np.linalg.norm(target[0]-solved_p))
        a['diagnostics']['ik_error_rad'] = float(np.linalg.norm(rotation_vector(target[1]@solved_r.T)))
        return q

    def update(self, now, dt):
        dt = min(max(dt, 0.001), 0.05)
        if now - self.last_receive > self.config['input_timeout_s']:
            for a in self.arms.values():a['trigger_input_valid']=False
            if any(a['engaged'] for a in self.arms.values()):
                self.release()
        alpha = 1 - math.exp(-dt / self.config['target_filter_tau_s'])
        for side, a in self.arms.items():
            if not a['engaged']:
                continue
            if a.get('motion_block'):
                self.pause_arm(a,a['motion_block'])
                continue
            if self.config.get('pause_outside_workspace',False) and a['intent_target'] is not None:
                radius=np.linalg.norm(a['intent_target'][0]-a['origin'][2])
                margin=.002 if (a.get('tracking_pause') or {}).get('reason')=='workspace' else -.001
                if radius>self.config['max_translation_m']-margin:
                    self.pause_arm(a,{'reason':'workspace','message':'目标超出跟随范围，保持支撑；手柄移回范围内自动继续。'})
                    continue
            p, r = a['target']
            rawp, rawr = a['raw_target']
            actualp, actualr = self.tcp(side)
            # Bound the task relative to the real wrist before solving. A
            # large controller rotation cannot become a one-frame IK demand.
            dp = rawp-actualp
            cap = self.config.get('max_target_position_error_m', math.inf)
            rawp = actualp+dp*min(1., cap/max(np.linalg.norm(dp), 1e-9))
            rv = rotation_vector(rawr @ actualr.T)
            angle = np.linalg.norm(rv)
            cap = self.config.get('max_target_rotation_error_rad', math.pi)
            rawr = rotation_step(rv, min(angle, cap)) @ actualr
            rv = rotation_vector(rawr @ r.T)
            angle = np.linalg.norm(rv)
            step_angle = min(angle*alpha, self.config.get('max_target_rotation_speed_rad_s', math.inf)*dt)
            dp = alpha*(rawp-p)
            dp *= min(1., self.config.get('max_target_translation_speed_m_s', math.inf)*dt/max(np.linalg.norm(dp), 1e-9))
            a['target'] = (p + dp, rotation_step(rv, step_angle) @ r)
            desired = self.solve(side, a['target'])
            paused=(a.get('tracking_pause') or {}).get('reason')=='ik'
            factor=.7 if paused else 1.
            # Orientation that the wrist range cannot reach no longer pauses the
            # arm; it is reported explicitly (orientation_limited) instead.
            a['diagnostics']['orientation_limited']=bool(
                a['diagnostics'].get('ik_error_rad',0)>self.config.get('max_ik_rotation_error_rad',math.inf))
            if (a['diagnostics'].get('ik_error_m',0)>factor*self.config.get('max_ik_position_error_m',math.inf)
                or np.any(desired<a['limits'][:,0]) or np.any(desired>a['limits'][:,1])):
                a['target']=(p,r)
                self.pause_arm(a,{'reason':'ik','message':'目标不可达或接近关节边界，保持支撑；目标恢复可达后继续。'})
                continue
            a['tracking_pause']=None
            previous_ik = a['ik_target']
            a['ik_target'] = desired.copy()
            # Braking-distance bound reduces overshoot as the target is approached.
            error = desired - a['command']
            vmax = self.config['max_joint_speed_rad_s']
            accel = self.config['max_joint_accel_rad_s2']
            velocity = np.sign(error) * np.minimum(vmax, np.minimum(np.abs(error) / dt, np.sqrt(2 * accel * np.abs(error))))
            if self.config.get('joint_velocity_feedforward', False) and previous_ik is not None:
                # Track a moving IK solution with its velocity, instead of
                # repeatedly braking toward an assumed stationary waypoint.
                # Feedforward and position correction still pass the existing
                # speed, acceleration, command-lead and joint-range guards.
                feedforward = np.clip((desired-previous_ik)/dt, -vmax, vmax)
                velocity = np.clip(feedforward + 8.*error, -vmax, vmax)
                a['diagnostics']['ik_velocity_feedforward_rad_s'] = feedforward.tolist()
            lead_limit = self.config.get('command_lead_rad')
            if lead_limit is not None:
                lead = np.sign(velocity)*(a['command']-self.data.qpos[a['q']])
                # Begin braking before the hard tracking-error guard. This
                # keeps target integration from running away from a slow arm.
                room = np.maximum(0., lead_limit-lead)
                # Lead grows with command-minus-feedback velocity, not with
                # absolute command velocity. Using absolute speed here imposed
                # an unintended sqrt(2*a*lead) speed cap even on a tracking arm.
                direction = np.sign(velocity)
                feedback_speed = np.clip(self.data.qvel[a['dof']], -vmax, vmax)
                relative_cap = np.maximum(0., direction*feedback_speed+np.sqrt(2*accel*room))
                velocity = direction*np.minimum(np.abs(velocity), relative_cap)
            margin = self.config.get('joint_limit_braking_margin_rad')
            if margin is not None:
                # Brake before the working-interval edge. Merely clipping q
                # at the edge leaves an outward velocity feedforward active.
                # Include this tick's travel in the stopping-distance budget.
                direction = np.sign(velocity)
                room = np.where(direction >= 0,
                    a['limits'][:,1]-margin-a['command'],
                    a['command']-a['limits'][:,0]-margin)
                speed = np.sqrt((accel*dt)**2+2*accel*np.maximum(room,0))-accel*dt
                velocity = direction*np.minimum(np.abs(velocity),np.maximum(speed,0))
            a['velocity'] += np.clip(velocity - a['velocity'], -accel * dt, accel * dt)
            previous = a['command'].copy()
            # IK requests the interior margin, but the rate-limited command may
            # start at a model stop (e.g. J4 after zero). Do not snap it inward.
            # A small unpowered soft-stop penetration can likewise recover
            # gradually, without allowing any further excursion.
            a['command'] = np.clip(previous + a['velocity'] * dt,
                                   np.minimum(a['limits'][:, 0], previous),
                                   np.maximum(a['limits'][:, 1], previous))
            actualp, actualr = self.tcp(side)
            a['error_m'] = float(np.linalg.norm(a['target'][0] - actualp))
            a['error_rad'] = float(np.linalg.norm(rotation_vector(a['target'][1] @ actualr.T)))

    @staticmethod
    def pause_arm(arm,reason):
        # Preserve the last sent position target and its restoring torque.
        # Input origin remains intact so moving back resumes without a regrab.
        arm['tracking_pause']=dict(reason)
        arm['velocity'][:]=0.
        arm['ik_target']=None
        arm['ik_seed']=arm['command'].copy()

    def trace(self):
        """JSON-safe layer snapshots; FK feedback is not external metrology."""
        def target(value):
            return None if value is None else {'position_m': value[0].tolist(), 'rotation': value[1].tolist()}
        result = {}
        for side, a in self.arms.items():
            actual = self.tcp(side)
            active = a['engaged']
            result[side] = {
                'engaged': active, 'intent': target(a['intent_target']) if active else None,
                'workspace_target': target(a.get('raw_target')) if active else None,
                'filtered_target': target(a['target']) if active else None,
                'ik_q_rad': a['ik_target'].tolist() if active and a['ik_target'] is not None else None,
                'command_q_rad': a['command'].tolist(), 'actual_q_rad': self.data.qpos[a['q']].tolist(),
                'actual_tcp': target(actual), 'tcp_calibrated': a['tcp_calibrated'],
                'diagnostics': dict(a['diagnostics']) if active else {},
                'tracking_pause':a.get('tracking_pause'),
            }
        return result

    def step(self, n=1):
        kp, kd = np.array(self.config['kp']), np.array(self.config['kd'])
        for _ in range(n):
            if self.startup is not None and self.startup.apply(self):
                self.mode = self.startup.completion_mode
                self.startup = None
                self.release()
            if self.task:
                self.task.before_step()
            self.gravity.qpos[:] = self.data.qpos
            self.gravity.qvel[:] = 0
            mujoco.mj_forward(self.model, self.gravity)
            g = self.gravity.qfrc_bias * self.config['gravity_scale']
            for a in self.arms.values():
                stiffness = 0. if self.mode == 'gravity' else 1.
                torque = stiffness*kp * (a['command'] - self.data.qpos[a['q']]) + kd * (a['velocity'] - self.data.qvel[a['dof']]) + g[a['dof']]
                self.data.ctrl[a['act']] = np.clip(torque, -40, 40)
                for jid, qa, dof, act in zip(a['fingers'], a['fqa'], a['fdof'], a['fact']):
                    low, high = self.model.jnt_range[jid]
                    target = (high if abs(high) > abs(low) else low) * a['grip_target']
                    limit = self.config.get('gripper_torque_limit_nm', 3.)
                    self.data.ctrl[act] = np.clip(8 * (target - self.data.qpos[qa]) - 0.3 * self.data.qvel[dof] + g[dof], -limit, limit)
            if not self.enabled:
                self.data.ctrl[:] = 0.
            before_time = self.data.time
            mujoco.mj_step(self.model, self.data)
            if self.data.time < before_time:
                raise RuntimeError('simulation time moved backwards during physics step; possible numerical reset; stopping instead of returning to stale targets')
            if self.task:
                self.task.after_step()
        if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all():
            raise RuntimeError('non-finite simulation state')

    def status(self):
        result = {side: {'engaged': a['engaged'], 'error_mm': round(a['error_m'] * 1000, 1),
                       'rotation_error_deg': round(math.degrees(a['error_rad']), 1),
                       'tracking_pause':a.get('tracking_pause'),
                       'orientation_limited_deg':(round(math.degrees(a['diagnostics'].get('ik_error_rad',0)),1)
                           if a['engaged'] and a['diagnostics'].get('orientation_limited') else None)}
                for side, a in self.arms.items()}
        if self.task:
            result['task'] = self.task.status()
        result['scene'] = self.task_name
        result['input'] = {'reference_mode': self.config.get('reference_mode', 'head_yaw'),
                           'source': self.config.get('input_source', 'webxr'),
                           'dropped_packets': self.dropped_input}
        if self.heading_calibration is not None:
            result['input']['calibration'] = self.heading_calibration.status()
        result['control'] = {'mode': self.mode, 'enabled': self.enabled, 'gravity_enabled': self.enabled,
                             'backend': 'simulation', 'allowed_actions': self.allowed_actions(),
                             'last_action': self.last_action}
        for side, a in self.arms.items():
            result[side]['joint_deg'] = np.rad2deg(self.data.qpos[a['q']]).round(1).tolist()
            result[side]['max_speed_deg_s'] = round(float(np.max(np.abs(self.data.qvel[a['dof']])))*180/math.pi, 1)
        result['startup'] = {'active': self.startup is not None,
                             'remaining_s': round(max(0., self.startup.duration+1-(self.data.time-self.startup.start_time)), 1) if self.startup else 0.}
        result['plant'] = {
            'data_time_s': float(self.data.time),
            'warning_counts': self.data.warning.number.tolist(),
            'arms': {side: {
                'command_q_rad': a['command'].tolist(),
                'actual_q_rad': self.data.qpos[a['q']].tolist(),
                'actual_dq_rad_s': self.data.qvel[a['dof']].tolist(),
                'command_dq_rad_s': a['velocity'].tolist(),
                'ctrl_nm': self.data.ctrl[a['act']].tolist(),
                'actuator_force_nm': self.data.actuator_force[a['act']].tolist(),
            } for side, a in self.arms.items()},
        }
        return result
