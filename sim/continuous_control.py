"""Simulation: calibrated grip-to-follow control at the pinch centre."""
import copy
import math

import mujoco
import numpy as np

from ir_openarm.vr_core import DualArmVR, pose
from ir_openarm.tracking_probe import Clearance


class ContinuousDualArmVR(DualArmVR):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.heading_calibration is None:
            raise ValueError('continuous control requires calibrated reference')
        self.heading_calibration.method = 'neutral'
        self.seen_key = None
        self.seen_sequence = self.seen_stamp = None
        self.tracked = {s: False for s in self.arms}
        self.grips = {s: False for s in self.arms}
        self.trigger_ready = {s: False for s in self.arms}
        self.gripper_goals = {s: 1. for s in self.arms}
        for a in self.arms.values():
            for jid, qa in zip(a['fingers'], a['fqa']):
                lo, hi = self.model.jnt_range[jid]
                self.data.qpos[qa] = hi if abs(hi) > abs(lo) else lo
            a['grip_target'] = 1.
        mujoco.mj_forward(self.model, self.data)
        self.resume_on_release = True
        self.calibration_count = 0
        self.clearance = Clearance(self)
        self.guard_data = mujoco.MjData(self.model)
        self.target_checks = {s: {'accepted': True, 'reason': ''} for s in self.arms}
        self.guard_holds = {s: None for s in self.arms}
        self.full_target_seeds = {s: a['command'].copy() for s, a in self.arms.items()}
        self.preview_targets = {s: tuple(v.copy() for v in self.tcp(s)) for s in self.arms}
        self.hud_notice = '等待手柄输入；双手自然分开、松握静止约1秒。'

    def allowed_actions(self):
        if not self.enabled:
            return ['status', 'enable']
        actions = ['status', 'hold', 'stop', 'disable', 'input_pause']
        if self.startup is None:
            actions.append('recalibrate')
            if self.task is not None:
                actions.append('reset_task')
        if self.startup is None and self.heading_calibration.basis is not None:
            actions.append('vr')
        return actions

    def reset_targets(self):
        self.preview_targets = {s: tuple(v.copy() for v in self.tcp(s)) for s in self.arms}

    def gripper_opening(self, side):
        a = self.arms[side]
        values = []
        for jid, qa in zip(a['fingers'], a['fqa']):
            lo, hi = self.model.jnt_range[jid]
            values.append(self.data.qpos[qa]/(hi if abs(hi) > abs(lo) else lo))
        return float(np.clip(np.mean(values), 0, 1))

    def freeze_gripper(self, side):
        opening = self.gripper_opening(side)
        self.arms[side]['grip_target'] = self.gripper_goals[side] = opening
        self.trigger_ready[side] = False

    def release(self):
        super().release()
        if hasattr(self, 'guard_holds'):
            self.guard_holds = {s: None for s in self.arms}
        if hasattr(self, 'gripper_goals'):
            for side in self.arms:
                self.freeze_gripper(side)

    def control_action(self, action, request_id=None, now=None):
        if request_id is not None and request_id in self.action_history:
            return
        if action == 'recalibrate' and action in self.allowed_actions():
            if request_id is not None:
                if not isinstance(request_id,str) or len(request_id)>128:raise ValueError('invalid request id')
                self.action_history.append(request_id)
            self.release();self.mode='hold';self.fixed_basis=self.basis=None
            calibration=self.heading_calibration
            calibration.basis=calibration.candidate=calibration.latest=calibration.collecting_since=None
            calibration.start_position=None;calibration.samples.clear()
            calibration.message='重新校准：双手等高分开、松握并静止约1秒'
            self.resume_on_release=True
            self.last_action={'id':request_id,'action':action,'ok':True,'message':'已保持，等待重新静止校准','time_s':self.data.time}
            return
        if action == 'reset_task' and any(self.grips.values()):
            self.last_action={'id':request_id,'action':action,'ok':False,'message':'请先松开双握把，再重置方块','time_s':self.data.time}
            return
        if action == 'input_pause':
            if request_id is not None:
                if not isinstance(request_id, str) or len(request_id)>128:
                    raise ValueError('invalid request id')
                self.action_history.append(request_id)
            self.connection_lost()
            self.last_action = {'id': request_id, 'action': action, 'ok': True,
                                'message': '输入暂停；恢复后先松握再接管', 'time_s': self.data.time}
            return
        super().control_action(action, request_id, now)
        if action in ('hold', 'stop', 'disable'):
            self.resume_on_release = False
            self.hud_notice = '已暂停；电脑选择“恢复跟随”，然后松握再接管。'
        elif action in ('vr', 'enable') and self.last_action and self.last_action.get('ok'):
            self.resume_on_release = True

    def connection_lost(self):
        super().connection_lost()
        if hasattr(self, 'tracked'):
            self.tracked = {s: False for s in self.arms}
            self.hud_notice = '输入中断，双臂保持；恢复追踪后先松握，再握住接管。'

    def accept(self, packet, now):
        if not isinstance(packet, dict) or not isinstance(packet.get('session'), str):
            raise ValueError('invalid input')
        if 'action' in packet:
            self.control_action(packet['action'], packet.get('request_id'), now)
            return
        key = (packet['session'], packet.get('reference_epoch', 0))
        sequence, stamp = packet.get('sequence'), packet.get('sample_time_s')
        if type(sequence) is not int or sequence < 0 or type(stamp) not in (int, float) or not math.isfinite(stamp):
            raise ValueError('invalid input clock')
        if key == self.seen_key and self.seen_sequence is not None:
            if sequence <= self.seen_sequence or stamp <= self.seen_stamp:
                self.dropped_input += 1
                return
        if now-self.last_receive > self.config['input_timeout_s'] and any(a['engaged'] for a in self.arms.values()):
            self.connection_lost()
        if key != self.seen_key:
            if self.seen_key is not None:
                self.connection_lost()
            self.preview_targets = {s: tuple(v.copy() for v in self.tcp(s)) for s in self.arms}
        self.seen_key, self.seen_sequence, self.seen_stamp = key, sequence, stamp
        controls = packet.get('controllers')
        if not isinstance(controls, dict):
            raise ValueError('invalid controllers')
        for side in self.arms:
            try:
                c = controls.get(side)
                pose(c)
                if type(c.get('grip')) is not bool:
                    raise ValueError('missing grip')
                self.tracked[side] = True
                self.grips[side] = c['grip']
            except (ValueError, KeyError, TypeError):
                self.tracked[side] = self.grips[side] = False
        if (self.mode == 'hold' and self.resume_on_release and self.startup is None
                and self.heading_calibration.basis is not None and key == self.heading_calibration.key
                and all(self.tracked.values()) and not any(self.grips.values())):
            self.release()
            self.mode = 'vr'
        finger_targets = {s: a['grip_target'] for s, a in self.arms.items()}
        super().accept(packet, now)
        for side, a in self.arms.items():
            a['grip_target'] = finger_targets[side]
            if not a['engaged'] or not self.tracked[side]:
                self.guard_holds[side] = None
                self.freeze_gripper(side)
                continue
            trigger = controls[side].get('trigger')
            if type(trigger) not in (int, float) or not math.isfinite(trigger) or not 0 <= trigger <= 1:
                self.freeze_gripper(side)
                continue
            if trigger < .1:
                self.trigger_ready[side] = True
            if self.trigger_ready[side]:
                self.gripper_goals[side] = 1.-trigger
        self.last_receive = now
        calibration = self.heading_calibration
        if self.enabled and self.startup is None and calibration.basis is None:
            try:
                if calibration.candidate is not None:
                    self.fixed_basis = calibration.finish(now)
                    self.basis = self.fixed_basis.copy()
                    self.calibration_count += 1
                    self.mode = 'vr'
                    self.resume_on_release = True
                    self.release()
                    self.preview_targets = {s: tuple(v.copy() for v in self.tcp(s)) for s in self.arms}
                    self.hud_notice = '朝向已锁定；按住握把连续跟随，松开保持。'
                    calibration.message = self.hud_notice
                elif calibration.collecting_since is None:
                    calibration.begin(now)
            except ValueError:
                pass  # HUD describes missing tracking, held grips, or unstable sampling.
        for side, a in self.arms.items():
            if a['engaged'] and a['intent_target'] is not None:
                self.preview_targets[side] = tuple(v.copy() for v in a['intent_target'])

    def check_target(self, side):
        a = self.arms[side]
        target = a['intent_target']
        if np.linalg.norm(target[0]-a['origin'][2]) > self.config['max_translation_m']:
            return {'accepted': False, 'reason': '目标超过单次范围；松握后重新接管'}
        seed, diagnostics = a['ik_seed'].copy(), copy.deepcopy(a['diagnostics'])
        try:
            a['ik_seed'] = self.full_target_seeds[side].copy()
            q = self.solve(side, target, iterations=40)
            error = dict(a['diagnostics'])
            self.full_target_seeds[side] = q.copy()
        finally:
            a['ik_seed'], a['diagnostics'] = seed, diagnostics
        near = [i+1 for i, value in enumerate(q)
                if min(value-a['limits'][i, 0], a['limits'][i, 1]-value) < .025]
        accepted = error['ik_error_m'] <= .005 and error['ik_error_rad'] <= math.radians(3) and not near
        reason = '' if accepted else ('目标不可达 / J'+','.join(map(str, near))+' 接近限位' if near else '位置或姿态暂时不可解')
        return {'accepted': accepted, 'reason': reason,
                'position_mm': error['ik_error_m']*1000,
                'rotation_deg': math.degrees(error['ik_error_rad'])}

    def hold_arm(self, side):
        a = self.arms[side]
        # Capture once per continuous rejection episode. Recapturing feedback
        # each tick removes positional restoring stiffness under external load.
        if self.guard_holds[side] is None:
            self.guard_holds[side] = (self.data.qpos[a['q']].copy(),
                                     tuple(v.copy() for v in self.tcp(side)))
        command, target = self.guard_holds[side]
        a['command'] = command.copy()
        a['velocity'][:] = 0
        a['ik_seed'] = a['command'].copy()
        a['target'] = tuple(v.copy() for v in target)
        a['ik_target'] = None

    def update(self, now, dt):
        if now-self.last_receive > self.config['input_timeout_s']:
            if any(a['engaged'] for a in self.arms.values()):
                self.connection_lost()
            self.tracked = {s: False for s in self.arms}
            for side in self.arms:
                self.freeze_gripper(side)
        step = self.config.get('gripper_opening_speed_s', 2.)*min(max(dt, 0), .05)
        for side, a in self.arms.items():
            a['grip_target'] += float(np.clip(self.gripper_goals[side]-a['grip_target'], -step, step))
        blocked = []
        for side, a in self.arms.items():
            if not a['engaged']:
                self.guard_holds[side] = None
            if a['engaged']:
                self.target_checks[side] = self.check_target(side)
                if not self.target_checks[side]['accepted']:
                    self.hold_arm(side)
                    a['engaged'] = False
                    blocked.append(side)
        super().update(now, dt)
        for side in blocked:
            self.arms[side]['engaged'] = True  # keep the clutch origin; allow pulling the target back
        moving = [s for s, a in self.arms.items() if a['engaged'] and s not in blocked]
        if moving:
            self.guard_data.qpos[:] = self.data.qpos
            for a in self.arms.values():
                self.guard_data.qpos[a['q']] = a['command']
                for jid, qa in zip(a['fingers'], a['fqa']):
                    lo, hi = self.model.jnt_range[jid]
                    self.guard_data.qpos[qa] = (hi if abs(hi)>abs(lo) else lo)*a['grip_target']
            mujoco.mj_forward(self.model, self.guard_data)
            gap = self.clearance.minimum(self.guard_data)
            if gap < .02:
                for side in moving:
                    self.hold_arm(side)
                    blocked.append(side)
                    self.freeze_gripper(side)
                    self.target_checks[side] = {'accepted': False, 'reason': '双臂模型间隙不足，保持；请把目标移开'}
        for side in self.arms:
            if side not in blocked:
                self.guard_holds[side] = None

    def step(self, n=1):
        startup = self.startup
        super().step(n)
        if startup is not None and self.startup is None:
            self.preview_targets = {s: tuple(v.copy() for v in self.tcp(s)) for s in self.arms}

    def status(self):
        result = super().status()
        result['input']['interaction_mode'] = 'continuous'
        result['input']['calibration_count'] = self.calibration_count
        result['input']['calibration']['automatic'] = True
        states = {}
        for side, a in self.arms.items():
            check = self.target_checks[side]
            if not self.tracked[side]:
                state, message = 'untracked', '手柄未追踪 · 保持'
            elif a['engaged']:
                state, message = ('tracking', '握把拖动 · 持续跟随') if check['accepted'] else ('unreachable', check['reason']+' · 本臂保持')
            elif self.grips[side] and not a['released']:
                state, message = 'release_required', '请先松开握把，再握住接管'
            else:
                state, message = 'hold', '握把松开 · 保持'
            states[side] = {'state': state, 'message': message, 'valid': self.tracked[side],
                            'grip': self.grips[side], 'check': check,
                            'gripper_opening': self.gripper_opening(side),
                            'gripper_command': a['grip_target'], 'trigger_ready': self.trigger_ready[side]}
        result['continuous'] = {'arms': states, 'notice': self.hud_notice,
                                'tcp': '夹爪两指中间（标称夹持中心）',
                                'targets': {s: {'position_m': p.tolist(), 'rotation': r.tolist()}
                                            for s, (p, r) in self.preview_targets.items()}}
        return result

    def trace(self):
        result = super().trace()
        for side, row in result.items():
            p, r = self.preview_targets[side]
            row['visual_target'] = {'position_m': p.tolist(), 'rotation': r.tolist()}
            row['reachability'] = self.target_checks[side].copy()
            row['gripper'] = {'actual_opening': self.gripper_opening(side),
                              'command_opening': self.arms[side]['grip_target'],
                              'trigger_ready': self.trigger_ready[side]}
        return result
