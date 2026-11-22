"""重力拖动会话：warn/stop 两种限位策略的 IdentificationSession 子类。

从根脚本 gravity_drag.py 提升为库模块；CLI 入口保留在原脚本中。
"""
import json
import math
import time

from .identification import IDS, IdentificationSession
from .safety import ArmState


class GravityDragSession(IdentificationSession):
    def __init__(self, bus, config):
        if config.get('control_mode') != 'gravity_drag' or any(config['kp']):
            raise ValueError('drag mode requires explicit gravity_drag configuration and all kp=0')
        if config.get('limit_policy', 'stop') not in ('stop', 'warn'):
            raise ValueError('limit_policy must be stop/warn')
        super().__init__(bus,config)
        self.limit_policy = config.get('limit_policy', 'stop')
        self._warning_time = -math.inf
        self._warning_signature = ()

    def read_frame(self, expected_state, check_velocity=True):
        # In manual torque mode velocity is telemetry, not a position-servo trip.
        return super().read_frame(expected_state, check_velocity=False)

    def limit_warnings(self, frame):
        warnings = {}
        for i, row in frame.items():
            if i in self.passive_joints:
                continue
            spec = self.model[i]
            if not spec.within_limits(row['q_rad'], self.safety.limit_margin_rad):
                warnings[str(i)] = {'angle_deg':math.degrees(row['q_rad']),
                    'allowed_deg':[math.degrees(spec.lower_rad+self.safety.limit_margin_rad),
                                   math.degrees(spec.upper_rad-self.safety.limit_margin_rad)],
                    'outside_soft_limits':not spec.within_limits(row['q_rad'])}
        signature = tuple(warnings)
        now = time.monotonic()
        if warnings and (now-self._warning_time>1 or signature!=self._warning_signature):
            self.log(self.config['side']+' 软件限位提示（继续补偿，不因限位失能）：'+json.dumps(warnings,ensure_ascii=False))
            self._warning_time = now
        elif not warnings and self._warning_signature:
            self.log(self.config['side']+' 关节已回到软件限位余量内。')
        self._warning_signature = signature
        return warnings

    def check_pose(self, state):
        if self.limit_policy == 'warn':
            self.limit_warnings(state)
        else:
            super().check_pose(state)

    def initialize_command_tracking(self, state):
        if self.limit_policy == 'stop':
            super().initialize_command_tracking(state)
        # In warning-only torque mode no position target is commanded or seeded.

    def command_frame(self, frame, targets, velocities, scale):
        current = {i:frame[i]['q_rad'] for i in IDS}
        if self.limit_policy == 'stop':
            return super().command_frame(frame,current,dict.fromkeys(IDS,0.),scale)
        pending, rows = self.prepare_frame(frame,scale)
        self.send_prepared(pending)
        return rows

    def prepare_frame(self, frame, scale):
        if self.limit_policy != 'warn':
            raise ValueError('torque preparation requires warning-only mode')
        current = {i:frame[i]['q_rad'] for i in IDS}
        if self.state != ArmState.ENABLED:
            raise RuntimeError('controller is not enabled')
        warnings = self.limit_warnings(frame)
        g = self.gravity.torque(current)
        pending, rows = [], {}
        now = time.monotonic()
        # Validate the full torque frame before sending any packet. The unused
        # MIT position field must not reintroduce position-servo limit/jump trips.
        for i in IDS:
            row, spec = frame[i], self.model[i]
            if i in self.passive_joints:
                values=[row.get('q_rad'),row.get('angle_rad'),row.get('dq_rad_s'),row.get('torque_feedback_nm')]
                if any(v is None or not math.isfinite(v) for v in values):
                    raise RuntimeError(f'J{i}: invalid passive feedback')
                pending.append((i,0.,0.,float(row['angle_rad']),0.))
                rows[str(i)]={**row,'target_rad':row['q_rad'],'target_velocity_rad_s':0.,
                             'kp':0.,'kd':0.,'gravity_model_nm':g[i],
                             'pd_nm':0.,'feedforward_nm':0.,'command_estimate_nm':0.,
                             'limit_warning':None,'velocity_policy':'observe','passive':True,
                             'motor_position_field_rad':row['angle_rad']}
                continue
            if row['state_code'] != 1:
                raise RuntimeError(f'J{i}: unexpected motor state')
            if not row.get('carried') and now-row['feedback_monotonic_s'] > self.config['max_feedback_age_s']:
                raise RuntimeError(f'J{i}: feedback became stale before command')
            values=[row['q_rad'],row['dq_rad_s'],row['torque_feedback_nm'],g[i],scale]
            if not all(math.isfinite(v) for v in values):
                raise RuntimeError(f'J{i}: invalid feedback/gravity')
            joint_scale=self.config.get('gravity_scales',[self.config['gravity_scale']]*7)[i-1]
            ff=(scale/self.config['gravity_scale'])*joint_scale*g[i]
            damping=-self.kd[i]*row['dq_rad_s']
            cap=self.config['torque_limit_nm'][i-1]
            # Clamp-at-limit: scale feedforward+damping so the prediction sits
            # at the cap instead of refusing the whole frame.
            peak=max(abs(ff),abs(ff+damping))
            if peak>cap:
                ff*=cap/peak;damping*=cap/peak
            # q_des=0 is inert because kp is EXACTLY zero. This avoids encoding
            # out-of-range multi-turn q in an irrelevant position field.
            pending.append((i,0.,self.kd[i],0.,ff/spec.direction))
            rows[str(i)]={**row,'target_rad':row['q_rad'],'target_velocity_rad_s':0.,
                         'kp':0.,'kd':self.kd[i],'gravity_model_nm':g[i],
                         'pd_nm':damping,'feedforward_nm':ff,'command_estimate_nm':ff+damping,
                         'limit_warning':warnings.get(str(i)),'velocity_policy':'observe',
                         'motor_position_field_rad':0.}
        return pending, rows

    def send_prepared(self, pending):
        for i,kp,kd,q,tau in pending:
            self.bus.control_mit(i,kp,kd,q,dq=0.,tau=tau)
