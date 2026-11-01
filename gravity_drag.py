#!/usr/bin/env python3
"""单臂可拖动重力补偿：Kp=0，仅阻尼和渐入重力前馈；保持本地确认及保护。"""
import argparse
from datetime import datetime
import json
import math
import time
from pathlib import Path
from zoneinfo import ZoneInfo
from serial.tools import list_ports
from check_dual_motors import ROOT, resolve_dual_ports
from ir_openarm.safety import ArmState
from ir_openarm.bus import OpenArmBus
from ir_openarm.identification import IDS, IdentificationSession, collect, settings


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
            spec = self.model[i]
            if not spec.within_limits(row['q_rad'], self.safety.limit_margin_rad):
                warnings[str(i)] = {'angle_deg':math.degrees(row['q_rad']),
                    'allowed_deg':[math.degrees(spec.lower_rad+self.safety.limit_margin_rad),
                                   math.degrees(spec.upper_rad-self.safety.limit_margin_rad)],
                    'outside_soft_limits':not spec.within_limits(row['q_rad'])}
        signature = tuple(warnings)
        now = time.monotonic()
        if warnings and (now-self._warning_time>1 or signature!=self._warning_signature):
            print(self.config['side']+' 软件限位提示（继续补偿，不因限位失能）：'+json.dumps(warnings,ensure_ascii=False),flush=True)
            self._warning_time = now
        elif not warnings and self._warning_signature:
            print(self.config['side']+' 关节已回到软件限位余量内。',flush=True)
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
            if row['state_code'] != 1:
                raise RuntimeError(f'J{i}: unexpected motor state')
            if now-row['feedback_monotonic_s'] > self.config['max_feedback_age_s']:
                raise RuntimeError(f'J{i}: feedback became stale before command')
            values=[row['q_rad'],row['dq_rad_s'],row['torque_feedback_nm'],g[i],scale]
            if not all(math.isfinite(v) for v in values):
                raise RuntimeError(f'J{i}: invalid feedback/gravity')
            joint_scale=self.config.get('gravity_scales',[self.config['gravity_scale']]*7)[i-1]
            ff=(scale/self.config['gravity_scale'])*joint_scale*g[i]
            damping=-self.kd[i]*row['dq_rad_s']
            cap=self.config['torque_limit_nm'][i-1]
            if abs(ff)>cap or abs(ff+damping)>cap:
                raise RuntimeError(f'J{i}: predicted torque/ff exceeds {cap}Nm')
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


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=ROOT/'config/gravity_drag_right.json')
    p.add_argument('--inspect',action='store_true',help='只读预检，不使能')
    args=p.parse_args()
    c=settings(args.config)
    mapping=resolve_dual_ports(json.loads((ROOT/'config/dual_arm_ports.json').read_text()),list(list_ports.comports()))
    side=c['side']
    print(f'{side} {mapping[side]["device"]}: DRAG / Kp=0 / scale={c["gravity_scale"]} / speed=observe / limits={c.get("limit_policy", "stop")}',flush=True)
    print('速度仅记录，不因超速退出；'+('软件限位仅警告，继续补偿。' if c.get('limit_policy') == 'warn' else '软件限位越界会停止。')+'仅使能J1–J7，夹爪ID8保持失能。',flush=True)
    with OpenArmBus(mapping[side]['device'],timeout=.08,retries=2) as bus:
        session=GravityDragSession(bus,c)
        if args.inspect:
            state=session.preflight()
            print(json.dumps({'read_only':True,'side':side,'pose_diagnostics':session.pose_diagnostics(state),
                              'gravity_nm':session.gravity.torque({i:r['q_rad'] for i,r in state.items()})},ensure_ascii=False,indent=2))
            return 0
        stamp=datetime.now(ZoneInfo('Asia/Taipei')).strftime('%Y%m%d_%H%M%S_%f')
        path=ROOT/'logs/identification'/f'drag_{side}_{stamp}.jsonl'
        collect(session,path,'drag',f'{side}_drag_postzero','validation',
                '手动拖动观察，含人手外力；不用于无接触重力拟合')
        print(f'已确认失能，日志：{path}',flush=True)
    return 0


if __name__=='__main__':
    from ir_openarm.terminal_log import run_logged
    raise SystemExit(run_logged(main))
