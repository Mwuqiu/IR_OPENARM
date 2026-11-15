"""Optional lift platform (DM4310 ID1 on its own USB-CAN), driven by Quest face buttons.

Hold-to-move: upper button (B/Y) raises, lower button (A/X) lowers, on either
controller. Releasing, pressing both, stale input, leaving hold/vr mode or a
disconnect all stop it. The lift is NOT self-locking (measured 2026-10-27..
11-04: it backdrives downward at ~20 deg/s motor speed once disabled), so a
stop never disables the motor: it ends in an active position hold.

Moving uses the same command as the validated lift_velocity CLI: Kp=0, kd
velocity tracking, negative motor velocity = up. The commanded velocity is
kept within one torque budget of the measured velocity, so the predicted
torque guard is never the thing that stops a normal deceleration. The motor
reports position wrapped into +/-12.5 rad; holding works on an unwrapped
software angle and re-expresses the target near the current reading.
"""
import math
import time

from .vendor.damiao.DM_CAN import DM_variable

PMAX = 12.5                      # DM4310 MIT position field (rad), wraps
WRAP = 2 * PMAX
DEFAULTS = {
    'motor_id': 1,
    'up_sign': -1,                       # negative motor velocity raises (validated)
    'up_speed_deg_s': 67.5,              # validated peak in lift_velocity runs
    'down_speed_deg_s': 30.,             # untested direction: start slower
    'accel_rad_s2': .6,                  # validated ramp
    'decel_rad_s2': 1.5,
    'kd': 1.5,                           # validated
    'hold_kp': 3.,
    'max_hold_error_rad': .25,           # hold torque <= hold_kp * this
    'velocity_torque_budget_nm': .6,     # |kd * (v_cmd - dq)| bound while moving
    'torque_estimate_limit_nm': .8,      # validated guard
    'torque_feedback_limit_nm': 1.,      # validated guard
    'max_speed_rad_s': 3.2,              # validated guard
    'max_feedback_age_s': .1,
    'input_timeout_s': .3,
    'stall_speed_rad_s': .1,
    'stall_s': .5,
    'support_filter_s': .5,          # low-pass of measured hold torque
}
BOUNDS = {  # key: (low, high) inclusive; commissioning envelope
    'up_speed_deg_s': (1., 900.), 'down_speed_deg_s': (1., 900.), 'accel_rad_s2': (.1, 6.),
    'decel_rad_s2': (.1, 16.), 'kd': (.1, 3.), 'hold_kp': (.1, 10.), 'max_hold_error_rad': (.01, .5),
    'velocity_torque_budget_nm': (.05, 6.), 'torque_estimate_limit_nm': (.1, 8.),
    'torque_feedback_limit_nm': (.1, 8.), 'max_speed_rad_s': (.5, 28.), 'max_feedback_age_s': (.01, .2),
    'input_timeout_s': (.05, .5), 'stall_speed_rad_s': (.01, .5), 'stall_s': (.1, 3.), 'support_filter_s': (.1, 5.),
}


def validate_lift_config(config):
    if not isinstance(config, dict) or config.get('schema') != 1:
        raise ValueError('升降配置需要 schema=1')
    identity = config.get('usb_identity')
    if not isinstance(identity, dict) or any(identity.get(k) is None for k in ('vid', 'pid', 'location')):
        raise ValueError('升降配置缺少 usb_identity（vid/pid/location）')
    merged = dict(DEFAULTS)
    merged.update(config.get('settings', {}))
    if set(merged) - set(DEFAULTS):
        raise ValueError(f'未知升降参数：{sorted(set(merged) - set(DEFAULTS))}')
    if merged['motor_id'] != 1 or merged['up_sign'] not in (-1, 1):
        raise ValueError('升降电机必须是 ID1，up_sign 为 ±1')
    for key, (lo, hi) in BOUNDS.items():
        v = merged[key]
        if type(v) not in (int, float) or not math.isfinite(v) or not lo <= v <= hi:
            raise ValueError(f'升降参数 {key}={v!r} 超出 [{lo}, {hi}]')
    if merged['hold_kp'] * merged['max_hold_error_rad'] > merged['torque_estimate_limit_nm']:
        raise ValueError('保持力矩上限 hold_kp*max_hold_error_rad 超过预测力矩保护')
    if merged['velocity_torque_budget_nm'] >= merged['torque_estimate_limit_nm']:
        raise ValueError('运动力矩预算必须低于预测力矩保护')
    return merged


def lift_command(packet):
    """'up' / 'down' / None from one VR pose packet's face buttons.

    Either hand counts; up and down together cancel. Anything malformed is
    treated as no request (the deadman fails safe)."""
    controls = packet.get('controllers') if isinstance(packet, dict) else None
    if not isinstance(controls, dict):
        return None
    up = down = False
    for side in ('left', 'right'):
        buttons = (controls.get(side) or {}).get('face_buttons') if isinstance(controls.get(side), dict) else None
        if not isinstance(buttons, dict):
            continue
        up |= buttons.get('upper') is True
        down |= buttons.get('lower') is True
    if up == down:
        return None
    return 'up' if up else 'down'


def wrap_delta(delta):
    return (delta + PMAX) % WRAP - PMAX


class VRLift:
    def __init__(self, bus, settings):
        self.bus = bus
        self.s = dict(settings)
        self.id = self.s['motor_id']
        self.row = None
        self.position = 0.          # unwrapped motor angle (rad) since preflight
        self.start_position = 0.
        self.hold_position = None
        self.velocity = 0.          # commanded motor velocity (rad/s)
        self.request = None
        self.request_time = -math.inf
        self.state = 'disabled'
        self.stall_time = 0.
        self.stalled_direction = None
        self.support = 0.           # learned gravity-support torque (Nm)
        self.speed_warning = False
        self.torque_warning = False
        self.missing_since = None
        self.lost = False
        self.message = ''

    # ---- feedback -------------------------------------------------------
    LOSS_S = .4

    def read(self, expected, validate_motion=True, tolerate=False):
        try:
            row = self._read_checked(expected)
        except RuntimeError as exc:
            if not (tolerate and self.row is not None):
                raise
            # The lift is on its own bus and must not take the arms down with it:
            # carry the last row, stop commanding after LOSS_S, keep trying.
            now = time.monotonic()
            self.missing_since = self.missing_since or now
            if now - self.missing_since > self.LOSS_S and not self.lost:
                self.lost = True
                self.state = 'lost'
                self.message = f'升降反馈丢失（{exc}）：已停止下发，恢复后自动在当前高度保持'
            return self.row
        self.missing_since = None
        was_lost, self.lost = self.lost, False
        if was_lost:
            # The platform may have moved by several turns while blind, which
            # the single-step wrap unwrapper cannot follow: re-anchor the
            # unwrapped position at the new reading and hold THERE.
            self.row = None
        out = self._accept(row, expected, validate_motion)
        if was_lost:
            self.capture()
            self.message = '升降反馈恢复，已在当前高度保持'
        return out

    def _read_checked(self, expected):
        row = self.bus.status(self.id, timeout=.025)
        if row is None:
            raise RuntimeError('升降 ID1 无反馈')
        if row['state_code'] != expected:
            raise RuntimeError(f'升降 ID1 状态={row["state_code"]}，期望 {expected}')
        keys = ('angle_rad', 'velocity_rad_s', 'torque_feedback_nm', 'feedback_monotonic_s')
        if not all(isinstance(row.get(k), (int, float)) and math.isfinite(row[k]) for k in keys):
            raise RuntimeError('升降 ID1 反馈非有限值')
        if not 0 <= time.monotonic() - row['feedback_monotonic_s'] <= self.s['max_feedback_age_s']:
            raise RuntimeError('升降 ID1 反馈过期')
        return row

    def _accept(self, row, expected, validate_motion):
        if self.row is not None:
            self.position += wrap_delta(row['angle_rad'] - self.row['angle_rad'])
        else:
            self.position = row['angle_rad']
        self.row = row
        # Clamp-at-limit policy: feedback speed/torque are recorded as warnings;
        # the command side (torque budget, velocity band) already clamps. Only
        # the loss of feedback itself remains a hard fault.
        if validate_motion:
            self.speed_warning = abs(row['velocity_rad_s']) > self.s['max_speed_rad_s']
            self.torque_warning = expected == 1 and abs(row['torque_feedback_nm']) > self.s['torque_feedback_limit_nm']
        return row

    def preflight(self):
        found = self.bus.inspect(self.id)
        if not found.get('connected') or self.id not in self.bus.known:
            raise RuntimeError('升降 ID1 未识别')
        self.bus.verify_model_limits(self.id)
        mode = self.bus.read_param(self.id, DM_variable.CTRL_MODE)
        if mode is None or int(mode) != 1:
            raise RuntimeError('升降 ID1 需要 MIT 模式（不自动修改固件）')
        self.read(0)
        self.start_position = self.position

    # ---- lifecycle ------------------------------------------------------
    def capture(self):
        """Hold exactly where it is now; drop any pending motion request."""
        self.hold_position = self.position
        self.velocity = 0.
        self.request = None
        self.stall_time = 0.
        self.state = 'hold'

    def enabled(self):
        self.capture()
        self.message = '升降保持'

    def disabled(self):
        self.hold_position = None
        self.velocity = 0.
        self.request = None
        self.state = 'disabled'

    # ---- input ----------------------------------------------------------
    def set_request(self, request, now):
        """Latest held-button state from a fresh pose packet (None = released).

        After a stall the same direction is ignored until a release is seen;
        the opposite direction (moving away from the end stop) is allowed."""
        if self.state == 'stalled':
            if request == self.stalled_direction:
                request = None
            else:
                self.state, self.stalled_direction = 'hold', None
        self.request = request
        self.request_time = now

    # ---- per-cycle command ---------------------------------------------
    def prepare(self, now, dt, allowed):
        """Return (cmd, row) for this cycle. cmd = (id, kp, kd, q, dq, tau)."""
        s, row = self.s, self.row
        if self.lost:
            return None, {**row, 'state': 'lost', 'request': self.request, 'allowed': allowed,
                          'position_rad': self.position, 'target_velocity_rad_s': 0., 'kp': 0.,
                          'target_rad': row['angle_rad'], 'feedforward_nm': 0., 'estimated_torque_nm': 0.}
        q, dq = row['angle_rad'], row['velocity_rad_s']
        limit = .95 * s['torque_estimate_limit_nm']
        fresh = now - self.request_time <= s['input_timeout_s']
        want = self.request if (allowed and fresh) else None
        target = 0.
        if want == 'up':
            target = s['up_sign'] * math.radians(s['up_speed_deg_s'])
        elif want == 'down':
            target = -s['up_sign'] * math.radians(s['down_speed_deg_s'])
        # Gravity support learned while holding still: the measured motor
        # torque. Used as feedforward in BOTH modes so switching between hold
        # and velocity control never drops the support (no dip on press).
        if self.velocity == 0. and abs(dq) < .02:
            alpha = min(1., dt / s['support_filter_s'])
            self.support += alpha * (row['torque_feedback_nm'] - self.support)
            self.support = max(-limit / 2, min(limit / 2, self.support))
        ff = self.support
        if target != 0. or self.velocity != 0.:
            # Velocity mode: accelerate toward the target, decelerate faster,
            # and keep kd*(v - dq) + ff inside the predicted-torque budget.
            speeding_up = target != 0. and (self.velocity == 0. or (target > 0) == (self.velocity > 0)) \
                and abs(target) > abs(self.velocity)
            rate = s['accel_rad_s2'] if speeding_up else s['decel_rad_s2']
            v = self.velocity + max(-rate * dt, min(rate * dt, target - self.velocity))
            band = min(s['velocity_torque_budget_nm'], limit - abs(ff)) / s['kd']
            v = max(dq - band, min(dq + band, v))
            if target == 0. and (v == 0. or (v > 0) != (self.velocity > 0)):
                v = 0.
            self.velocity = v
            if v == 0. and target == 0.:
                self.capture()
                self.message = '升降已停，保持当前高度'
            else:
                self.state = 'up' if (v * s['up_sign']) > 0 else 'down'
                self.hold_position = None
                self.message = '升降上升中' if self.state == 'up' else '升降下降中'
                # Stall: the command is pinned at the torque band yet the lift
                # barely moves -- a probable end of travel (no limit switches).
                pinned = abs(v - dq) >= .9 * band
                if target != 0. and pinned and abs(dq) < s['stall_speed_rad_s']:
                    self.stall_time += dt
                else:
                    self.stall_time = 0.
                if self.stall_time >= s['stall_s']:
                    self.stalled_direction = want
                    self.capture()
                    self.state = 'stalled'
                    self.message = '升降推不动（可能到行程端点），已停止并保持；松开按键后可反向'
        if self.velocity != 0.:
            kp, q_des, dq_des = 0., q, self.velocity
        else:
            if self.hold_position is None:
                self.hold_position = self.position
            # Hold may start while the platform still moves (|dq| <= one torque
            # band): damping, feedforward and stiffness share one budget.
            room = max(0., limit - s['kd'] * abs(dq) - abs(ff))
            bound = min(s['max_hold_error_rad'], room / s['hold_kp'])
            raw = self.hold_position - self.position
            error = max(-bound, min(bound, raw))
            if abs(raw) > s['max_hold_error_rad']:
                self.message = f'升降保持力不足：已偏离 {math.degrees(abs(raw)):.0f}°（电机角）'
            # Host-side PD: the firmware position loop (kp>0) is never used.
            # Bench evidence (2026-11-15): switching kp 0->3 produced a +2.5 Nm
            # burst and a 20 rad/s runaway whenever the reported angle sat near
            # +12 rad, although q_des == measured q. The same torque
            # hold_kp*error - kd*dq is produced through the velocity term with
            # kp == 0, so no kp transition ever exists.
            kp, q_des, dq_des = 0., q, s['hold_kp'] * error / s['kd']
        # Clamp-at-limit: if the predicted torque (typically the damping term
        # while braking a fast-spinning motor at enable) exceeds the budget,
        # scale the gains down so the prediction sits exactly AT the limit and
        # the frame is still sent -- decelerating within budget, never tripping.
        # Only a feedforward alone beyond the limit is a real fault.
        estimate = kp * (q_des - q) + s['kd'] * (dq_des - dq) + ff
        scale = 1.
        if abs(estimate) > s['torque_estimate_limit_nm'] + 1e-9:
            if abs(ff) > s['torque_estimate_limit_nm']:
                raise RuntimeError(f'升降前馈力矩 {ff:.2f} Nm 超限')
            margin = s['torque_estimate_limit_nm'] - abs(ff)
            rest = kp * (q_des - q) + s['kd'] * (dq_des - dq)
            scale = max(0., margin / abs(rest)) if abs(rest) > 1e-9 else 0.
            estimate = ff + rest * scale
        cmd = (self.id, kp * scale, s['kd'] * scale, q_des, dq_des, ff)
        return cmd, {**row, 'state': self.state, 'request': self.request, 'allowed': allowed,
                     'position_rad': self.position, 'target_velocity_rad_s': dq_des, 'kp': kp,
                     'target_rad': q_des, 'feedforward_nm': ff, 'estimated_torque_nm': estimate}

    def status(self, enabled):
        travel = (self.position - self.start_position) * self.s['up_sign'] if self.row is not None else None
        return {'configured': True, 'enabled': enabled, 'state': self.state if enabled else 'disabled',
                'message': self.message if enabled else '升降未使能（失能时会缓慢下滑）',
                'travel_deg': math.degrees(travel) if travel is not None else None,
                'velocity_deg_s': math.degrees(self.row['velocity_rad_s'] * self.s['up_sign']) if self.row else None,
                'torque_nm': self.row['torque_feedback_nm'] if self.row else None}
