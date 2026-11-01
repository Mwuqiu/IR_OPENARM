"""Bounded single-joint PD search; recommendations are local and never auto-applied."""
import copy
import math

import numpy as np

from .identification import IDS


def trajectory(t, amplitude, period):
    """Two opposite smooth excursions, each starting/ending at rest at the origin."""
    if t < 0 or t >= period:
        return 0., 0.
    half = period / 2
    sign = 1 if t < half else -1
    local = t if t < half else t-half
    w = 2*math.pi/half
    return sign*amplitude*(1-math.cos(w*local))/2, sign*amplitude*w*math.sin(w*local)/2


def metrics(samples, motion_s, requested_hz):
    if len(samples) < 20:
        raise ValueError('有效采样不足，不能推荐参数')
    ts = np.array([s['t'] for s in samples])
    if not np.isfinite(ts).all() or np.any(np.diff(ts) <= 0):
        raise ValueError('采样时序无效')
    if ts[0] > .2 or ts[-1] < motion_s+1.8 or np.max(np.diff(ts)) > .2:
        raise ValueError('轨迹/停止段采样不完整，不推荐参数')
    if len(ts)/(ts[-1]-ts[0]) < .6*requested_hz:
        raise ValueError('实测采样率不足，停止整定')
    moving = [s for s in samples if s['t'] < motion_s]
    stopped = [s for s in samples if s['t'] >= motion_s+1]
    if not moving or not stopped:
        raise ValueError('缺少运动或停止段')
    error = np.degrees([s['q']-s['target'] for s in moving])
    vel_error = np.degrees([s['dq']-s['target_dq'] for s in moving])
    # Uniform periodic commands; abort on large packet gaps above, and report rate.
    rms = float(np.sqrt(np.mean(error**2)))
    velocity_rms = float(np.sqrt(np.mean(vel_error**2)))
    stop_speed = float(np.sqrt(np.mean([s['dq']**2 for s in stopped])))
    overshoot = math.degrees(max(0., max(s['q'] for s in moving)-max(s['target'] for s in moving),
                                min(s['target'] for s in moving)-min(s['q'] for s in moving)))
    return {'rms_deg': rms, 'max_error_deg': float(np.max(np.abs(error))),
            'trajectory_envelope_overshoot_deg': overshoot,
            'velocity_error_rms_deg_s': velocity_rms,
            'stop_velocity_rms_rad_s': stop_speed,
            'stop_error_deg': float(np.mean(np.abs(np.degrees([s['q']-s['target'] for s in stopped])))),
            'peak_command_estimate_nm': float(max(abs(s['torque']) for s in samples)),
            'observed_hz': float(len(ts)/(ts[-1]-ts[0])), 'n': len(samples),
            'score': rms + .08*velocity_rms + 5*stop_speed + .5*overshoot}


class AutoTuneProgram:
    """Baseline + four nearby candidates + held-out baseline/winner comparison."""
    def __init__(self, config, axis=4, log=None):
        if axis not in IDS:
            raise ValueError('axis must be 1..7')
        self.log = log or (lambda message: print(message, flush=True))
        self.config = copy.deepcopy(config)
        self.axis = axis
        self.base = (float(config['kp'][axis-1]), float(config['kd'][axis-1]))
        kp, kd = self.base
        # Keep the search local. Failed safety checks abort the entire run.
        self.candidates = [self.base, (kp*.8, kd), (min(150., kp*1.2), kd),
                           (kp, kd*.75), (kp, min(10., kd*1.25))]
        self.amplitude = math.radians(3)
        self.results = []
        self.samples = []
        self.current = -1
        self.selected = None
        self.durations = [19.]*5 + [17.]*2
        self.duration_s = sum(self.durations)
        self.finished = False

    def description(self):
        return {'name': 'bounded_pd_search_v1', 'axis': self.axis,
                'candidates': self.candidates, 'duration_s': self.duration_s,
                'search_amplitude_deg': 3, 'validation_amplitude_deg': 2,
                'integral_gain': 0, 'gravity_fixed': True,
                'recommendation_scope': 'single pose/payload, local trajectory only'}

    def prepare(self, session, start):
        spec = session.model[self.axis]
        for sign in (-1, 1):
            spec.check(start[self.axis]+sign*self.amplitude, session.safety.limit_margin_rad)
        self.hz = self.config['requested_hz']

    def _finish_trial(self):
        if self.current < 0:
            return
        m = metrics(self.samples, 12. if self.current < 5 else 10., self.hz)
        result = {'trial': self.current, 'kind': 'search' if self.current < 5 else 'validation',
                  'kp': self.gains[0], 'kd': self.gains[1], 'metrics': m}
        self.results.append(result)
        self.log(f'本组完成：RMS={m["rms_deg"]:.3f}°，最大误差={m["max_error_deg"]:.3f}°，'
              f'停止段速度RMS={m["stop_velocity_rms_rad_s"]:.4f} rad/s')

    def step(self, session, frame, start, t):
        target, velocity = dict(start), dict.fromkeys(IDS, 0.)
        cursor = 0.
        index = len(self.durations)
        for j, duration in enumerate(self.durations):
            if t < cursor+duration:
                index = j
                break
            cursor += duration
        if index != self.current and not self.finished:
            self._finish_trial()
            if self.current >= 0 and index != self.current+1:
                raise RuntimeError('控制时序跨过试验，停止整定')
            self.samples = []
            self.current = index
            if index >= len(self.durations):
                self.finished = True
                self.log('搜索及独立轨迹复测完成。恢复原参数保持，先承托，再按回车失能。')
            else:
                if index == 5:
                    self.selected = min(self.results[:5], key=lambda r: r['metrics']['score'])
                self.gains = self.candidates[index] if index < 5 else (
                    self.base if index == 5 else (self.selected['kp'], self.selected['kd']))
                self.log(f'[{index+1}/7] {"搜索" if index < 5 else "独立轨迹复测"} '
                      f'J{self.axis} Kp={self.gains[0]:.3f}, Kd={self.gains[1]:.3f}；'
                      '运动阶段不要接触机械臂。')
        if self.finished:
            session.kp[self.axis], session.kd[self.axis] = self.base
            return target, velocity
        self.local_t = t-cursor
        motion_s = 12. if index < 5 else 10.
        local = self.local_t
        blend = min(1., max(0., local/2)) if local < 3+motion_s+2 else max(0., 1-(local-(3+motion_s+2))/2)
        blend = .5*(1-math.cos(math.pi*blend))
        session.kp[self.axis] = self.base[0]+blend*(self.gains[0]-self.base[0])
        session.kd[self.axis] = self.base[1]+blend*(self.gains[1]-self.base[1])
        offset, speed = trajectory(local-3, self.amplitude if index < 5 else math.radians(2), motion_s)
        target[self.axis] += offset
        velocity[self.axis] = speed
        return target, velocity

    def observe(self, t, phase, rows):
        if phase != 'record' or self.finished or self.current < 0:
            return
        motion_s = 12. if self.current < 5 else 10.
        measured_t = self.local_t-3
        if 0 <= measured_t <= motion_s+2:
            r = rows[str(self.axis)]
            self.samples.append({'t': measured_t, 'q': r['q_rad'], 'dq': r['dq_rad_s'],
                                 'target': r['target_rad'], 'target_dq': r['target_velocity_rad_s'],
                                 'torque': r['command_estimate_nm']})
        # Add trial identity to the full, automatically persisted joint log.
        rows[str(self.axis)]['autotune_trial'] = self.current

    def report(self):
        if not self.finished or len(self.results) != 7:
            raise ValueError('整定未完整结束，不能输出推荐')
        before, after = self.results[5]['metrics'], self.results[6]['metrics']
        improved = (self.selected['trial'] != 0 and
                    after['score'] < .95*before['score'] and
                    before['rms_deg']-after['rms_deg'] >= .02 and
                    after['max_error_deg'] <= before['max_error_deg']+.2 and
                    after['trajectory_envelope_overshoot_deg'] <= before['trajectory_envelope_overshoot_deg']+.2 and
                    after['stop_velocity_rms_rad_s'] <= before['stop_velocity_rms_rad_s']+.01)
        chosen = (self.selected['kp'], self.selected['kd']) if improved else self.base
        config = copy.deepcopy(self.config)
        config['kp'][self.axis-1], config['kd'][self.axis-1] = chosen
        return {'status': 'local_candidate' if improved else 'keep_baseline',
                'auto_applied': False, 'axis': self.axis, 'ki': 0,
                'description': self.description(), 'results': self.results,
                'candidate_config': config,
                'limitation': 'Single pose and fixed payload; requires other-pose validation. Not a free-drag tuning result.'}
