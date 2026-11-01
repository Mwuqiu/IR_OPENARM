"""Explicit horizontal forward calibration for simulation WebXR input."""
import math
from collections import deque
import numpy as np


class HeadingCalibration:
    def __init__(self, method='motion'):
        if method not in ('motion', 'neutral', 'head'):
            raise ValueError('unknown calibration method')
        self.method = method
        self.key = None
        self.sequence = self.stamp = None
        self.latest = None
        self.start_position = None
        self.basis = None
        self.candidate = None
        self.samples = deque()
        self.collecting_since = None
        self.message = ''

    def ingest(self, packet, now):
        key = (packet['session'], packet.get('reference_epoch', 0))
        changed = self.key is not None and self.key != key
        if key != self.key:
            self.key = key
            self.sequence = self.stamp = None
            self.latest = self.start_position = self.basis = None
            self.candidate = self.collecting_since = None
            self.samples.clear()
        sequence, stamp = packet.get('sequence'), packet.get('sample_time_s')
        if (type(sequence) is not int or sequence < 0 or type(stamp) not in (int, float)
                or not math.isfinite(stamp)
                or self.sequence is not None and (sequence <= self.sequence or stamp <= self.stamp)):
            return changed
        self.sequence, self.stamp = sequence, stamp
        self.latest = None
        try:
            from ir_openarm.vr_core import pose
            controls = packet['controllers']
            positions = {s: pose(controls[s])[0] for s in ('left', 'right')}
            if any(controls[s].get('grip') is not False for s in ('left', 'right')):
                self.samples.clear()
                return changed
            self.latest = (now, positions['right'].copy())
            if self.collecting_since is not None:
                self._sample(positions, packet.get('head'), now)
        except (KeyError, ValueError, TypeError) as exc:
            self.samples.clear()
            if self.collecting_since is not None:
                self.message = '等待有效追踪：'+str(exc)
        return changed

    def position(self, now):
        if self.latest is None or not 0 <= now-self.latest[0] <= .3:
            raise ValueError('需要新鲜的双手追踪，且两侧握把均松开。')
        return self.latest[1]

    def begin(self, now):
        start = self.position(now).copy()
        self.start_position = start
        self.basis = None
        self.candidate = None
        self.message = ''
        if self.method != 'motion':
            self.samples.clear()
            self.collecting_since = now

    def _sample(self, positions, head, now):
        from ir_openarm.vr_core import pose
        if now-self.collecting_since > 6:
            self.collecting_since = None
            self.message = '采样未通过，请双手等高、肩宽分开并静止后重试。'
            return
        left, right = positions['left'], positions['right']
        baseline = left-right
        width = np.linalg.norm(baseline[[0, 2]])
        if not .2 <= width <= .85 or abs(baseline[1]) > .10:
            self.samples.clear()
            self.message = '双手需在身前等高、约肩宽分开（20–85厘米），不要交叉。'
            return
        if self.method == 'head':
            if not isinstance(head, dict):
                raise ValueError('请戴正头显并平视前方')
            _, rotation = pose(head)
            forward = rotation @ np.array([0., 0., -1.])
            forward[1] = 0
            if np.linalg.norm(forward) < .5:
                raise ValueError('请戴正头显并平视前方')
            forward /= np.linalg.norm(forward)
        else:
            baseline[1] = 0
            left_axis = baseline/width
            forward = np.cross(left_axis, [0., 1., 0.])
        self.samples.append((now, left.copy(), right.copy(), forward))
        while len(self.samples) > 1 and now-self.samples[1][0] >= 1.0:
            self.samples.popleft()
        if len(self.samples) < 30 or now-self.samples[0][0] < 1.0:
            self.message = '保持双手静止，正在采样1秒…'
            return
        positions_all = np.array([[s[1], s[2]] for s in self.samples])
        deviations = np.linalg.norm(positions_all-np.median(positions_all, axis=0), axis=2)
        forwards = np.array([s[3] for s in self.samples])
        mean = forwards.mean(axis=0)
        if np.linalg.norm(mean) < .5:
            self.message = '朝向变化过大，请重新站定。'
            return
        mean /= np.linalg.norm(mean)
        spread = np.max(np.arccos(np.clip(forwards@mean, -1, 1)))
        if np.max(deviations) > .015 or spread > math.radians(3):
            self.message = '手或朝向仍在移动，请再保持静止1秒。'
            return
        up = np.array([0., 1., 0.])
        self.candidate = np.stack([mean, np.cross(up, mean), up])
        self.collecting_since = None
        self.message = '采样通过。确认朝向后只进入目标预览，机械臂不跟随。'

    def finish(self, now):
        if self.method != 'motion':
            self.position(now)
            if self.candidate is None:
                raise ValueError(self.message or '请先完成静止采样。')
            self.basis = self.candidate.copy()
            self.start_position = None
            return self.basis.copy()
        if self.start_position is None:
            raise ValueError('请先点击“记录起点”。')
        delta = self.position(now)-self.start_position
        forward = delta.copy()
        forward[1] = 0
        distance = np.linalg.norm(forward)
        if not .08 <= distance <= .5 or abs(delta[1]) > .5*distance:
            raise ValueError('请从起点水平向前移动15–20厘米；不能主要上下移动。')
        forward /= distance
        up = np.array([0., 1., 0.])
        self.basis = np.stack([forward, np.cross(up, forward), up])
        self.start_position = None
        return self.basis.copy()

    def status(self):
        return {'aligned': self.basis is not None,
                'method': self.method, 'message': self.message,
                'stage': 'aligned' if self.basis is not None else 'candidate' if self.candidate is not None else 'sampling' if self.collecting_since is not None else 'move_forward' if self.start_position is not None and self.method=='motion' else 'needs_start',
                'candidate_basis': self.candidate.tolist() if self.candidate is not None else None,
                'basis': self.basis.tolist() if self.basis is not None else None}
