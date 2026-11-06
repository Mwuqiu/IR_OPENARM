"""键盘遥操作：双臂末端 6 自由度增量控制，作为 VR 包的替代输入源。

不另起控制链：每条臂模拟一只"握把常按"的手柄，在固定单位参考系（即机器人
底座系：+X 前、+Y 左、+Z 上）下发送与 Quest 完全同格式的位姿包。下游的离合、
工作空间上限、目标滤波、IK、速度/加速度限制、不可达暂停以及真机的双臂整帧
校验全部原样复用。

键位（人体工学：双手各守本侧主键区，左右镜像，同一手指同一含义）::

    左手 → 左臂                  右手 → 右臂
      Q 下   W 前   E 上           U 下   I 前   O 上
      A 左   S 后   D 右           J 左   K 后   L 右
    按住 Shift：同一个键变成绕底座轴旋转（工具上端/前端朝按键方向倾、转）
      Q 左转 W 前倾 E 右转         U 左转 I 前倾 O 右转
      A 左倾 S 后仰 D 右倾         J 左倾 K 后仰 L 右倾

    回车 开始/恢复跟随   空格 立即保持（任何时候）   1/2/3 步长 细/中/粗
    0 回准备姿态 / 9 回零位（仅保持时）   Esc / Ctrl+C 退出（真机即失能）

真机标准流程（零位上电）：本地回车授权 → 0 回准备姿态（关节在软限位外时
先自动慢速回区）→ 回车跟随 → 键盘操作 → 空格保持 → 9 回零位 → Esc 失能。

设计要点：
- Shift 是"按住才生效"的准模式，松开即回到平移，不需要记忆当前模式。
- 每次按键是一个增量步（按住时由系统自动重复）。目标与实际末端之间有"牵引绳"
  上限：顶到关节极限/不可达时继续按不会累积超前量，反向一按立即响应。
- 位移相对离合原点受 max_translation_m 约束；空闲时自动重新锚定原点（等价于
  VR 的松握再握），所以可以一步步走出更大范围。
- 终端自动重复只重复最后按住的那个键：同时按住两侧只有一侧连续动，双臂同时
  动作请交替点按。
"""
import math
import os
from pathlib import Path
import select
import sys
import uuid

import mujoco
import numpy as np

from .vr_core import DualArmVR, rotation_step, rotation_vector

SIDES = ('left', 'right')
IDENTITY_BASIS = np.eye(3).tolist()

# 小写=平移（轴, 符号）；大写(Shift)=绕轴旋转。旋转符号按"上端/前端朝按键方向"：
# 绕+Y 使 +Z 转向 +X（前倾），绕+X 使 +Z 转向 -Y（右倾），绕+Z 使 +X 转向 +Y（左转）。
_CLUSTER = {
    # key: (translation axis, sign, rotation axis, sign)
    'w': (0, +1, 1, +1),   # 前 / 前倾
    's': (0, -1, 1, -1),   # 后 / 后仰
    'a': (1, +1, 0, -1),   # 左 / 左倾
    'd': (1, -1, 0, +1),   # 右 / 右倾
    'e': (2, +1, 2, -1),   # 上 / 右转
    'q': (2, -1, 2, +1),   # 下 / 左转
}
_MIRROR = {'w': 'i', 's': 'k', 'a': 'j', 'd': 'l', 'e': 'o', 'q': 'u'}

KEYMAP = {}
for _key, (_ta, _ts, _ra, _rs) in _CLUSTER.items():
    for _side, _k in (('left', _key), ('right', _MIRROR[_key])):
        KEYMAP[_k] = (_side, 'translate', _ta, _ts)
        KEYMAP[_k.upper()] = (_side, 'rotate', _ra, _rs)

STEPS = {  # 级别: (平移 m, 旋转 rad)
    1: (.001, math.radians(.5)),
    2: (.004, math.radians(2.)),
    3: (.010, math.radians(5.)),
}
STEP_NAMES = {1: '细', 2: '中', 3: '粗'}
AXIS_NAMES = 'XYZ'

KEY_CARD = """\
 左手 → 左臂                    右手 → 右臂
   Q 下   W 前   E 上             U 下   I 前   O 上
   A 左   S 后   D 右             J 左   K 后   L 右
 按住 Shift：同一键变旋转（上端/前端朝按键方向倾、转）
   Q 左转 W 前倾 E 右转           U 左转 I 前倾 O 右转
   A 左倾 S 后仰 D 右倾           J 左倾 K 后仰 L 右倾
 回车 开始/恢复跟随  空格 立即保持  1/2/3 步长 细/中/粗  Esc 退出
 0 回准备姿态  9 回零位（0/9 仅在保持时有效）
 方向以机器人底座为准（站在机器人身后看）。请切换英文输入法并关闭 Caps Lock。"""


def teleop_config_path():
    """vr_config.json + teleop scene: repo sim/ when developing (live edits and
    installed TCP calibration), else the copy shipped as package data."""
    from .paths import data_path, sim_dir
    base = sim_dir()
    if base is not None and (base / 'vr_config.json').exists():
        return base / 'vr_config.json'
    return Path(str(data_path('sim', 'vr_config.json')))


def make_keyboard_sim(config_path=None, from_zero=False, **kwargs):
    """DualArmVR in the identity reference frame expected by KeyboardTeleop.

    from_zero: start both arms at the joint zero pose, holding, so a simulation
    rehearses the real power-on sequence (0 -> ready, Enter -> follow).
    """
    overrides = dict(kwargs.pop('config_overrides', None) or {})
    overrides.update(reference_mode='fixed', reference_basis=IDENTITY_BASIS)
    kwargs.setdefault('task', 'teleop')
    sim = DualArmVR(config_path or teleop_config_path(), config_overrides=overrides, **kwargs)
    if from_zero:
        for a in sim.arms.values():
            sim.data.qpos[a['q']] = 0.
        mujoco.mj_forward(sim.model, sim.data)
        sim.release()
        sim.mode = 'hold'
    return sim


def parse_keys(data):
    """Terminal bytes -> key tokens. Escape sequences (arrows etc.) are dropped;
    a lone ESC and Ctrl+C/Ctrl+D map to 'quit'. Focus reports (CSI I / CSI O,
    enabled by TerminalKeys) become 'focus_in' / 'focus_out'."""
    text = data.decode('utf-8', errors='ignore') if isinstance(data, bytes) else data
    keys, i = [], 0
    while i < len(text):
        ch = text[i]
        if ch == '\x1b':
            if i + 1 < len(text) and text[i + 1] in '[O':
                # CSI: ESC [ params(0-9;?) final(0x40-0x7e); SS3: ESC O final.
                # A truncated/garbled sequence must not swallow later keys.
                j = i + 2
                if text[i + 1] == '[':
                    while j < len(text) and text[j] in '0123456789;?':
                        j += 1
                    if j == i + 2 and j < len(text) and text[j] in 'IO':
                        keys.append('focus_in' if text[j] == 'I' else 'focus_out')
                i = j + 1 if j < len(text) and 0x40 <= ord(text[j]) <= 0x7e else j
                continue
            keys.append('quit')
        elif ch in '\x03\x04':
            keys.append('quit')
        elif ch in '\r\n':
            keys.append('enter')
        elif ch == ' ':
            keys.append('space')
        elif ch.isprintable():
            keys.append(ch)
        i += 1
    return keys


class TerminalKeys:
    """cbreak terminal (no echo, no line buffering; Ctrl+C still raises).

    Also turns on xterm focus reporting so the operator can be told live
    whether keystrokes are reaching this terminal.
    """
    FOCUS_ON, FOCUS_OFF = b'\x1b[?1004h', b'\x1b[?1004l'

    def __init__(self, stream=None):
        self.stream = stream or sys.stdin
        self.fd = None
        self.saved = None

    def __enter__(self):
        import termios
        import tty
        if not self.stream.isatty():
            raise RuntimeError('键盘遥操作需要交互式终端')
        self.fd = self.stream.fileno()
        self.saved = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)
        self._control(self.FOCUS_ON)
        return self

    def _control(self, sequence):
        out = sys.__stdout__
        if out is not None and out.isatty():
            os.write(out.fileno(), sequence)

    def read(self, timeout=0.):
        ready, _, _ = select.select([self.fd], [], [], timeout)
        return parse_keys(os.read(self.fd, 1024)) if ready else []

    def __exit__(self, *exc):
        import termios
        self._control(self.FOCUS_OFF)
        if self.saved is not None:
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.saved)
        return False


class KeyboardTeleop:
    """Turns key events into VR-format packets for one DualArmVR kinematics/plant.

    ``sim`` is the DualArmVR instance the packets are fed to (simulation plant or
    the hardware backend's kinematics). ``last_action`` returns the backend's
    latest action result so rejected mode changes are reported to the operator.
    """
    def __init__(self, sim, last_action=None, *, leash_m=.02, leash_rad=math.radians(8.),
                 reanchor_idle_s=.4, reanchor_fraction=.5, settle_m=.003,
                 settle_rad=math.radians(1.)):
        if sim.fixed_basis is None or not np.allclose(sim.fixed_basis, np.eye(3)):
            raise ValueError('keyboard teleop requires the identity fixed reference (make_keyboard_sim)')
        self.sim = sim
        self.last_action = last_action or (lambda: sim.last_action)
        self.session = 'keyboard-' + uuid.uuid4().hex[:12]
        self.sequence = 0
        self.stamp = 0.
        self.level = 2
        self.following = False
        self.awaiting_vr = None
        self.phase = dict.fromkeys(SIDES, 'off')   # off -> arming -> on
        self.position = {s: np.zeros(3) for s in SIDES}
        self.rotation = {s: np.eye(3) for s in SIDES}
        self.last_key = dict.fromkeys(SIDES, -math.inf)
        self.leash_m, self.leash_rad = leash_m, leash_rad
        self.reanchor_idle_s, self.reanchor_fraction = reanchor_idle_s, reanchor_fraction
        self.settle_m, self.settle_rad = settle_m, settle_rad
        self.reanchors = 0
        self.last_pressed = (None, -math.inf)
        self.terminal_focus = None          # None=unknown (no focus reports yet)
        self.wrong_window_at = -math.inf    # last key that landed in the sim window
        self.previous_mode = sim.mode
        self.pending_request = None
        self.message = ('按 0 回准备姿态，到位后按回车开始跟随。' if sim.mode == 'hold'
                        else '按回车开始跟随。')

    # ---- operator input -------------------------------------------------
    def _action(self, name):
        self.sequence += 1
        self.pending_request = f'{self.session}-{name}-{self.sequence}'
        return {'session': self.session, 'action': name, 'request_id': self.pending_request}

    def handle(self, key, now):
        """Apply one key; returns action packets to send before the pose packet."""
        if key in ('focus_in', 'focus_out'):
            self.terminal_focus = key == 'focus_in'
            return []
        self.terminal_focus = True          # a key arrived here, so we have focus
        self.last_pressed = (key, now)
        if key == 'enter':
            self.following = True
            for s in SIDES:
                self.phase[s] = 'arming'
            if self.sim.mode != 'vr':
                self.awaiting_vr = now
                self.message = '请求进入跟随…'
                return [self._action('vr')]
            self.message = '跟随中。'
            return []
        if key == 'space':
            self.following = False
            self.awaiting_vr = None
            for s in SIDES:
                self.phase[s] = 'off'
            self.message = '已保持。按回车恢复跟随。'
            return [self._action('hold')]
        if key in ('1', '2', '3'):
            self.level = int(key)
            t, r = STEPS[self.level]
            self.message = f'步长：{STEP_NAMES[self.level]}（{t*1000:g}mm / {math.degrees(r):g}°）'
            return []
        if key in ('0', '9'):
            name = '准备姿态' if key == '0' else '零位'
            if self.following:
                self.message = f'回{name}前先按空格保持。'
                return []
            self.message = f'请求回{name}…（空格可随时停下）'
            return [self._action('ready' if key == '0' else 'zero')]
        if key in KEYMAP:
            return self._move(key, now)
        if key != 'quit':
            self.message = f'未定义按键 {key!r}（确认英文输入法、Caps Lock 关闭）'
        return []

    def _move(self, key, now):
        side, kind, axis, sign = KEYMAP[key]
        name = ('左臂' if side == 'left' else '右臂')
        a = self.sim.arms[side]
        if not self.following:
            self.message = '未在跟随：按回车开始。'
            return []
        if self.phase[side] != 'on' or not a['engaged'] or a['origin'] is None:
            self.message = f'{name}尚未接管，稍候再按。'
            return []
        target_p, target_r = self.target(side)
        step_m, step_rad = STEPS[self.level]
        if kind == 'translate':
            target_p = target_p + sign * step_m * np.eye(3)[axis]
            self.message = f'{name} 平移 {"+-"[sign < 0]}{AXIS_NAMES[axis]} {step_m*1000:g}mm'
        else:
            target_r = rotation_step(sign * np.eye(3)[axis], step_rad) @ target_r
            self.message = f'{name} 绕{AXIS_NAMES[axis]} {"+-"[sign < 0]}{math.degrees(step_rad):g}°'
        self._set_target(side, target_p, target_r)
        self.last_key[side] = now
        return []

    # ---- target <-> virtual controller ---------------------------------
    def target(self, side):
        """Robot-frame TCP target implied by the virtual controller pose."""
        p0, r0, tp, tr = self.sim.arms[side]['origin']
        scale = self.sim.config['position_scale']
        return tp + (self.position[side] - p0) * scale, self.rotation[side] @ r0.T @ tr

    def _set_target(self, side, target_p, target_r):
        p0, r0, tp, tr = self.sim.arms[side]['origin']
        actual_p, actual_r = self.sim.tcp(side)
        # Leash: never lead the measured TCP by more than one bounded stretch.
        lead = target_p - actual_p
        n = np.linalg.norm(lead)
        if n > self.leash_m:
            target_p = actual_p + lead * (self.leash_m / n)
        # Stay inside the clutch workspace the VR core would clip to anyway.
        cap = .9 * self.sim.config['max_translation_m']
        reach = target_p - tp
        n = np.linalg.norm(reach)
        if n > cap:
            target_p = tp + reach * (cap / n)
        rv = rotation_vector(target_r @ actual_r.T)
        angle = np.linalg.norm(rv)
        if angle > self.leash_rad:
            target_r = rotation_step(rv, self.leash_rad) @ actual_r
        scale = self.sim.config['position_scale']
        self.position[side] = p0 + (target_p - tp) / scale
        self.rotation[side] = target_r @ tr.T @ r0

    # ---- outgoing stream ------------------------------------------------
    def _maybe_reanchor(self, side, now):
        a = self.sim.arms[side]
        if (self.phase[side] != 'on' or not a['engaged'] or a['origin'] is None
                or now - self.last_key[side] < self.reanchor_idle_s):
            return False
        target_p, target_r = self.target(side)
        tp = a['origin'][2]
        if np.linalg.norm(target_p - tp) < self.reanchor_fraction * self.sim.config['max_translation_m']:
            return False
        actual_p, actual_r = self.sim.tcp(side)
        settled = (np.linalg.norm(target_p - actual_p) < self.settle_m
                   and np.linalg.norm(rotation_vector(target_r @ actual_r.T)) < self.settle_rad)
        return settled

    def _mode_changed(self, before, mode):
        if not (before.startswith('moving_') and mode == 'hold'):
            return
        # Only trust last_action when it describes THIS transition: a failed
        # transition is recorded under its own name, while e.g. a recovery
        # leaves an older, unrelated action result in place.
        name = before[len('moving_'):]
        result = self.last_action() or {}
        if result.get('action') == name and result.get('ok') is False:
            self.message = result.get('message') or '姿态未到位，已保持。'
        elif name == 'ready':
            self.message = '已到准备姿态：按回车开始跟随。'
        elif name == 'zero':
            self.message = '已回零位：可按 Esc 退出（真机即失能）。'
        elif name == 'recover':
            self.message = '已回到工作区间，接着去准备姿态…'

    def packet(self, now):
        """The pose packet for this control cycle (send every cycle: heartbeat)."""
        mode = self.sim.mode
        if self.pending_request is not None:
            result = self.last_action() or {}
            if result.get('id') == self.pending_request:
                self.pending_request = None
                if result.get('ok') is False:
                    self.message = '未执行：' + (result.get('message') or '后端拒绝')
        if mode != self.previous_mode:
            self._mode_changed(self.previous_mode, mode)
            self.previous_mode = mode
        if self.awaiting_vr is not None:
            if mode == 'vr':
                self.awaiting_vr = None
                self.message = '跟随中。'
            elif now - self.awaiting_vr > 1.:
                self.awaiting_vr = None
                self.following = False
                result = self.last_action() or {}
                self.message = '未能进入跟随：' + (result.get('message') or f'当前模式 {mode}')
        elif self.following and mode != 'vr':
            self.following = False
            self.message = f'后端已转为 {mode}（保护或断流）。按回车恢复跟随。'
        controls = {}
        for s in SIDES:
            grip = False
            if self.following:
                if self.phase[s] == 'arming':
                    # Entering VR resets the clutch; the arming release must be
                    # accepted in vr mode, so only advance once it is active.
                    if mode == 'vr':
                        self.phase[s] = 'on'
                elif self._maybe_reanchor(s, now):
                    self.reanchors += 1        # one released frame recaptures the origin
                else:
                    grip = True
            else:
                self.phase[s] = 'off'
            quat = np.empty(4)
            mujoco.mju_mat2Quat(quat, self.rotation[s].ravel())
            controls[s] = {'position': self.position[s].tolist(), 'quaternion': np.roll(quat, -1).tolist(),
                           'grip': grip, 'trigger': 0., 'tracking_valid': True}
        self.sequence += 1
        self.stamp = max(now, self.stamp + 1e-6)
        return {'session': self.session, 'sequence': self.sequence, 'sample_time_s': self.stamp,
                'reference_epoch': 0, 'controllers': controls}

    def status_line(self):
        t, r = STEPS[self.level]
        arms = []
        for s in SIDES:
            a = self.sim.arms[s]
            pause = a.get('tracking_pause')
            state = (f'暂停({pause["reason"]})' if pause else '跟随' if a['engaged']
                     else '待接管' if self.following else '保持')
            arms.append(('左 ' if s == 'left' else '右 ') + state)
        return (f'[{self.sim.mode}] 步长{STEP_NAMES[self.level]} {t*1000:g}mm/{math.degrees(r):g}° | '
                + ' '.join(arms) + f' | {self.message}')
