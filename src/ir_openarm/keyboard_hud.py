"""MuJoCo 窗口角落里的键盘操作说明 + 实时状态（中文，PIL 渲染后贴图）。

键帽图与实际键盘位置一致：大字=平移，紫色小字=按住 Shift 的旋转。刚按下的键
高亮约 0.4 秒（绿=平移，紫=旋转），用来核对"按键 ↔ 机械臂动作"。

渲染只依赖一个可 JSON 序列化的状态字典（hud_state），因此同一张面板既能在
仿真窗口里直接画，也能由真机的只读镜像进程从日志里读出来画。
"""
import math
from pathlib import Path

import mujoco
import numpy as np

from .keyboard_teleop import KEYMAP, STEP_NAMES, STEPS, SIDES

FONT_CANDIDATES = (
    '/System/Library/Fonts/Hiragino Sans GB.ttc',
    '/System/Library/Fonts/STHeiti Medium.ttc',
    '/System/Library/Fonts/STHeiti Light.ttc',
    '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
    '/usr/share/fonts/opentype/noto-cjk/NotoSansCJK-Regular.ttc',
)
# Physical layout of each hand's cluster (rows top -> bottom).
CLUSTERS = {'left': (('q', 'w', 'e'), ('a', 's', 'd')),
            'right': (('u', 'i', 'o'), ('j', 'k', 'l'))}
TRANSLATE_LABEL = {(0, 1): '前', (0, -1): '后', (1, 1): '左', (1, -1): '右', (2, 1): '上', (2, -1): '下'}
ROTATE_LABEL = {(1, 1): '前倾', (1, -1): '后仰', (0, -1): '左倾', (0, 1): '右倾', (2, 1): '左转', (2, -1): '右转'}
MODE_LABEL = {'hold': '保持', 'gravity': '重力补偿', 'disabled': '已失能', 'enabling': '使能渐入',
              'moving_ready': '回准备姿态中', 'moving_zero': '回零中', 'moving_recover': '回工作区间中'}
HIGHLIGHT_S = .4
WRONG_WINDOW_S = 3.

MINT, PURPLE, TEXT, MUTED, WARN = '#8ce5c3', '#b9a2ff', '#eef5f8', '#94a5b8', '#ffcc80'


def key_labels(key):
    _, _, axis, sign = KEYMAP[key]
    _, _, raxis, rsign = KEYMAP[key.upper()]
    return TRANSLATE_LABEL[(axis, sign)], ROTATE_LABEL[(raxis, rsign)]


def _arm_label(teleop, side):
    a = teleop.sim.arms[side]
    pause = a.get('tracking_pause')
    if pause:
        return {'ik': '暂停：目标不可达', 'workspace': '暂停：超出范围',
                'speed': '暂停：速度偏高', 'joint_range': '暂停：关节边界'}.get(pause.get('reason'), '暂停')
    return '跟随' if a['engaged'] else '待接管' if teleop.following else '保持'


def _finite(value):
    return value if math.isfinite(value) else None


def hud_state(teleop, title='仿真'):
    """JSON-safe snapshot of everything the panel shows."""
    mode = teleop.sim.mode
    following = mode == 'vr' and teleop.following
    if mode == 'vr':
        label = '跟随中' if teleop.following else '待命 · 按回车开始跟随'
    else:
        label = MODE_LABEL.get(mode, mode)
    key, stamp = teleop.last_pressed
    return {'title': title, 'mode_label': label, 'following': following, 'level': teleop.level,
            'arms': {s: _arm_label(teleop, s) for s in SIDES}, 'message': teleop.message,
            'last_key': key, 'last_key_s': _finite(stamp) if key is not None else None,
            'terminal_focus': teleop.terminal_focus, 'wrong_window_s': _finite(teleop.wrong_window_at)}


def focus_banner(state, now):
    """(text, fg, bg) telling the operator where keystrokes go."""
    wrong = state.get('wrong_window_s')
    if wrong is not None and 0 <= now - wrong <= WRONG_WINDOW_S:
        return '按到了仿真窗口（无效）：请点终端窗口再按', TEXT, '#7a2630'
    if state.get('terminal_focus') is True:
        return '终端在前台：可以按键', '#102b22', MINT
    if state.get('terminal_focus') is False:
        return '终端不在前台：先点一下终端窗口再按键', '#2b1d06', WARN
    return '按键请在终端窗口输入（不是本窗口）', '#2b1d06', WARN


class KeyboardHud:
    def __init__(self, font_path=None):
        from PIL import ImageFont  # optional dependency: the 'sim' extra
        self._font = ImageFont
        self.font_path = font_path or next((p for p in FONT_CANDIDATES if Path(p).exists()), None)
        self.fonts = {}
        self.last_update = -math.inf
        self.last_key = None

    def font(self, size):
        if size not in self.fonts:
            self.fonts[size] = (self._font.truetype(self.font_path, size) if self.font_path
                                else self._font.load_default(size=size))
        return self.fonts[size]

    def render(self, state, now, width=600):
        from PIL import Image, ImageDraw
        s = width / 600
        px = lambda v: max(1, round(v * s))
        f_title, f_body, f_small = self.font(px(24)), self.font(px(19)), self.font(px(15))
        f_cap, f_cap_t = self.font(px(26)), self.font(px(19))
        margin, line = px(16), px(30)
        cap_w, cap_h, gap = px(82), px(76), px(7)
        cluster_w = 3 * cap_w + 2 * gap
        banner_h = px(38)
        height = margin * 2 + line * 4 + banner_h + px(10) + px(30) + 2 * cap_h + gap + px(14) + line * 3
        image = Image.new('RGB', (width, height), '#101a26')
        draw = ImageDraw.Draw(image)
        fit = lambda text, font, room: text if draw.textlength(text, font=font) <= room else fit(text[:-1], font, room)
        draw.rounded_rectangle((1, 1, width - 2, height - 2), radius=px(10), outline='#436173', width=2)
        y = margin
        draw.text((margin, y), '键盘双臂遥操作 · ' + state['title'], font=f_title, fill=MINT); y += line + px(4)
        text, fg, bg = focus_banner(state, now)
        draw.rounded_rectangle((margin, y, width - margin, y + banner_h), radius=px(6), fill=bg)
        draw.text((margin + px(10), y + px(7)), fit(text, f_body, width - 2 * margin - px(20)), font=f_body, fill=fg)
        y += banner_h + px(10)
        t, r = STEPS[state['level']]
        draw.text((margin, y), fit(f"{state['mode_label']}  ·  步长 {STEP_NAMES[state['level']]} "
                                   f'{t * 1000:g}mm / {math.degrees(r):g}°', f_body, width - 2 * margin),
                  font=f_body, fill=MINT if state['following'] else WARN); y += line
        draw.text((margin, y), '左臂 ' + state['arms']['left'] + '      右臂 ' + state['arms']['right'],
                  font=f_body, fill=TEXT); y += line
        draw.text((margin, y), fit('最近：' + state['message'], f_small, width - 2 * margin),
                  font=f_small, fill=MUTED); y += line
        key, stamp = state.get('last_key'), state.get('last_key_s')
        fresh = key is not None and stamp is not None and 0 <= now - stamp <= HIGHLIGHT_S
        for side, x0, title in (('left', margin, '左手 → 左臂'), ('right', width - margin - cluster_w, '右手 → 右臂')):
            draw.text((x0, y), title, font=f_body, fill=TEXT)
            for row, keys in enumerate(CLUSTERS[side]):
                for col, k in enumerate(keys):
                    x = x0 + col * (cap_w + gap)
                    yy = y + px(30) + row * (cap_h + gap)
                    hit_t, hit_r = fresh and key == k, fresh and key == k.upper()
                    fill = '#214738' if hit_t else '#2c2350' if hit_r else '#1b2837'
                    outline = MINT if hit_t else PURPLE if hit_r else '#33475a'
                    draw.rounded_rectangle((x, yy, x + cap_w, yy + cap_h), radius=px(8), fill=fill,
                                           outline=outline, width=px(3) if hit_t or hit_r else 1)
                    tl, rl = key_labels(k)
                    draw.text((x + px(9), yy + px(6)), k.upper(), font=f_cap, fill=TEXT)
                    draw.text((x + cap_w - px(9) - draw.textlength(tl, font=f_cap_t), yy + px(9)), tl,
                              font=f_cap_t, fill=MINT)
                    draw.text((x + px(9), yy + cap_h - px(24)), rl, font=f_small, fill=PURPLE)
        y += px(30) + 2 * cap_h + gap + px(14)
        draw.text((margin, y), '绿字=平移    紫字=按住 Shift 旋转（上端/前端朝该方向）', font=f_small, fill=MUTED); y += line
        draw.text((margin, y), '回车 开始/恢复跟随    空格 立即保持    Esc 退出', font=f_body, fill=TEXT); y += line
        draw.text((margin, y), fit('1/2/3 步长    0 回准备姿态    9 回零位（0/9 仅保持时）', f_body, width - 2 * margin),
                  font=f_body, fill=TEXT)
        return image

    def update(self, viewer, state, now, period=.1):
        key = (state.get('last_key_s'), state.get('terminal_focus'), state.get('wrong_window_s'),
               state.get('mode_label'), state.get('message'))
        if now - self.last_update < period and key == self.last_key:
            return
        viewport = viewer.viewport
        if viewport is None or viewport.width < 100 or viewport.height < 100:
            return
        # Viewport is in framebuffer pixels (2x on Retina).
        width = min(760, max(460, int(viewport.width * .30)), max(100, viewport.width - 20))
        image = self.render(state, now, width)
        if image.height > viewport.height - 20:
            ratio = (viewport.height - 20) / image.height
            image = image.resize((max(1, round(image.width * ratio)), max(1, round(image.height * ratio))))
        viewer.set_texts((mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPRIGHT, 'Keyboard', ''))
        viewer.set_images([self.placed(viewport, image)])
        self.last_update = now
        self.last_key = key

    @staticmethod
    def placed(viewport, image):
        """Top-left corner placement. Same depth-state workaround as sim/vr_hud.py:
        callers must issue set_texts before set_images so drawPixels is not culled."""
        rect = mujoco.MjrRect(viewport.left + 10, viewport.bottom + viewport.height - image.height - 10,
                              image.width, image.height)
        return rect, np.asarray(image)
