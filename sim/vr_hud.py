"""Chinese status overlay inside the MuJoCo viewport, independent of web panels."""
from pathlib import Path
import io

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def hud_lines(status):
    c = status.get('control', {})
    calibration = status.get('input', {}).get('calibration', {})
    live = status.get('continuous', {})
    arms = live.get('arms', {})
    warning = any(a.get('state') == 'unreachable' for a in arms.values())
    active = any(a.get('state') == 'tracking' for a in arms.values())
    if status.get('startup', {}).get('active'):
        title = '准备姿态 · 请稍候'
        detail = '双臂平滑就位，随后自动校准'
    elif not calibration.get('aligned'):
        title = '首次校准 · 双臂保持'
        detail = calibration.get('message') or '双手等高分开、松握静止约1秒'
    elif warning:
        title = '目标受限 · 查看下方原因'
        detail = '朝向已锁定 · 将目标移回可达区域'
    elif c.get('mode') == 'disabled':
        title, detail = '已失能', '电脑控制台恢复使能'
    elif c.get('mode') == 'hold':
        title, detail = '已暂停 · 双臂保持', live.get('notice', '请先松开握把')
    elif any(not a.get('valid') for a in arms.values()):
        title, detail = '追踪缺失 · 丢失侧保持', '请让头显摄像头看见两只手柄'
    else:
        title = '拖动中 · 连续跟随' if active else '就绪 · 松握保持'
        detail = '朝向已锁定 · 不需要重复校准'
    lines = [(title, '#ff9990' if warning else '#8ce5c3'), (detail, '#bccadb')]
    for side, label in [('left', '左'), ('right', '右')]:
        arm = arms.get(side, {})
        color = '#ff9990' if arm.get('state') == 'unreachable' else '#edf3fa'
        lines.append((label+'手：'+arm.get('message', '等待输入'), color))
        opening = arm.get('gripper_opening', 0)*100
        hint = '扳机已接管' if arm.get('trigger_ready') else '接管前先松扳机'
        lines.append((f'  夹爪开度 {opening:.0f}% · {hint}', '#bccadb'))
        check = arm.get('check', {})
        if arm.get('state') == 'unreachable' and 'position_mm' in check:
            lines.append((f"  求解残差 {check['position_mm']:.1f} mm / {check['rotation_deg']:.1f}°", '#ffb4a5'))
    task = status.get('task')
    if task:
        state = {'success':'已放入篮子','held':'双指接触辅助夹持中','fallen':'方块掉落 · 按电脑 R 重置','ready':'未夹住 · 对准后逐渐扣扳机'}[task['state']]
        lines.append(('方块：'+state, '#8ce5c3' if task['held_by'] or task['success'] else '#ffcc80'))
        lines.append(('电脑 R：重置方块（先松双握把）', '#bccadb'))
    lines += [('控制点：夹爪两指中间', '#bccadb'),
              ('握把按住跟随 / 松开保持', '#8ce5c3'),
              ('食指扳机：扣下闭合 / 松开张开', '#8ce5c3'),
              ('A/B/X/Y 无动作 · 电脑 C 重新校准', '#8fa1b4')]
    return lines


class VRHud:
    def __init__(self):
        fonts = [Path('/System/Library/Fonts/STHeiti Light.ttc'),
                 Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')]
        self.font_path = next((p for p in fonts if p.exists()), None)
        self.last_update = -1.
        self.camera_cache = {}
        self.camera_stamp = None

    def render(self, status, width=440):
        scale = width/440
        size = max(14, round(19*scale))
        font = ImageFont.truetype(str(self.font_path), size) if self.font_path else ImageFont.load_default(size=size)
        measure = ImageDraw.Draw(Image.new('RGB', (1, 1)))
        margin = round(16*scale)
        rows = []
        for text, color in hud_lines(status):
            line = ''
            for char in text:
                if line and measure.textlength(line+char, font=font) > width-2*margin:
                    rows.append((line, color));line = ''
                line += char
            rows.append((line, color))
        line_h = round(29*scale)
        image = Image.new('RGB', (width, len(rows)*line_h+2*margin), '#101a26')
        draw = ImageDraw.Draw(image)
        draw.rounded_rectangle((1, 1, width-2, image.height-2), radius=round(10*scale), outline='#436173', width=2)
        for index, (text, color) in enumerate(rows):
            draw.text((margin, margin+index*line_h), text, font=font, fill=color)
        return image

    def camera_panels(self, viewport, frames, timestamp, now, error=None):
        """Decode each snapshot once; blank stale views instead of freezing them."""
        if timestamp != self.camera_stamp:
            self.camera_stamp=timestamp;self.camera_cache={}
            for name in ('left_wrist','right_wrist'):
                if name in frames:
                    try:
                        with Image.open(io.BytesIO(frames[name])) as frame:
                            self.camera_cache[name]=frame.convert('RGB')
                    except (OSError,ValueError):
                        pass
        width=max(80,min(560,int(viewport.width*.27),int(viewport.height*.36*4/3)))
        bar=max(20,round(width*.075));height=round(width*.75)
        font=ImageFont.truetype(str(self.font_path),max(12,round(bar*.62))) if self.font_path else ImageFont.load_default()
        fresh=timestamp is not None and 0<=now-timestamp<=.5 and not error
        panels=[]
        for side,label in [('left','左夹爪'),('right','右夹爪')]:
            name=side+'_wrist';panel=Image.new('RGB',(width,height+bar),'#101a26')
            available=fresh and name in self.camera_cache
            if available:panel.paste(self.camera_cache[name].resize((width,height)),(0,bar))
            draw=ImageDraw.Draw(panel)
            text=label+(' · 实时' if available else ' · 画面暂不可用')
            draw.text((8,2),text,font=font,fill='#8ce5c3' if available else '#ffb4a5')
            if not available:draw.text((10,bar+15),'等待相机画面' if not error else '相机异常',font=font,fill='#bccadb')
            x=viewport.left+10 if side=='left' else viewport.left+viewport.width-width-10
            panels.append((mujoco.MjrRect(x,viewport.bottom+10,width,height+bar),np.asarray(panel)))
        return panels

    def update(self, viewer, status, now, camera_frames=None, camera_timestamp=None, camera_error=None,
               wrist_cameras=False):
        if now-self.last_update < .1:
            return
        viewport = viewer.viewport
        if viewport is None or viewport.width < 100 or viewport.height < 100:
            return
        # MuJoCo viewports use framebuffer pixels on Retina displays.
        width = min(720, max(580, int(viewport.width*.30)))
        width = min(width, max(100, viewport.width-20))
        image = self.render(status, width)
        if image.height > viewport.height-20:
            ratio = (viewport.height-20)/image.height
            image = image.resize((max(1, round(image.width*ratio)), max(1, round(image.height*ratio))))
        rect = mujoco.MjrRect(viewport.left+viewport.width-image.width-10,
                             viewport.bottom+viewport.height-image.height-10,
                             image.width, image.height)
        # With both native sidebars hidden, the 3-D render leaves depth testing
        # enabled. A native text overlay establishes 2-D render state before
        # the Chinese image overlay, otherwise drawPixels can be depth-culled.
        viewer.set_texts((mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPRIGHT, 'VR', ''))
        images=[(rect, np.asarray(image))]
        if wrist_cameras:
            images+=self.camera_panels(viewport,camera_frames or {},camera_timestamp,now,camera_error)
        viewer.set_images(images)
        self.last_update = now
