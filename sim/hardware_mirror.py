"""Read-only hardware log -> feedback model and successfully sent joint targets.

No serial/CAN imports, no physics stepping, no command channel to the controller.
"""
import argparse
import json
from pathlib import Path
import time

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from target_gizmos import draw_vr_command

ROOT = Path(__file__).resolve().parents[1]
SIDES = ('left', 'right')


class LogTail:
    def __init__(self, path):
        self.file = Path(path).open('rb')
        self.pending = b''

    def read(self):
        self.pending += self.file.read(1024*1024)
        lines = self.pending.split(b'\n')
        self.pending = lines.pop()
        result = []
        for line in lines:
            if line:
                result.append(json.loads(line))
        return result

    def close(self):
        self.file.close()


class MirrorState:
    def __init__(self):
        self.metadata = None
        self.feedback = None
        self.targets = None
        self.vr_command = None
        self.command_time = None
        self.mode = 'waiting'
        self.ended = False
        self.grippers = None
        self.keyboard = None  # latest keyboard-teleop HUD state, if that entry point is driving

    def consume(self, row):
        kind = row.get('kind')
        if kind == 'keyboard_hud':
            self.keyboard = row['state']
        elif kind == 'mirror_model':
            self.metadata = row
            self.grippers = row.get('gripper_calibration')
        elif kind == 'sample':
            # This event is emitted ONLY after all dual-arm CAN writes succeed.
            self.feedback = row['arms']
            self.mode = row['mode']
            self.targets = row['arms'] if self.mode != 'gravity' else None
            self.vr_command = row.get('vr_command') if self.mode == 'vr' else None
            self.command_time = row['monotonic_s']
        elif kind in ('preflight', 'enable', 'mirror_feedback'):
            self.feedback = row['frames']
            self.targets = None
            self.vr_command = None
            self.mode = 'disabled' if kind != 'enable' else 'enabling'
        elif kind == 'disable':
            self.targets = None
            self.vr_command = None
            self.mode = 'fault' if row.get('fault') else 'disabled'
            if len(row.get('disabled_feedback', {})) == 2:
                self.feedback = row['disabled_feedback']
        elif kind == 'action' and row.get('result', {}).get('ok'):
            # A mode request is not evidence that a new position was sent.
            self.targets = None
            self.vr_command = None
        elif kind == 'end':
            self.targets = None
            self.vr_command = None
            self.ended = True
            self.mode = 'ended'

    def feedback_age(self, now):
        if self.feedback is None:
            return float('inf')
        return max(now-float(self.feedback[s][str(i)]['feedback_monotonic_s'])
                   for s in SIDES for i in range(1,8))

    def _fresh(self, now):
        return (not self.ended and 0 <= self.feedback_age(now) <= .5 and
                self.command_time is not None and 0 <= now-self.command_time <= .5)

    def target_visible(self, now):
        return self.targets is not None and self._fresh(now)

    def command_visible(self, now):
        return (self.vr_command is not None and self.mode == 'vr' and
                self._fresh(now) and
                any(self.vr_command.get(side) is not None for side in SIDES))


class MirrorScene:
    def __init__(self, metadata):
        self.metadata_demo=metadata.get('demo') is True
        self.model = mujoco.MjModel.from_xml_path(metadata['model_path'])
        # Slight transparency keeps the command skeleton visible when tracking
        # closely overlaps the measured arm.
        for gid in range(self.model.ngeom):
            body=self.model.body(int(self.model.geom_bodyid[gid])).name
            if body.startswith(('openarm_left_', 'openarm_right_')):
                self.model.geom_rgba[gid,:]=[.7,.75,.8,.55]
        self.actual = mujoco.MjData(self.model)
        self.target = mujoco.MjData(self.model)
        self.joints = {s:[self.model.joint(f'openarm_{s}_joint{i}').id for i in range(1,8)] for s in SIDES}
        self.q = {s:self.model.jnt_qposadr[j] for s,j in self.joints.items()}
        self.tcp = {s:self.model.body(f'openarm_{s}_ee_base_link').id for s in SIDES}
        self.tools = metadata['tcp_frames']
        self.have_feedback = False
        self.show_target = False
        self.show_vr_command = False
        self.vr_commands = {}
        self.errors = {}

    def tool(self, side, data):
        info=self.tools[side];bid=self.tcp[side]
        r=data.xmat[bid].reshape(3,3)
        return data.xpos[bid]+r@np.array(info['position_m']), r@np.array(info['rotation'])

    def update(self, state, now):
        self.show_target = state.target_visible(now)
        self.show_vr_command = state.command_visible(now)
        self.vr_commands = state.vr_command if self.show_vr_command else {}
        if state.feedback is None:
            return
        self.have_feedback = True
        for side in SIDES:
            rows=state.feedback[side]
            q=np.array([rows[str(i)]['q_rad'] for i in range(1,8)],dtype=float)
            if not np.isfinite(q).all():raise ValueError('nonfinite feedback')
            self.actual.qpos[self.q[side]]=q
            goal=np.array([state.targets[side][str(i)]['target_rad'] for i in range(1,8)]) if self.show_target else q
            if not np.isfinite(goal).all():raise ValueError('nonfinite target')
            self.target.qpos[self.q[side]]=goal
            if state.grippers and '8' in rows:
                cal=state.grippers['arms'][side]
                for data,angle in [(self.actual,rows['8']['angle_rad']),
                                   (self.target,state.targets[side]['8']['target_rad'] if self.show_target else rows['8']['angle_rad'])]:
                    opening=float(np.clip((angle-cal['closed_rad'])/(cal['open_rad']-cal['closed_rad']),0,1))
                    for i in (1,2):
                        jid=self.model.joint(f'openarm_{side}_finger_joint{i}').id
                        lo,hi=self.model.jnt_range[jid]
                        data.qpos[self.model.jnt_qposadr[jid]]=opening*(hi if abs(hi)>abs(lo) else lo)
        mujoco.mj_forward(self.model,self.actual)
        mujoco.mj_forward(self.model,self.target)
        self.errors={s:float(np.linalg.norm(self.tool(s,self.actual)[0]-self.tool(s,self.target)[0])*1000) for s in SIDES}

    def draw(self, scene, clear=True):
        if clear:scene.ngeom=0
        if not self.show_target and not self.show_vr_command:return
        def add(kind,p,color,label=''):
            if scene.ngeom>=scene.maxgeom:return None
            g=scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(g,kind,np.array([.009]*3),np.array(p),np.eye(3).ravel(),np.array(color,dtype=np.float32))
            g.label=label;scene.ngeom+=1
            return g
        if self.show_target:
            for side in SIDES:
                p,r=self.tool(side,self.target)
                points=[self.target.xanchor[j].copy() for j in self.joints[side]]+[p]
                for a,b in zip(points,points[1:]):
                    if np.linalg.norm(a-b)<1e-6:continue
                    g=add(mujoco.mjtGeom.mjGEOM_CAPSULE,a,[.1,.9,1.,.85])
                    if g is not None:mujoco.mjv_connector(g,mujoco.mjtGeom.mjGEOM_CAPSULE,.006,a,b)
                for point in points:add(mujoco.mjtGeom.mjGEOM_SPHERE,point,[.1,.9,1.,1.])
                for i,color in enumerate(([1,.15,.1,1],[.1,1,.2,1],[.2,.4,1,1])):
                    g=add(mujoco.mjtGeom.mjGEOM_ARROW,p,color)
                    if g is not None:mujoco.mjv_connector(g,mujoco.mjtGeom.mjGEOM_ARROW,.005,p,p+.1*r[:,i])
                add(mujoco.mjtGeom.mjGEOM_LABEL,p+[0,0,.12],[.2,1,1,1],side.upper()+' SENT')
        if self.show_vr_command:
            actual={side:self.tool(side,self.actual) for side in SIDES}
            draw_vr_command(scene,self.vr_commands,actual)

    def panel(self,state,now):
        age=state.feedback_age(now)
        mode={'hold':'保持','vr':'遥操作','gravity':'重力拖动','strong':'全力矩保持','disabled':'已失能','fault':'故障停止','ended':'控制已结束','enabling':'使能渐入',
              'moving_ready':'前往准备姿态','moving_zero':'回零位','moving_recover':'回工作区间','moving_route':'示教路径'}.get(state.mode,state.mode)
        freshness='反馈实时' if 0<=age<=.5 else '反馈过期 · 画面冻结'
        title='离线示例 · ' if self.metadata_demo else '真机同步 · '
        lines=[title+mode, freshness,
               '灰色模型：编码器反馈姿态','亮色 RGB轴：VR指令；暗色 RGB轴：实际TCP']
        if self.show_target:
            lines += [f"左 TCP 偏差 {self.errors['left']:.1f} mm   右 {self.errors['right']:.1f} mm"]
            for side,label in [('left','左'),('right','右')]:
                p,_=self.tool(side,self.target)
                lines.append(label+'目标 XYZ：'+' / '.join(f'{v:.3f}' for v in p)+' m')
        else:lines.append('当前无有效位置目标显示')
        lines += ['坐标：机器人模型基座系','仅显示，不发送运动命令']
        if not state.grippers:lines.append('夹爪开度未接入反馈')
        elif state.feedback is None or any('8' not in state.feedback[s] for s in SIDES):
            lines.append('夹爪反馈暂不可用')
        from ir_openarm.fonts import find_cjk_font
        font_path=find_cjk_font()
        font=ImageFont.truetype(font_path,18) if font_path else ImageFont.load_default()
        image=Image.new('RGB',(440,24*len(lines)+24),'#101a26');draw=ImageDraw.Draw(image)
        for i,line in enumerate(lines):draw.text((12,10+i*24),line,font=font,fill='#72e5f4' if i in (0,3) else '#edf3fa')
        return image


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--log',type=Path,required=True)
    args=parser.parse_args()
    state=MirrorState();tail=LogTail(args.log)
    try:
        deadline=time.monotonic()+10
        while state.metadata is None:
            for row in tail.read():state.consume(row)
            if time.monotonic()>deadline:raise RuntimeError('no mirror model metadata')
            time.sleep(.02)
        scene=MirrorScene(state.metadata)
        from mujoco import viewer
        # Separate drawing data even inside this read-only process: native
        # resets cannot overwrite the latest received encoder snapshot.
        display=mujoco.MjData(scene.model)
        hud=None;wrong_window=[None];keyboard_view=False
        def stray_key(keycode):
            # Read-only window: keys typed here never reach the controller.
            wrong_window[0]=time.monotonic()
        with viewer.launch_passive(scene.model,display,show_left_ui=False,show_right_ui=False,
                                   key_callback=stray_key) as window:
            window.cam.lookat[:]=[.2,0,.4];window.cam.distance=1.7
            window.cam.azimuth=20;window.cam.elevation=-30
            while window.is_running():
                start=time.monotonic()
                for row in tail.read():state.consume(row)
                if hud is None and state.keyboard is not None:
                    from ir_openarm.keyboard_hud import KeyboardHud
                    hud=KeyboardHud()
                if hud is not None and not keyboard_view:
                    # Same rear view as the keyboard simulation: W/I into the
                    # screen, A/J to screen-left.
                    window.cam.azimuth,window.cam.elevation,window.cam.distance=0,-40,1.5
                    window.cam.lookat[:]=[.3,0,.4];keyboard_view=True
                scene.update(state,start)
                with window.lock():
                    mujoco.mj_copyData(display,scene.model,scene.actual)
                    scene.draw(window.user_scn)
                panel=scene.panel(state,start);vp=window.viewport
                if vp is not None and vp.width>100 and vp.height>100:
                    scale=min(1.,(vp.width-20)/panel.width,(vp.height-20)/panel.height)
                    if scale<1:panel=panel.resize((int(panel.width*scale),int(panel.height*scale)))
                    images=[(mujoco.MjrRect(vp.left+vp.width-panel.width-10,vp.bottom+vp.height-panel.height-10,panel.width,panel.height),np.asarray(panel))]
                    if hud is not None and state.keyboard is not None:
                        keyboard=dict(state.keyboard)
                        if wrong_window[0] is not None:
                            keyboard['wrong_window_s']=max(keyboard.get('wrong_window_s') or wrong_window[0],wrong_window[0])
                        width=min(760,max(460,int(vp.width*.30)),max(100,vp.width-panel.width-40))
                        card=hud.render(keyboard,start,width)
                        if card.height>vp.height-20:
                            ratio=(vp.height-20)/card.height
                            card=card.resize((max(1,round(card.width*ratio)),max(1,round(card.height*ratio))))
                        images.append(hud.placed(vp,card))
                    window.set_texts((mujoco.mjtFont.mjFONT_NORMAL,mujoco.mjtGridPos.mjGRID_TOPRIGHT,'MIRROR',''))
                    window.set_images(images)
                window.sync()
                time.sleep(max(0,1/30-(time.monotonic()-start)))
    finally:tail.close()


if __name__=='__main__':main()
