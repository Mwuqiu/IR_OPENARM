"""Simulation-only staged bimanual targets: edit handles, then execute once."""
import copy
import math
import numpy as np
import mujoco
from ir_openarm.vr_core import DualArmVR, pose, rotation_vector
from joint_trajectory import JointTransition
from ir_openarm.tracking_probe import Clearance


class PreviewDualArmVR(DualArmVR):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.heading_calibration is None or self.task is not None:
            raise ValueError('preview_execute requires calibrated reference and empty teleop scene')
        self.hand_key = None
        self.hand_sequence = self.hand_stamp = None
        self.hand_state = {s: {'valid':False, 'grip':False, 'released':False, 'anchor':None} for s in self.arms}
        self.preview_targets = {s: tuple(v.copy() for v in self.tcp(s)) for s in self.arms}
        self.preview_revision = 0
        self.preview_validation = {'accepted':False, 'reasons':['先完成朝向校准。']}
        self.validated_revision = -1
        self.last_validation = -math.inf
        self.clearance = Clearance(self)
        self.plan_targets = None
        self.path_scan = None
        self.path_progress = 0
        self.execution_result = None
        self.execution_message = ''
        self.last_input_grips_released = -math.inf
        if self.startup is None:
            self.mode = 'hold'

    def reset_targets(self):
        self.preview_targets = {s: tuple(v.copy() for v in self.tcp(s)) for s in self.arms}
        self.preview_revision += 1
        for hand in self.hand_state.values():
            hand.update(anchor=None, released=False)
        self.validated_revision = -1
        self.execution_result = None
        self.last_input_grips_released = -math.inf

    def allowed_actions(self):
        if self.mode == 'checking':
            return ['status','hold','stop','disable']
        actions = super().allowed_actions()
        actions = [a for a in actions if a not in ('vr','gravity','zero','reset_task')]
        if self.enabled and self.startup is None:
            actions += ['calibrate_head','calibrate_neutral']
            if self.heading_calibration is not None and self.heading_calibration.basis is not None:
                actions += ['preview_mode','preview_reset','preview_execute','yaw_left','yaw_right']
        return actions

    def connection_lost(self):
        super().connection_lost()
        self.path_scan = None
        if hasattr(self, 'hand_state'):
            for hand in self.hand_state.values():
                hand.update(anchor=None, released=False, valid=False)
            self.last_input_grips_released = -math.inf
            self.execution_message = '输入中断，已保持；不会自动继续执行。'

    def control_action(self, action, request_id=None, now=None):
        if request_id is not None and request_id in self.action_history:
            return
        special = {'calibrate_head','calibrate_neutral','preview_mode','preview_reset',
                   'preview_execute','yaw_left','yaw_right'}
        if action not in special:
            super().control_action(action, request_id, now)
            if action == 'calibrate_finish' and self.last_action and self.last_action.get('ok'):
                self.reset_targets()
                self.mode = 'preview'
            if action in ('hold','stop','disable','calibrate_start'):
                self.path_scan = None
                for hand in self.hand_state.values():hand.update(anchor=None, released=False)
            return
        if request_id is not None:
            if not isinstance(request_id,str) or len(request_id)>128:raise ValueError('invalid request id')
            if request_id in self.action_history:return
            self.action_history.append(request_id)
        try:
            if action not in self.allowed_actions():
                raise ValueError('当前状态不能执行此操作。请先停止、完成校准。')
            if action.startswith('calibrate_'):
                if now is None:raise ValueError('需要实时采样。')
                self.release();self.mode='hold'
                self.heading_calibration.method = 'head' if action=='calibrate_head' else 'neutral'
                self.heading_calibration.begin(now)
                self.fixed_basis = self.basis = None
            elif action in ('preview_mode','preview_reset'):
                self.release();self.mode='preview'
                self.last_input_grips_released=-math.inf
                for hand in self.hand_state.values():hand.update(anchor=None, released=False)
                if action=='preview_reset':self.reset_targets()
            elif action in ('yaw_left','yaw_right'):
                if now is None or now-self.last_receive>.3 or any(h['grip'] for h in self.hand_state.values()):
                    raise ValueError('请松开双握把后调整朝向。')
                # Fine adjustment, five degrees about robot Z. Preview resets so
                # an old target can never be executed under a new calibration.
                a=math.radians(5 if action=='yaw_left' else -5)
                r=np.array([[math.cos(a),-math.sin(a),0],[math.sin(a),math.cos(a),0],[0,0,1]])
                self.fixed_basis = r@self.fixed_basis
                self.heading_calibration.basis=self.fixed_basis.copy();self.basis=self.fixed_basis.copy()
                self.release();self.mode='preview';self.reset_targets()
            elif action=='preview_execute':
                self.execute_preview(now)
            self.last_action={'id':request_id,'action':action,'ok':True,'message':'已执行','time_s':self.data.time}
        except (ValueError, RuntimeError) as exc:
            self.last_action={'id':request_id,'action':action,'ok':False,'message':str(exc),'time_s':self.data.time}

    def accept(self, packet, now):
        if not isinstance(packet,dict) or not isinstance(packet.get('session'),str):raise ValueError('invalid packet')
        if 'action' in packet:
            self.control_action(packet['action'],packet.get('request_id'),now);return
        if self.mode in ('preview','checking','executing') and now-self.last_receive > self.config['input_timeout_s']:
            self.connection_lost()
        key=(packet['session'],packet.get('reference_epoch',0))
        if key!=self.hand_key:
            if self.hand_key is not None:self.connection_lost()
            self.hand_key=key;self.hand_sequence=self.hand_stamp=None
            self.reset_targets()
        sequence,stamp=packet.get('sequence'),packet.get('sample_time_s')
        if type(sequence) is not int or sequence<0 or type(stamp) not in (int,float) or not math.isfinite(stamp):raise ValueError('invalid input clock')
        if self.hand_sequence is not None and (sequence<=self.hand_sequence or stamp<=self.hand_stamp):
            self.dropped_input+=1
            return
        self.hand_sequence,self.hand_stamp=sequence,stamp
        # Base class consumes calibration and reference-change events, but must
        # never convert these preview packets into live arm commands.
        saved=self.mode;self.mode='hold' if saved in ('preview','checking','executing') else saved
        super().accept(packet,now)
        if saved in ('preview','checking','executing') and self.heading_calibration.basis is not None:
            self.mode=saved
        self.last_receive=now
        controls=packet.get('controllers',{})
        if not isinstance(controls,dict):raise ValueError('invalid controls')
        all_valid=True
        for side,hand in self.hand_state.items():
            c=controls.get(side)
            try:
                if not isinstance(c,dict) or type(c.get('grip')) is not bool:raise ValueError('missing hand/grip')
                p,r=pose(c)
            except (ValueError,TypeError,KeyError):
                hand.update(valid=False,grip=False,anchor=None,released=False)
                all_valid=False;continue
            hand.update(valid=True,grip=c.get('grip') is True)
            if not hand['grip']:
                hand.update(anchor=None,released=True)
                continue
            self.last_input_grips_released=-math.inf
            if self.mode!='preview' or not hand['released'] or self.fixed_basis is None:continue
            if hand['anchor'] is None:
                target=self.preview_targets[side]
                hand['anchor']=(p.copy(),r.copy(),target[0].copy(),target[1].copy())
            p0,r0,tp,tr=hand['anchor'];b=self.fixed_basis
            target=(tp+b@(p-p0)*self.config['position_scale'], b@r@r0.T@b.T@tr)
            if (np.linalg.norm(target[0]-self.preview_targets[side][0])>1e-6
                    or np.linalg.norm(target[1]-self.preview_targets[side][1])>1e-5):
                self.preview_targets[side]=target;self.preview_revision+=1
        if all_valid and all(not h['grip'] for h in self.hand_state.values()):
            if not math.isfinite(self.last_input_grips_released):self.last_input_grips_released=now
        else:self.last_input_grips_released=-math.inf
        if self.mode in ('checking','executing') and not all_valid:self.connection_lost()

    def validate_targets(self):
        reasons=[];joints={};errors={}
        for side,a in self.arms.items():
            target=self.preview_targets[side]
            if np.linalg.norm(target[0]-self.tcp(side)[0])>self.config.get('preview_max_step_m',.3):
                reasons.append(f'{side}: 目标距当前末端超过30厘米，请分步执行')
            seed=a['ik_seed'].copy();diagnostics=copy.deepcopy(a['diagnostics'])
            try:
                q=self.solve(side,target,iterations=100)
                err=dict(a['diagnostics']);joints[side]=q
            finally:
                a['ik_seed']=seed;a['diagnostics']=diagnostics
            errors[side]={'position_mm':err['ik_error_m']*1000,'rotation_deg':math.degrees(err['ik_error_rad'])}
            if err['ik_error_m']>.005 or err['ik_error_rad']>math.radians(3):reasons.append(f'{side}: 目标位置或姿态不可达')
            if np.any(q<a['limits'][:,0]+.035) or np.any(q>a['limits'][:,1]-.035):reasons.append(f'{side}: 太接近关节限位')
        d=mujoco.MjData(self.model);d.qpos[:]=self.data.qpos
        for side,q in joints.items():d.qpos[self.arms[side]['q']]=q
        mujoco.mj_forward(self.model,d)
        gap=self.clearance.minimum(d)
        if gap<.02:reasons.append('双臂目标的模型间隙不足20毫米')
        return {'accepted':not reasons,'reasons':reasons,'errors':errors,'clearance_m':gap},joints

    def execute_preview(self, now):
        if self.mode!='preview':raise ValueError('请先进入目标预览。')
        if (now is None or now-self.last_receive>.3 or not all(h['valid'] and not h['grip'] for h in self.hand_state.values())
                or not math.isfinite(self.last_input_grips_released) or now-self.last_input_grips_released<.15):
            raise ValueError('请保持双手可追踪，松开双握把并停稳后再按A。')
        if any(np.max(np.abs(self.data.qvel[a['dof']]))>.15 for a in self.arms.values()):raise ValueError('请等待机械臂停稳。')
        result,goals=self.validate_targets();self.preview_validation=result
        if not result['accepted']:raise ValueError('；'.join(result['reasons']))
        self.validated_revision = self.preview_revision
        self.plan_targets={s:tuple(v.copy() for v in target) for s,target in self.preview_targets.items()}
        self.execution_result=None
        self.path_scan=self.check_path(goals)
        self.path_progress=0
        self.release();self.mode='checking'
        for hand in self.hand_state.values():hand.update(anchor=None,released=False)
        self.execution_message='目标已锁定，正在检查双臂路径；B可取消。'

    def check_path(self, goals):
        """One collision sample per control cycle; the stop path stays responsive."""
        delta=max(np.max(np.abs(goals[s]-self.data.qpos[a['q']])) for s,a in self.arms.items())
        duration=max(1.,1.875*delta/self.config['max_joint_speed_rad_s'],math.sqrt((10/math.sqrt(3))*delta/self.config['max_joint_accel_rad_s2']))*1.001
        d=mujoco.MjData(self.model);d.qpos[:]=self.data.qpos
        starts={s:self.data.qpos[a['q']].copy() for s,a in self.arms.items()}
        previous=None;max_derivative=0.;gap=1.
        for index,u in enumerate(np.linspace(0,1,81)):
            h=10*u**3-15*u**4+6*u**5
            for s,a in self.arms.items():d.qpos[a['q']]=starts[s]+h*(goals[s]-starts[s])
            mujoco.mj_forward(self.model,d);gap=min(gap,self.clearance.minimum(d))
            points=np.array([self.tcp(s,d)[0] for s in self.arms])
            if previous is not None:max_derivative=max(max_derivative,float(np.max(np.linalg.norm(points-previous,axis=1)))*80)
            previous=points
            if gap<.02:raise ValueError('执行路径的模型间隙不足20毫米，目标保留但不移动。')
            self.path_progress=(index+1)/81
            yield
        if any(np.max(np.abs(self.data.qpos[a['q']]-starts[s]))>.001 for s,a in self.arms.items()):
            raise ValueError('路径检查期间机械臂发生位移，请保持停稳后重试。')
        if any(h['grip'] or not h['valid'] for h in self.hand_state.values()):
            raise ValueError('路径检查期间请保持双握把松开；再次按 A 执行。')
        duration=max(duration,max_derivative/.18*1.05)
        transition=JointTransition(self,duration,goals,'preview','preview')
        self.release();self.startup=transition;self.mode='executing'
        for hand in self.hand_state.values():hand.update(anchor=None,released=False)
        self.execution_message=f'执行已确认目标，预计{duration:.1f}秒；B或保持可停止。'

    def update(self, now, dt):
        if self.mode in ('preview','checking','executing') and now-self.last_receive>self.config['input_timeout_s']:self.connection_lost()
        super().update(now,dt)
        if self.mode=='checking' and self.path_scan is not None:
            try:
                next(self.path_scan)
            except StopIteration:
                self.path_scan=None
            except (ValueError, RuntimeError) as exc:
                self.path_scan=None;self.mode='preview'
                self.execution_message=str(exc)
                self.last_action={**(self.last_action or {}), 'ok':False, 'message':str(exc)}
        if self.mode=='preview' and self.preview_revision!=self.validated_revision and now-self.last_validation>=.25:
            self.preview_validation,_=self.validate_targets()
            self.validated_revision=self.preview_revision;self.last_validation=now

    def step(self, n=1):
        previous = self.startup
        super().step(n)
        if previous is not None and self.startup is None:
            if previous.name == 'preview':
                errors=self.actual_errors(self.plan_targets)
                reached=all(e['position_mm']<=5 and e['rotation_deg']<=3 for e in errors.values())
                self.execution_result={'reached':reached,'errors':errors}
                self.execution_message = ('双臂已到达确认目标。可再次编辑；A执行下一次，B保持。' if reached
                    else '轨迹已结束，但末端误差超出5毫米/3度；已保持，请检查目标。')
                for hand in self.hand_state.values():
                    hand.update(anchor=None, released=False)
            else:
                self.reset_targets()

    def actual_errors(self, targets=None):
        errors={}
        for side,(p,r) in (self.preview_targets if targets is None else targets).items():
            actual_p,actual_r=self.tcp(side)
            errors[side]={'position_mm':float(np.linalg.norm(p-actual_p)*1000),
                          'rotation_deg':float(np.linalg.norm(rotation_vector(r@actual_r.T))*180/math.pi)}
        return errors

    def status(self):
        result=super().status()
        result['input']['interaction_mode']='preview_execute'
        result['preview']={'revision':self.preview_revision,'validation':self.preview_validation,
            'validation_pending':self.validated_revision!=self.preview_revision,
            'actual_errors':self.actual_errors(),'execution_result':self.execution_result,
            'path_progress':self.path_progress,
            'message':self.execution_message,
            'hands':{s:{k:h[k] for k in ('valid','grip')} for s,h in self.hand_state.items()},
            'targets':{s:{'position_m':p.tolist(),'rotation':r.tolist()} for s,(p,r) in self.preview_targets.items()}}
        return result

    def trace(self):
        result=super().trace()
        for s,row in result.items():
            p,r=self.preview_targets[s]
            row['preview_target']={'position_m':p.tolist(),'rotation':r.tolist()}
            row['preview_revision']=self.preview_revision
        return result
