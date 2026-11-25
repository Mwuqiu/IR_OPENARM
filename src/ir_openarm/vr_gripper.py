"""Optional real ID8 control; per-side taught endpoints, no guessed calibration."""
import math
import time
from .vendor.damiao.DM_CAN import DM_variable
from .gripper_control import command

SIDES=('left','right')
DEFAULTS={'kp':40.,'kd':2.5,'speed_rad_s':.12,'accel_rad_s2':.4,
          'torque_limit_nm':.8,'tracking_error_rad':.15,'margin_rad':.01}


def validate_calibration(config):
    if not isinstance(config,dict) or config.get('schema')!=1 or not isinstance(config.get('arms'),dict) or set(config['arms'])!=set(SIDES):
        raise ValueError('夹爪需要左右各自的失能示教端点')
    for side in SIDES:
        row=config['arms'][side]
        if not isinstance(row,dict):raise ValueError(f'{side}: invalid gripper calibration')
        values=[row.get(k) for k in ('open_rad','closed_rad')]
        if not all(isinstance(v,(float,int)) and math.isfinite(v) and abs(v)<12.4 for v in values):
            raise ValueError(f'{side}: invalid gripper endpoints')
        if not .03<=abs(values[0]-values[1])<=2.:
            raise ValueError(f'{side}: gripper span outside commissioning bounds')
        identity=row.get('usb_identity')
        if row.get('side')!=side or not isinstance(identity,dict) or any(identity.get(k) is None for k in ('vid','pid','serial_number','location')):
            raise ValueError(f'{side}: missing calibration side/USB identity')
    return config


def checked_feedback(bus,expected):
    row=bus.status(8,timeout=.025)
    if row is None:raise RuntimeError('ID8 no fresh feedback')
    if row['state_code']!=expected:raise RuntimeError(f'ID8 state={row["state_code"]}, expected={expected}')
    if not all(isinstance(row.get(k),(float,int)) and math.isfinite(row[k]) for k in
               ('angle_rad','velocity_rad_s','torque_feedback_nm','feedback_monotonic_s')):
        raise RuntimeError('ID8 invalid feedback')
    age=time.monotonic()-row['feedback_monotonic_s']
    if not 0<=age<=.1:raise RuntimeError('ID8 stale feedback')
    return row


class VRGrippers:
    def __init__(self,sessions,calibration):
        self.calibration=validate_calibration(calibration)
        self.sessions=sessions
        self.rows={}
        self.targets={}
        self.velocity={side:0. for side in SIDES}
        self.armed={side:False for side in SIDES}
        self.activated={side:False for side in SIDES}
        self.paused={side:None for side in SIDES}
        self.stalled_s={side:0. for side in SIDES}
        self.progress_q={side:None for side in SIDES}
        self.rejected_feedback={}
        self.contact_hold={side:False for side in SIDES}
        self.feedback_over_budget={side:False for side in SIDES}
        self.settings=dict(DEFAULTS)
        self.strong=None     # {'kp','kd','budget'}: strength test, wide limits, no stall/lag pauses
        self.route_angle={side:None for side in SIDES}   # raw replay: recorded gripper angle to follow
        self.route_goal={side:None for side in SIDES}   # 'open'/'closed' while a taught route drives the gripper
        self.missing={}                       # side -> monotonic time feedback first went missing
        self.lost={side:False for side in SIDES}
        self.carried={side:False for side in SIDES}
        self.warnings={side:{} for side in SIDES}
        self.loss_s=.4
        self.on_event=None
        self.squeeze_rad=.08   # route closing aims this far past the taught closed endpoint

    def preflight(self):
        for side,s in self.sessions.items():
            found=s.bus.inspect(8)
            if not found.get('connected') or 8 not in s.bus.known:raise RuntimeError(f'{side}: ID8 inspect failed')
            s.bus.verify_model_limits(8)
            mode=s.bus.read_param(8,DM_variable.CTRL_MODE)
            if mode is None or int(mode)!=1:raise RuntimeError(f'{side}: ID8 requires MIT mode')
            self.read_side(side,0)
        self.capture()

    def event(self,kind,**kw):
        if self.on_event:self.on_event(kind,**kw)

    def read_side(self,side,expected,validate_motion=True,tolerate=False):
        try:row=checked_feedback(self.sessions[side].bus,expected)
        except RuntimeError as exc:
            if not (tolerate and side in self.rows):raise RuntimeError(f'{side}: {exc}') from exc
            # Clamp-at-limit: the gripper is auxiliary and does not justify
            # dropping the arms. Carry the last row; after loss_s stop commanding
            # this gripper (its motor keeps its last MIT frame) and report.
            now=time.monotonic();since=self.missing.setdefault(side,now)
            self.carried[side]=True
            if now-since>self.loss_s and not self.lost[side]:
                self.lost[side]=True
                self.event('gripper_feedback_lost',side=side,missing_s=now-since,error=str(exc))
            return self.rows[side]
        self.carried[side]=False
        self.missing.pop(side,None)
        if self.lost[side]:
            self.lost[side]=False
            self.rows[side]=row
            self.targets[side]=row['angle_rad'];self.velocity[side]=0.   # re-capture, no stale target
            self.armed[side]=False;self.activated[side]=False;self.paused[side]=None
            self.event('gripper_feedback_restored',side=side)
        if not validate_motion:
            # Disable acknowledgement checks fresh feedback and state only.
            # A coasting motor outside the working interval can still be off.
            self.rows[side]=row
            return row
        cal=self.calibration['arms'][side]
        lo,hi=sorted((cal['open_rad'],cal['closed_rad']))
        # Range and speed are observations (targets are clamped into the taught
        # interval and the torque budget bounds the effort), never a stop.
        self.warnings[side]={'outside_taught_range':not lo-.02<=row['angle_rad']<=hi+.02,
                             'overspeed':abs(row['velocity_rad_s'])>.5}
        self.feedback_over_budget[side]=abs(row['torque_feedback_nm'])>self.settings['torque_limit_nm']+.2
        if self.feedback_over_budget[side]:
            limit=self.settings['torque_limit_nm']+.2
            self.rejected_feedback[side]=dict(row,measured_torque_limit_nm=limit,
                previous_target_rad=self.targets.get(side))
            # This threshold is a software budget observation, not a driver
            # overcurrent fault. Keep bounded commands; report the actual load.
        self.rows[side]=row
        return row

    def route_reached(self,side,tol=math.radians(3.)):
        goal=self.route_goal[side]
        if goal is None:return True
        cal=self.calibration['arms'][side];row=self.rows[side]
        want=cal['open_rad'] if goal=='open' else cal['closed_rad']
        if goal=='closed' and self.contact_hold[side]:return True   # stopped on an object: that IS closed
        return abs(row['angle_rad']-want)<=tol

    def capture(self):
        for side,row in self.rows.items():
            self.targets[side]=row['angle_rad'];self.velocity[side]=0.;self.armed[side]=False;self.activated[side]=False
            self.paused[side]=None
            self.stalled_s[side]=0.;self.progress_q[side]=row['angle_rad']
            self.contact_hold[side]=False
            self.route_goal[side]=None
            self.route_angle[side]=None
        self.strong=None

    def prepare(self,side,mode,arm,dt,ramp):
        c=self.settings;row=self.rows[side];q=row['angle_rad']
        old=self.targets[side]
        if self.lost[side] or self.carried[side]:
            # No fresh feedback this cycle: do not compute from stale data.
            return None,{**row,'target_rad':old,'target_velocity_rad_s':0.,'feedback_lost':self.lost[side],
                         'carried':True,'torque_saturated':False,'feedback_over_budget':False,
                         'pause':self.paused[side],'closing_obstruction_hold':self.contact_hold[side]}
        goal=old
        routed=mode=='moving_route' and self.route_goal[side] is not None
        valid=(mode=='vr' and arm.get('trigger_input_valid',arm['engaged'])) or routed
        trigger=(arm.get('trigger_value',arm['grip_target']) if not routed else
                 (1. if self.route_goal[side]=='open' else 0.)) if valid else None
        if valid and trigger>.1 and self.armed[side]:
            if self.contact_hold[side]:
                self.stalled_s[side]=0.;self.progress_q[side]=q
            self.contact_hold[side]=False
        if self.paused[side] and valid and trigger<=.1:
            # A deliberate neutral frame acknowledges the pause. A new press
            # is required before motion; input loss alone cannot restart it.
            self.paused[side]=None
            self.armed[side]=False;self.activated[side]=False
            old=q;goal=q;self.velocity[side]=0.
            self.stalled_s[side]=0.;self.progress_q[side]=q
        if routed:
            self.armed[side]=True;self.activated[side]=True
            self.paused[side]=None if self.contact_hold[side] else self.paused[side]
        if valid:
            if not self.armed[side]:
                if trigger<=.1:self.armed[side]=True
            else:
                if trigger>.1:self.activated[side]=True
                cal=self.calibration['arms'][side]
                op,cl=cal['open_rad'],cal['closed_rad'];sign=1 if cl>op else -1
                op+=sign*c['margin_rad'];cl-=sign*c['margin_rad']
                if routed and self.route_goal[side]=='closed':
                    cl+=sign*(c['margin_rad']+self.squeeze_rad)  # aim past the taught close: press on the object
                if self.activated[side]:goal=cl+trigger*(op-cl)  # squeeze opens; release closes
        else:
            # No fresh clutch or UI mode switch: keep the last command, no reopen.
            self.armed[side]=False
            self.activated[side]=False
        if routed and self.route_angle[side] is not None:
            goal=self.route_angle[side]   # raw replay: follow the recorded angle itself
            self.armed[side]=True;self.activated[side]=True
        error=goal-old
        v=math.copysign(min(c['speed_rad_s'],abs(error)/dt,math.sqrt(2*c['accel_rad_s2']*abs(error))),error)
        previous_v=self.velocity[side]
        v=max(previous_v-c['accel_rad_s2']*dt,min(previous_v+c['accel_rad_s2']*dt,v))
        if not valid:v=0.
        target=old+v*dt
        cal=self.calibration['arms'][side];lo,hi=sorted((cal['open_rad'],cal['closed_rad']))
        if routed and self.route_goal[side]=='closed':
            if cal['closed_rad']>cal['open_rad']:hi+=self.squeeze_rad
            else:lo-=self.squeeze_rad
        target=max(min(lo,old),min(max(hi,old),target))
        if not self.strong and abs(target-q)>c['tracking_error_rad']:
            self.paused[side]={'reason':'tracking_lag','error_rad':target-q,
                'message':'夹爪跟踪滞后，已暂停该侧夹爪；松开扳机后再按重试。双臂继续支撑。'}
        if self.paused[side]:
            # Stop accumulating position error and remove squeezing effort.
            # Feedback/state/range/speed guards still apply in read_side().
            target=q;v=0.
        if self.strong:
            st=self.strong
            cmd=command(q,row['velocity_rad_s'],target,st['budget'],st['kp']*ramp,st['kd'],max_budget=10.,max_kp=500.,max_kd=5.)
        else:
            cmd=command(q,row['velocity_rad_s'],target,c['torque_limit_nm'],c['kp']*ramp,c['kd'])
        target=cmd[3]
        if abs(target-(old+v*dt))>1e-9:v=0.
        moving=abs(q-(self.progress_q[side] if self.progress_q[side] is not None else q))>=.003
        saturated=abs(cmd[1]*(target-q))>=c['torque_limit_nm']-.02
        if moving or not saturated:
            self.progress_q[side]=q;self.stalled_s[side]=0.
        else:self.stalled_s[side]+=dt
        if self.stalled_s[side]>=.8 and self.paused[side] is None and not self.strong:
            closing_sign=1 if cal['closed_rad']>cal['open_rad'] else -1
            if (((valid and trigger<=.1 and self.activated[side]) or self.contact_hold[side])
                    and (target-q)*closing_sign>0):
                # Closing is expected to stop on an object. Do not drop the
                # bounded effort merely because position cannot advance.
                # This is an obstruction indication, not proven object contact.
                self.contact_hold[side]=True
                v=0.
            else:
                self.paused[side]={'reason':'stalled',
                    'message':'夹爪持续跟不上，已停止驱动；松开扳机后再按重试。双臂继续支撑。'}
        if self.paused[side]:
            target=q;v=0.
            cmd=command(q,row['velocity_rad_s'],q,c['torque_limit_nm'],0.,c['kd'])
        _,kp,kd,_,dq,tau=cmd
        predicted=kp*(target-q)-kd*row['velocity_rad_s']+tau
        self.targets[side]=target;self.velocity[side]=v
        return cmd,{**row,'target_rad':target,'target_velocity_rad_s':v,
            'kp':kp,'kd':kd,'feedforward_nm':tau,'command_estimate_nm':predicted,'input_armed':self.armed[side],
            'torque_saturated':abs(tau)>1e-9,'requested_estimate_nm':predicted-tau,
            'torque_limit_nm':self.strong['budget'] if self.strong else c['torque_limit_nm'],'feedback_over_budget':self.feedback_over_budget[side],
            'pause':self.paused[side],'closing_obstruction_hold':self.contact_hold[side],
            'warnings':self.warnings[side]}

    def status(self,enabled):
        return {side:{'enabled':enabled,'angle_rad':row['angle_rad'],'target_rad':self.targets.get(side),
                      'input_armed':self.armed[side],'pause':self.paused[side],
                      'feedback_over_budget':self.feedback_over_budget[side],
                      'closing_obstruction_hold':self.contact_hold[side]} for side,row in self.rows.items()}
