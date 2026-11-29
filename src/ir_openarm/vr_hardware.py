"""Single-thread dual CAN owner. MuJoCo supplies kinematics, never physics output.

The web server queues input only. Every hardware write is performed here, with
whole-frame validation, explicit local authorization and best-effort dual cleanup.
"""
from collections import deque
import math
import time
import mujoco
import numpy as np
from .identification import IDS
from .safety import ArmState
from .vr_gripper import VRGrippers
from .effort_limit import saturate

SIDES=('left','right')


from ir_openarm.input_batch import coalesce_inputs


class HardwareStop(RuntimeError):
    pass


def wrap_delta_rad(x,period=25.):
    return (x+period/2)%period-period/2


class FeedbackLost(RuntimeError):
    """Arm feedback missing longer than feedback_loss_s: the only latched disable."""


class PositionFault(RuntimeError):
    """A position-mode guard (tracking error, command jump, overspeed in
    position mode, IK/command validity) with every motor still reporting
    fresh, valid feedback. The torque channel itself is healthy, so the
    backend can drop position stiffness and fall back to gravity drag
    instead of disabling. Bus, feedback, state and deadline faults are
    plain RuntimeError and still disable."""


def validate_config(c):
    passive = c.get('passive_joints', [])
    if (not isinstance(passive, list) or any(type(i) is not int or i not in IDS for i in passive)
            or len(set(passive)) != len(passive)):
        raise ValueError('passive_joints must contain distinct joint ids 1..7')
    for key in ('pause_outside_workspace',):
        if key in c and type(c[key]) is not bool:raise ValueError(f'invalid {key}')
    for key,lo,hi in (('max_ik_position_error_m',.002,.02),('max_ik_rotation_error_rad',.03,.3),
                      ('initial_recovery_margin_rad',0.,.035)):
        if key in c and (type(c[key]) not in (float,int) or not math.isfinite(c[key]) or not lo<=c[key]<=hi):
            raise ValueError(f'invalid {key}')
    if 'hard_actual_speed_limit_rad_s' in c and (type(c['hard_actual_speed_limit_rad_s']) not in (int,float)
        or not math.isfinite(c['hard_actual_speed_limit_rad_s'])
        or not c['actual_speed_limit_rad_s']<c['hard_actual_speed_limit_rad_s']<=.8):
        raise ValueError('invalid hard_actual_speed_limit_rad_s')
    if 'target_filter_tau_s' in c and (type(c['target_filter_tau_s']) not in (int,float)
        or not math.isfinite(c['target_filter_tau_s']) or not .015<=c['target_filter_tau_s']<=.15):
        raise ValueError('invalid target_filter_tau_s')
    if 'joint_limit_braking_margin_rad' in c and (type(c['joint_limit_braking_margin_rad']) not in (int,float)
        or not math.isfinite(c['joint_limit_braking_margin_rad']) or not .01<=c['joint_limit_braking_margin_rad']<=.03):
        raise ValueError('invalid joint_limit_braking_margin_rad')
    if 'joint_velocity_feedforward' in c and type(c['joint_velocity_feedforward']) is not bool:
        raise ValueError('joint_velocity_feedforward must be boolean')
    if 'position_gravity_scales' in c:
        scales=c['position_gravity_scales']
        if not isinstance(scales,dict) or set(scales)!=set(SIDES):
            raise ValueError('position_gravity_scales requires both arms')
        for values in scales.values():
            v=np.asarray(values,dtype=float)
            if v.shape!=(7,) or not np.isfinite(v).all() or np.any(v<=0) or np.any(v>1.2):
                raise ValueError('invalid position_gravity_scales')
    for key,maximum in (('max_target_position_error_m',.1),('max_target_rotation_error_rad',.8),
                        ('max_target_rotation_speed_rad_s',2.),('max_target_translation_speed_m_s',.3),
                        ('command_lead_rad',.1)):
        if key in c and (not isinstance(c[key],(float,int)) or not math.isfinite(c[key]) or not 0<c[key]<=maximum):
            raise ValueError(f'invalid {key}')
    if 'command_lead_rad' in c and c['command_lead_rad']>=c['tracking_error_rad']:
        raise ValueError('command lead must be below hard tracking error')
    for key in ('kp','kd'):
        v=np.asarray(c[key],dtype=float)
        if v.shape!=(7,) or not np.isfinite(v).all() or np.any(v<=0) or np.any(v>(150 if key=='kp' else 5)):
            raise ValueError(f'invalid hardware {key}')
    for key in ('target_speed_rad_s','target_accel_rad_s2','actual_speed_limit_rad_s',
                'tracking_error_rad','max_translation_m','input_timeout_s','connection_timeout_s',
                'ramp_s','transition_min_s','settle_timeout_s','max_cycle_s','requested_hz'):
        if not isinstance(c[key],(float,int)) or not math.isfinite(c[key]) or c[key]<=0:
            raise ValueError(f'invalid {key}')
    if (c['target_speed_rad_s']>.5 or c['target_accel_rad_s2']>1 or c['tracking_error_rad']>.2
        or c['max_translation_m']>.2 or c['max_cycle_s']>.2 or c['requested_hz']>60
        or c['input_timeout_s']>.3 or c['connection_timeout_s']>1 or c['ramp_s']<3):
        raise ValueError('hardware configuration exceeds commissioning bounds')
    return c


class DualHardwareVR:
    def __init__(self, sessions, kinematics, config, log=None):
        validate_config(config)
        if set(sessions)!=set(SIDES):raise ValueError('requires two arm sessions')
        self.sessions,self.sim,self.config=sessions,kinematics,config
        self.log=log or (lambda row:None)
        self.passive_joints=frozenset(config.get('passive_joints', []))
        self.passive_feedback_stale={}
        self.recording=None     # None or {'start': monotonic_s, 'frames': [...]}
        self.last_recording=None  # finished recording, available for replay
        for s in sessions.values():
            s.passive_joints=self.passive_joints
            s.passive_event=self.event
        self.grippers=VRGrippers(sessions,config['grippers']) if config.get('grippers') else None
        # Optional VRLift on its own bus; attach before preflight (see vr_lift.py).
        self.lift=None
        self.lift_row=None
        self.web_lift=None   # (direction, received) of the console's hold-to-move lift button
        # False when the start pose is physically constrained (e.g. arms resting
        # on the chassis): the unmodelled ready/zero paths are not offered.
        self.pose_moves=True
        # True: a PositionFault freezes the arm in place, enabled (hold at the
        # measured pose), instead of disabling. Feedback/bus/state/deadline
        # faults always disable.
        self.gravity_fallback=False
        self.soft_fault=None
        self.authorized=False
        self.fault=None
        self.motion_inhibit=None
        self.speed_pauses={}
        self.strong=None               # strength-test state (see start_strong)
        self.route=None                # taught joint-space route (see load_route)
        self.route_run=None
        self.feedback_miss={}
        self._soft_last=-9.
        self._overspeed_last={}
        self.enabled=False
        self.disable_confirmed=False
        self.last_disable_errors=[]
        self.effort_started={}
        self.effort_warnings=[]
        self.frames={}
        self.last_rows={}
        self.last_action=None
        self.actions=deque(maxlen=128)
        self.last_tick=None
        self.last_packet=None
        self.enable_time=None
        self.position_ramp=None
        self.transition=None
        self.sim.startup=None
        self.sim.mode='disabled'
        self.sim.config.update(max_joint_speed_rad_s=config['target_speed_rad_s'],
            max_joint_accel_rad_s2=config['target_accel_rad_s2'],
            max_translation_m=config['max_translation_m'],input_timeout_s=config['input_timeout_s'])
        self.previous={}
        self.timing={}
        self.last_mirror_feedback=-math.inf
        for key in ('max_target_position_error_m','max_target_rotation_error_rad',
                    'max_target_rotation_speed_rad_s','max_target_translation_speed_m_s','command_lead_rad',
                    'joint_velocity_feedforward','target_filter_tau_s','joint_limit_braking_margin_rad',
                    'pause_outside_workspace','max_ik_position_error_m','max_ik_rotation_error_rad'):
            if key in config:self.sim.config[key]=config[key]
        self.interrupt=lambda:False
        for side,s in sessions.items():
            if s.config['side']!=side or s.limit_policy!='warn':
                raise ValueError('requires matching warning-only gravity sessions')
            # Physical ranges and maps belong to their own side; never substitute
            # nominal simulation limits for measured hardware working intervals.
            a=self.sim.arms[side]
            a['limits']=np.array([[s.model[i].lower_rad+s.safety.limit_margin_rad,
                                   s.model[i].upper_rad-s.safety.limit_margin_rad] for i in IDS])
            if np.any(a['limits'][:,1]-a['limits'][:,0]<.03):raise ValueError('hardware working interval too narrow')

    def event(self,kind,**kwargs):
        self.log({'kind':kind,'monotonic_s':time.monotonic(),**kwargs})

    def synchronize(self,frames):
        self.frames=frames
        self.passive_feedback_stale={side:sorted(i for i in self.passive_joints
            if frames.get(side, {}).get(i, {}).get('passive_feedback_stale')) for side in SIDES}
        for side,a in self.sim.arms.items():
            self.sim.data.qpos[a['q']]=[frames[side][i]['q_rad'] for i in IDS]
            self.sim.data.qvel[a['dof']]=[frames[side][i]['dq_rad_s'] for i in IDS]
        mujoco.mj_forward(self.sim.model,self.sim.data)

    def read(self,expected):
        """Clamp-at-limit read: a missing/stale/odd frame is CARRIED (last good
        frame, flagged) while the motors keep executing their last command.
        Only arm feedback absent for feedback_loss_s disables (nothing can be
        computed or verified without it). Enable/disable/preflight reads stay
        strict."""
        tolerate=expected==1 and self.enabled and bool(self.frames)
        now=time.monotonic();limit=self.config.get('feedback_loss_s',.4)
        frames={}
        for side in SIDES:
            try:
                frames[side]=self.sessions[side].read_frame(expected)
                self.feedback_miss.pop(side,None)
            except (RuntimeError,ValueError) as exc:
                if not tolerate or side not in self.frames:raise RuntimeError(f'{side}: {exc}') from exc
                since=self.feedback_miss.setdefault(side,now)
                if now-since>limit:
                    raise FeedbackLost(f'{side}: 反馈连续丢失 {now-since:.2f}s（>{limit:g}s）：{exc}') from exc
                frames[side]={i:dict(r,carried=True) for i,r in self.frames[side].items()}
                if now-self._overspeed_last.get((side,'fb'),-9)>1:
                    self._overspeed_last[(side,'fb')]=now
                    self.event('feedback_carried',side=side,missing_s=now-since,error=str(exc))
        if self.grippers:
            for side in SIDES:self.grippers.read_side(side,expected,tolerate=tolerate)
        if self.lift:self.lift.read(expected,tolerate=tolerate)
        self.synchronize(frames)
        return frames

    def preflight(self):
        frames={side:self.sessions[side].preflight() for side in SIDES}
        self.synchronize(frames)
        if self.grippers:
            self.grippers.preflight()
            self.grippers.on_event=self.event
        if self.lift:self.lift.preflight()
        self.sim.release()
        self.disable_confirmed=True
        self.event('preflight',frames=frames)
        return frames

    def authorize(self):
        # Only the local CLI calls this after Enter + countdown.
        self.authorized=True
        self.event('local_authorization')

    # Strength test: datasheet PEAK torque per joint (J8009P / J4340 / J4310), stiffness
    # staged up to the upper end of the stock OpenArm gains. Operator authorised 2026-11-15
    # (arms held by hand). Oscillation -> step back one stage and lock; never disable.
    STRONG_CAP=[40.,40.,27.,27.,7.,7.,7.]
    STRONG_KP=[240.,240.,200.,200.,40.,40.,40.]
    STRONG_KD=[4.,4.,3.,3.,.8,.8,.8]
    STRONG_GRIP={'kp':100.,'kd':3.5,'budget':7.}
    ROUTE_GRIP={'kp':60.,'kd':2.5}   # normal-gain routes; budget from route_grip_nm
    route_grip_nm=2.5
    STRONG_STAGES=(0.,.1,.25,.5,.75,1.)
    STRONG_STAGE_S=2.5
    STRONG_LIMIT_S=1800.  # at full stage: no motor temperature is decoded, so fall back to normal hold
    ROUTE_SPEED=.17         # rad/s max joint speed along a taught route
    ROUTE_ACCEL=.3          # rad/s^2
    ROUTE_PAUSE_S=1.5
    ROUTE_START_TOL=math.radians(3.)
    ROUTE_APPROACH_MAX=math.radians(120.)   # operator asked to auto-reach the start pose from a distant pose
   # larger start error: refuse, move by hand

    def load_route(self,route):
        """Taught route. schema 1: sequential per-side phases (other arm holds).
        schema 2 sync: both arms move together on one shared timeline; grippers open/close
        at their own sample indices. Executed by advance_route."""
        if route.get('schema')==2 and route.get('sync'):
            self._load_sync_route(route);return
        if route.get('schema')!=1 or not route.get('phases'):raise ValueError('invalid route file')
        phases=[]
        for ph in route['phases']:
            q=np.array(ph['q_rad'],dtype=float)
            if ph['side'] not in SIDES or q.ndim!=2 or q.shape[1]!=7 or len(q)<2 or not np.isfinite(q).all():
                raise ValueError('invalid route phase')
            active=np.array([i not in self.passive_joints for i in IDS])
            ds=np.abs(np.diff(q[:,active],axis=0)).max(axis=1)
            if ds.max()>math.radians(3.):raise ValueError('route has a gap larger than 3 degrees')
            grip=ph.get('grip',{'left':0,'right':0})
            phases.append(self._route_phase(ph['side'],q,grip))
        lift=route.get('lift_raw_angle_rad_at_teach')
        back=[]
        for ph in reversed(phases):
            back.append(self._route_phase(ph['side'],ph['q'][::-1].copy(),ph['grip']))
        self.route={'name':route.get('name','route'),'phases':phases,'back_phases':back,
                    'strong_pd':bool(route.get('strong_pd')),
                    'lift_raw':None if lift is None else float(lift),
                    'lift_tol':float(route.get('lift_tolerance_rad',.5))}

    def _sync_plan(self,P,events,start_grip,end_mode):
        active=np.array([i not in self.passive_joints for i in IDS])
        S={sd:np.concatenate([[0.],np.cumsum(np.abs(np.diff(P[sd][:,active],axis=0)).max(axis=1))]) for sd in SIDES}
        stops=sorted(((float(e['u']),sd,int(e['goal'])) for sd in SIDES for e in events[sd]))
        return {'P':P,'S':S,'Smax':max(float(S[sd][-1]) for sd in SIDES),'stops':stops,
                'start_grip':dict(start_grip),'end_mode':end_mode}

    def _load_sync_route(self,route):
        """schema 2 sync: per-arm joint paths advanced by one shared progress p in [0,1]
        (both arms move at the same time); grippers open/close at the progress where the
        demonstration did, both arms stop there until the gripper has arrived."""
        P={sd:np.array(route['paths'][sd],dtype=float) for sd in SIDES}
        if any(P[sd].ndim!=2 or P[sd].shape[1]!=7 or len(P[sd])<2 or not np.isfinite(P[sd]).all() for sd in SIDES):
            raise ValueError('invalid sync route')
        active=np.array([i not in self.passive_joints for i in IDS])
        if max(np.abs(np.diff(P[sd][:,active],axis=0)).max() for sd in SIDES)>math.radians(3.):
            raise ValueError('sync route has a gap larger than 3 degrees')
        ev={sd:[{'u':float(e['u']),'goal':int(e['goal'])} for e in route.get('events',{}).get(sd,[])] for sd in SIDES}
        if any(not 0.<e['u']<1. or e['goal'] not in (0,1) for sd in SIDES for e in ev[sd]):
            raise ValueError('invalid gripper event in sync route')
        g0={sd:int(route['start_grip'][sd]) for sd in SIDES}
        rev_ev={};g_end={}
        for sd in SIDES:
            states=[g0[sd]]+[e['goal'] for e in sorted(ev[sd],key=lambda e:e['u'])]
            g_end[sd]=states[-1]
            srt=sorted(ev[sd],key=lambda e:e['u'])
            rev_ev[sd]=[{'u':1.-e['u'],'goal':states[k]} for k,e in enumerate(srt)][::-1]   # state before each event
        lift=route.get('lift_raw_angle_rad_at_teach')
        self.route={'name':route.get('name','route'),'sync':True,
                    'fwd':self._sync_plan(P,ev,g0,route.get('end_mode','hold')),
                    'back':self._sync_plan({sd:P[sd][::-1].copy() for sd in SIDES},rev_ev,g_end,'hold'),
                    'strong_pd':bool(route.get('strong_pd')),
                    'lift_raw':None if lift is None else float(lift),
                    'lift_tol':float(route.get('lift_tolerance_rad',.5))}

    REPLAY_TIME_SMOOTH_S=.35    # zero-phase average of the hand-dragged samples (removes hand tremor)
    REPLAY_PATH_SMOOTH=4        # +-points (1 deg each) triangular smoothing of the resampled path

    def _build_replay_route(self, frames):
        """Build a sync route from recorded gravity-drag frames (in-memory).

        The drag is low-pass filtered in time, resampled at 1 degree of arc and
        smoothed again along the path, and replayed with the normal (well damped)
        position gains: the strong-hold gains are underdamped while moving and
        made the first hardware replay oscillate at 3-4 Hz."""
        cal = self.grippers.calibration if self.grippers else None
        P = {sd: np.array([f[sd] for f in frames], dtype=float) for sd in SIDES}
        STEP = math.radians(1.)
        active = np.array([i not in self.passive_joints for i in IDS])
        t = np.array([f.get('t', k/60.) for k, f in enumerate(frames)], dtype=float)
        dt = float(np.median(np.diff(t))) if len(t) > 1 else 1/60.
        half = max(0, int(round(self.REPLAY_TIME_SMOOTH_S/max(dt, 1e-3)/2)))
        def smooth(path, half):
            """Triangular zero-phase average with the window shrinking at the ends,
            so the first and last points stay exactly where they were."""
            if half < 1 or len(path) < 3: return path
            out = path.copy()
            for k in range(1, len(path)-1):
                h = min(half, k, len(path)-1-k)
                w = (h+1-np.abs(np.arange(-h, h+1))).astype(float)
                out[k] = (w[:, None]*path[k-h:k+h+1]).sum(axis=0)/w.sum()
            return out
        def resample(path):
            d = np.abs(np.diff(path[:, active], axis=0)).max(axis=1)
            s = np.concatenate([[0.], np.cumsum(d)])
            keep = np.concatenate([[True], np.diff(s) > 1e-6])
            path, s = path[keep], s[keep]
            if s[-1] < 1e-6:   # arm never moved: a two-point path that stays put
                keep = np.zeros(len(keep), bool); keep[[0, -1]] = True
                return np.stack([path[0], path[0]]), np.zeros(2), keep
            grid = np.append(np.arange(0., s[-1], STEP), s[-1])
            return np.stack([np.interp(grid, s, path[:, j]) for j in range(7)], axis=1), grid, keep
        paths = {}; svs = {}; raw_s = {}; kept = {}
        for sd in SIDES:
            filtered = smooth(P[sd], half)
            d = np.abs(np.diff(filtered[:, active], axis=0)).max(axis=1)
            raw_s[sd] = np.concatenate([[0.], np.cumsum(d)])
            paths[sd], svs[sd], kept[sd] = resample(filtered)
            paths[sd] = smooth(paths[sd], self.REPLAY_PATH_SMOOTH)
        ev = {sd: [] for sd in SIDES}; g0 = {sd: 0 for sd in SIDES}
        if cal:
            for sd in SIDES:
                grip_key = sd + '_grip'
                if grip_key not in frames[0]: continue
                op, cl = cal['arms'][sd]['open_rad'], cal['arms'][sd]['closed_rad']
                raw_g = np.array([f.get(grip_key, 0.) for f in frames])
                s_raw, raw_g = raw_s[sd][kept[sd]], raw_g[kept[sd]]
                if svs[sd][-1] > 1e-6:
                    gi = np.interp(svs[sd], s_raw, raw_g)
                else:
                    gi = raw_g[:len(svs[sd])]
                state = (np.abs(gi - op) < np.abs(gi - cl)).astype(int)
                g0[sd] = int(state[0])
                last = g0[sd]
                for k in range(1, len(state)):
                    # a change counts once it has lasted 5 points; flicker shorter than
                    # that must not leave a duplicate stop behind
                    if state[k] != last and k + 5 <= len(state) and (state[k:k+5] == state[k]).all():
                        u = float(svs[sd][k] / svs[sd][-1]) if svs[sd][-1] > 0 else 0.
                        if 0. < u < 1.: ev[sd].append({'u': u, 'goal': int(state[k])})
                        last = int(state[k])
        return {'schema': 2, 'sync': True, 'name': 'replay', 'direction': 'replay',
                 'paths': {sd: paths[sd].tolist() for sd in SIDES}, 'events': ev,
                 'start_grip': g0, 'end_mode': 'gravity', 'strong_pd': False, 'source': 'live_record'}

    def _replay_with_approach(self, route):
        """Prefix each arm's path with a straight joint-space move from where the arm is
        now to the recorded start, so the replay begins with the same speed/acceleration
        profile as the rest instead of pulling the start error in within 0.1 rad."""
        active = np.array([i not in self.passive_joints for i in IDS])
        STEP = math.radians(1.)
        out = dict(route); out['paths'] = {}; out['events'] = {}
        for sd in SIDES:
            P = np.array(route['paths'][sd], dtype=float)
            cur = np.array([self.frames[sd][i]['q_rad'] for i in IDS], dtype=float)
            cur[~active] = P[0][~active]
            d = float(np.abs(cur-P[0])[active].max()) if active.any() else 0.
            if d > self.ROUTE_APPROACH_MAX:
                raise ValueError(f'{sd}臂离录制起点 {math.degrees(d):.0f}°，超过 {math.degrees(self.ROUTE_APPROACH_MAX):.0f}°；请先拖到起点附近')
            S = float(np.abs(np.diff(P[:, active], axis=0)).max(axis=1).sum())
            n = int(math.ceil(d/STEP)) if d > math.radians(.2) else 0
            if n:
                P = np.vstack([cur+(P[0]-cur)*np.arange(n)[:, None]/n, P])
            else:
                d = 0.
            out['paths'][sd] = P.tolist()
            total = d+S
            out['events'][sd] = [{'u': (d+e['u']*S)/total if total > 0 else e['u'], 'goal': e['goal']}
                                 for e in route.get('events', {}).get(sd, [])]
        return out

    def start_jog(self,now,deltas):
        """Bounded relative move: smooth both-arm jog of the given joints by the
        given degrees (joint frame), using the sync-route executor (same speed /
        torque caps). Ends in hold; the caller may switch back to gravity."""
        before={sd:np.array([self.frames[sd][i]['q_rad'] for i in IDS]) for sd in SIDES}
        after={sd:before[sd].copy() for sd in SIDES}
        MIRROR={1}  # J1 is mounted mirror-symmetric; right arm sign is flipped for symmetric motion
        for j,deg in deltas.items():
            for sd in SIDES:
                sign=-1. if (sd=='right' and j in MIRROR) else 1.
                after[sd][j-1]+=sign*math.radians(deg)
        for sd,s in self.sessions.items():
            for i in IDS:
                if i in self.passive_joints:continue
                s.model[i].check(after[sd][i-1],0.)   # teach-authoritative range, no margin
        # resample a straight line per side at <=1 deg for the executor
        P={}
        for sd in SIDES:
            steps=int(math.degrees(max(abs(after[sd]-before[sd]).max(),math.radians(1.))))+1
            P[sd]=np.linspace(before[sd],after[sd],max(steps,2))
        route={'schema':2,'sync':True,'name':'jog','direction':'jog',
               'paths':{sd:P[sd].tolist() for sd in SIDES},'events':{sd:[] for sd in SIDES},
               'start_grip':{sd:(1 if (self.grippers and self.grippers.route_goal.get(sd)=='open') else 0) for sd in SIDES},
               'end_mode':'hold','strong_pd':False,'lift_raw':None,'lift_tol':float('inf')}
        self.route=route
        self._load_sync_route(route)
        self.reset_targets()
        self.start_sync_route(now,back=False)
        self.sim.mode='moving_route'
        self.event('jog_start',deltas_deg=deltas,start_deg={sd:{str(i):math.degrees(before[sd][i-1]) for i in IDS} for sd in SIDES})
        print(f"jog：{'、'.join(f'J{j} {v:+.0f}°' for j,v in sorted(deltas.items()))}，开始平滑移动。",flush=True)

    def start_sync_route(self,now,back=False):
        plan=self.route['back' if back else 'fwd']
        bounds=[0.]+[st[0] for st in plan['stops']]+[1.]
        run={'sync':True,'plan':plan,'bounds':bounds,'seg':0,'stage':'grip','stage_start':now,'start':now,
             'goal':dict(plan['start_grip']),'grip_track':{},'stall_logged':{},
             'cur':{sd:a['command'].copy() for sd,a in self.sim.arms.items()},
             'offset':{sd:np.array([self.frames[sd][i]['q_rad'] for i in IDS])-plan['P'][sd][0] for sd in SIDES},
             'range':{sd:(np.minimum(np.array([self.sessions[sd].model[i].lower_rad for i in IDS]),
                                      np.where(np.array([i in self.passive_joints for i in IDS]),
                                               np.array([self.sessions[sd].model[i].lower_rad for i in IDS]),
                                               plan['P'][sd].min(axis=0))),
                          np.maximum(np.array([self.sessions[sd].model[i].upper_rad for i in IDS]),
                                     np.where(np.array([i in self.passive_joints for i in IDS]),
                                              np.array([self.sessions[sd].model[i].upper_rad for i in IDS]),
                                              plan['P'][sd].max(axis=0)))) for sd in SIDES}}
        if self.grippers:
            # A route closes on an object, so it gets a real grip budget even when the
            # arms use normal gains (0.8 Nm teleop budget stalled at 0.74 Nm, 2026-11-24).
            g=self.STRONG_GRIP if self.route.get('strong_pd') else dict(self.ROUTE_GRIP,budget=self.route_grip_nm)
            self.grippers.strong={'kp':g['kp'],'kd':g['kd'],'budget':g['budget']}
        self.route_run=run

    GRIP_STALL_S=2.
    def _sync_grip_wait(self,run,goal,now):
        """Command grippers to goal; True once every gripper reached it or is stalled against
        something (no motion for GRIP_STALL_S while short of the goal). Timeout aborts to hold
        (no disable)."""
        if not self.grippers:return True
        for sd in SIDES:self.grippers.route_goal[sd]='open' if goal[sd] else 'closed'
        waited=now-run['stage_start']
        track=run['grip_track']
        done=True
        for sd in SIDES:
            if self.grippers.route_reached(sd):continue
            q=self.grippers.rows[sd]['angle_rad'];ref=track.get(sd)
            if ref is None or abs(q-ref[0])>.003:track[sd]=(q,now);done=False;continue
            if now-ref[1]<self.GRIP_STALL_S:done=False
            elif not run['stall_logged'].get(sd):
                run['stall_logged'][sd]=True
                self.event('route_grip_stalled',side=sd,angle_rad=q,goal=goal[sd])
                print(f'{sd}夹爪在{math.degrees(q):.1f}°处被顶住，保持指令并继续动作。',flush=True)
        if waited>self.ROUTE_GRIP_TIMEOUT_S and not done:
            stuck=[sd for sd in SIDES if not self.grippers.route_reached(sd)]
            self.route_abort(f'示教路径中止：{"、".join(stuck)}夹爪未能在{self.ROUTE_GRIP_TIMEOUT_S:.0f}秒内到位；双臂已原地保持，使能不变。',now)
            return None
        return waited>=.3 and done

    def _sync_point(self,plan,p):
        """Per-side (q, dq/dp) at shared progress p."""
        out={}
        for sd in SIDES:
            S=plan['S'][sd];Q=plan['P'][sd];x=min(max(p,0.),1.)*S[-1]
            k=int(np.clip(np.searchsorted(S,x,side='right')-1,0,len(S)-2))
            seg=S[k+1]-S[k];u=0. if seg<=1e-12 else (x-S[k])/seg
            out[sd]=(Q[k]+u*(Q[k+1]-Q[k]),(Q[k+1]-Q[k])/seg*S[-1] if seg>1e-12 else np.zeros(7))
        return out

    def advance_sync_route(self,now):
        run=self.route_run;plan=run['plan'];bounds=run['bounds'];nseg=len(bounds)-1
        def hold_here():
            for sd,a in self.sim.arms.items():a['velocity'][:]=0.;a['command']=run['cur'][sd].copy()
        for _ in range(4):
            if run['stage']=='grip':
                ok=self._sync_grip_wait(run,run['goal'],now)
                if ok is None:return
                hold_here();self.sim.mode='moving_route'
                if not ok:return
                L=plan['Smax']*(bounds[run['seg']+1]-bounds[run['seg']])
                v=self.ROUTE_SPEED;a_=self.ROUTE_ACCEL
                if L<v*v/a_:v=math.sqrt(max(L,1e-9)*a_)
                ta=v/a_;da=v*v/(2*a_)
                run['prof']={'s':[0.,L],'v':v,'ta':ta,'da':da,'T':2*ta+(L-2*da)/v if L>2*da else 2*ta}
                run['stage']='move';run['stage_start']=now
            if run['stage']=='move':
                t=now-run['stage_start'];prof=run['prof']
                if t>=prof['T']:
                    run['cur']={sd:q for sd,(q,_) in self._sync_point(plan,bounds[run['seg']+1]).items()}
                    run['stage']='settle';run['stage_start']=now
                else:
                    sv,sdot=self.route_progress(prof,t)
                    pt=self._sync_point(plan,bounds[run['seg']]+sv/plan['Smax'])
                    for sd,a in self.sim.arms.items():
                        q,dq=pt[sd]
                        if run['seg']==0:q=q+run['offset'][sd]*max(0.,1.-sv/.1)
                        a['command']=q;a['velocity']=dq*sdot/plan['Smax'];run['cur'][sd]=q
                    self.sim.mode='moving_route'
                    return
            if run['stage']=='settle':
                hold_here()
                if now-run['stage_start']<(self.ROUTE_PAUSE_S if run['seg']==nseg-1 else .3):return
                if run['seg']==nseg-1:
                    self.route_run=None;self.sim.mode=plan['end_mode']
                    if self.grippers and self.grippers.strong and not self.strong:self.grippers.strong=None
                    if self.grippers:self.grippers.capture()
                    self.last_action={'id':None,'action':'route','ok':True,
                                      'message':'示教路径执行完毕：已进入'+('重力补偿' if self.sim.mode=='gravity' else '位置保持')}
                    self.event('route_done',name=self.route['name'],duration_s=now-run['start'])
                    print(self.last_action['message'],flush=True)
                    return
                _,sd,goal=plan['stops'][run['seg']]
                run['goal'][sd]=goal;run['seg']+=1
                run['stage']='grip';run['stage_start']=now;run['grip_track']={};run['stall_logged']={}

    raw_replay_strong=False           # set by --replay-strong: raw replay with full-torque gains
    RECORD_MAX_S=30.   # a drag recording stops and saves itself after this many seconds
    RAW_SPEED_CAP=math.radians(60.)   # replay-only ceiling; the recorded drag peaked near 28 deg/s
    RAW_APPROACH_S_PER_RAD=4.         # approach to the recorded start: slow, smooth

    def _start_raw_replay(self,raw,now):
        """Replay the untouched drag: recorded time base, joints and gripper angle."""
        t=np.array(raw['t'],dtype=float)
        Q={sd:np.array(raw[sd],dtype=float) for sd in SIDES}
        if len(t)<2 or any(Q[sd].shape!=(len(t),7) or not np.isfinite(Q[sd]).all() for sd in SIDES):
            raise ValueError('原始录制数据无效')
        G={sd:(np.array(raw[sd+'_grip'],dtype=float) if (sd+'_grip') in raw else None) for sd in SIDES}
        active=np.array([i not in self.passive_joints for i in IDS])
        cur={sd:np.array([self.frames[sd][i]['q_rad'] for i in IDS],dtype=float) for sd in SIDES}
        gap={sd:float(np.abs(cur[sd]-Q[sd][0])[active].max()) for sd in SIDES}
        if max(gap.values())>self.ROUTE_APPROACH_MAX:
            raise ValueError(f'离录制起点 {math.degrees(max(gap.values())):.0f}°，超过 {math.degrees(self.ROUTE_APPROACH_MAX):.0f}°；请先拖到起点附近')
        T_app=max(1.5,self.RAW_APPROACH_S_PER_RAD*max(gap.values()))
        self.route={'name':'raw_replay','sync':True,'raw':True,'strong_pd':bool(self.raw_replay_strong),'lift_raw':None,'lift_tol':float('inf')}
        self.route_run={'raw':True,'sync':True,'t':t,'Q':Q,'G':G,'cur0':cur,'T_app':T_app,'start':now,
                        'range':{sd:(np.minimum(np.array([self.sessions[sd].model[i].lower_rad for i in IDS]),Q[sd].min(axis=0)),
                                     np.maximum(np.array([self.sessions[sd].model[i].upper_rad for i in IDS]),Q[sd].max(axis=0))) for sd in SIDES}}
        if self.grippers:
            g=self.STRONG_GRIP if self.raw_replay_strong else dict(self.ROUTE_GRIP,budget=self.route_grip_nm)
            self.grippers.strong={'kp':g['kp'],'kd':g['kd'],'budget':g['budget']}
        return gap

    def advance_raw_replay(self,now):
        run=self.route_run;t=now-run['start'];Ta=run['T_app'];rt=run['t']
        self.sim.mode='moving_route'
        for sd,a in self.sim.arms.items():
            Q=run['Q'][sd]
            if t<Ta:
                u=t/Ta;h=10*u**3-15*u**4+6*u**5;dh=(30*u**2-60*u**3+30*u**4)/Ta
                q=run['cur0'][sd]+h*(Q[0]-run['cur0'][sd]);dq=dh*(Q[0]-run['cur0'][sd])
                gsd=run['G'][sd][0] if run['G'][sd] is not None else None
            else:
                tr=min(t-Ta,float(rt[-1]))
                q=np.array([np.interp(tr,rt,Q[:,j]) for j in range(7)])
                k=int(np.clip(np.searchsorted(rt,tr,side='right')-1,0,len(rt)-2))
                dq=(Q[k+1]-Q[k])/max(rt[k+1]-rt[k],1e-6)
                gsd=float(np.interp(tr,rt,run['G'][sd])) if run['G'][sd] is not None else None
            a['command']=q;a['velocity']=dq
            if self.grippers and gsd is not None:self.grippers.route_goal[sd]='closed';self.grippers.route_angle[sd]=gsd
        if t>=Ta+float(rt[-1])+.5:
            floor=dict(self.grippers.strong) if self.grippers and self.grippers.strong else None
            for a in self.sim.arms.values():a['velocity'][:]=0.
            self.reset_targets()            # freeze at the measured pose, clears route_run
            self.sim.mode='strong'          # keep holding with torque: the carried object must not drop
            self.start_strong(now)
            if floor:self.strong['grip_floor']=floor
            self.last_action={'id':None,'action':'route','ok':True,'message':'原样回放完毕：保持全力矩（分档渐入），夹爪力矩不低于回放时；要松开请点「保持」'}
            self.event('route_done',name='raw_replay',duration_s=t,end_mode='strong')
            print(self.last_action['message'],flush=True)

    def _route_phase(self,side,q,grip):
        active=np.array([i not in self.passive_joints for i in IDS])
        ds=np.abs(np.diff(q[:,active],axis=0)).max(axis=1)
        return {'side':side,'q':q,'s':np.concatenate([[0.],np.cumsum(ds)]),'grip':{sd:int(grip[sd]) for sd in SIDES}}

    def route_start_error(self,phases=None,back=False):
        """Per-side max joint error (rad) between the measured pose and the pose the
        route starts from."""
        active=np.array([i not in self.passive_joints for i in IDS])
        if self.route.get('sync'):
            plan=self.route['back' if back else 'fwd']
            return {sd:float(np.max(np.abs((np.array([self.frames[sd][i]['q_rad'] for i in IDS])-plan['P'][sd][0])[active]))) for sd in SIDES}
        out={}
        for ph in (phases or self.route['phases']):
            if ph['side'] in out:continue
            meas=np.array([self.frames[ph['side']][i]['q_rad'] for i in IDS])
            out[ph['side']]=float(np.max(np.abs((meas-ph['q'][0])[active])))
        return out

    def start_route(self,now,phases=None):
        active=np.array([i not in self.passive_joints for i in IDS])
        phases=list(phases or self.route['phases'])
        approach=[]
        first={}
        for ph in phases:first.setdefault(ph['side'],ph)
        for side,ph in first.items():
            meas=np.array([self.frames[side][i]['q_rad'] for i in IDS])
            gap=float(np.max(np.abs((meas-ph['q'][0])[active])))
            if gap>math.radians(.5):
                n=max(2,int(gap/math.radians(1.))+2)
                q=np.stack([meas+(ph['q'][0]-meas)*k/(n-1) for k in range(n)])
                approach.append(self._route_phase(side,q,ph['grip']))
        run={'phases':approach+phases,'index':0,'phase_start':now,'start':now,'range':{},'hold':{},'offset':{},
             'approach':len(approach)}
        for side,a in self.sim.arms.items():
            run['hold'][side]=a['command'].copy()
            spec=self.sessions[side].model
            lo=np.array([spec[i].lower_rad for i in IDS]);hi=np.array([spec[i].upper_rad for i in IDS])
            for ph in run['phases']:
                if ph['side']==side:
                    lo=np.where(active,np.minimum(lo,ph['q'].min(axis=0)),lo)
                    hi=np.where(active,np.maximum(hi,ph['q'].max(axis=0)),hi)
            run['range'][side]=(lo,hi)
        for ph in run['phases']:
            S=float(ph['s'][-1]);v=self.ROUTE_SPEED;a_=self.ROUTE_ACCEL
            if S<v*v/a_:v=math.sqrt(S*a_)           # triangular profile for short phases
            ph['v']=v;ph['t_acc']=v/a_;ph['d_acc']=v*v/(2*a_);ph['T']=2*v/a_+(S-2*ph['d_acc'])/v if S>2*ph['d_acc'] else 2*v/a_
        self.route_run=run

    @staticmethod
    def route_progress(ph,t):
        """(arclength, arclength speed) of a trapezoid profile at time t."""
        S=float(ph['s'][-1]);v,ta,da,T=ph['v'],ph.get('t_acc',ph.get('ta')),ph.get('d_acc',ph.get('da')),ph['T']
        a_=v/ta
        if t<=0:return 0.,0.
        if t>=T:return S,0.
        if t<ta:return .5*a_*t*t,a_*t
        if t<T-ta:return da+v*(t-ta),v
        r=T-t;return S-.5*a_*r*r,a_*r

    ROUTE_GRIP_TIMEOUT_S=15.

    def route_abort(self,message,now):
        """Freeze at the measured pose, stay enabled and supporting (no disable)."""
        name=self.route['name'] if self.route else 'route'
        self.reset_targets()
        self.sim.mode='hold'
        self.last_action={'id':None,'action':'route','ok':False,'message':message}
        self.event('route_abort',name=name,message=message)
        print(message,flush=True)

    def advance_route(self,now):
        run=self.route_run
        ph=run['phases'][run['index']]
        side=ph['side']
        if run.get('stage') is None:
            run['stage']='grip';run['stage_start']=now
        if run['stage']=='grip':
            if self.grippers:
                for sd in SIDES:self.grippers.route_goal[sd]='open' if ph['grip'][sd] else 'closed'
                waited=now-run['stage_start']
                if waited>self.ROUTE_GRIP_TIMEOUT_S:
                    stuck=[sd for sd in SIDES if not self.grippers.route_reached(sd)]
                    return self.route_abort(f'示教路径中止：{"、".join(stuck)}夹爪未能在{self.ROUTE_GRIP_TIMEOUT_S:.0f}秒内到位；双臂已原地保持，使能不变。',now)
                if waited>=.3 and all(self.grippers.route_reached(sd) for sd in SIDES):
                    run['stage']='move';run['stage_start']=now
            else:
                run['stage']='move';run['stage_start']=now
        t=now-run['stage_start']
        if run['stage']=='move' and t>=ph['T']:
            run['hold'][side]=ph['q'][-1].copy()
            run['stage']='settle';run['stage_start']=now;t=0.
        if run['stage']=='settle' and t>=self.ROUTE_PAUSE_S:
            run['index']+=1;run['stage']=None
            if run['index']>=len(run['phases']):
                self.route_run=None;self.sim.mode='hold'
                if self.grippers:self.grippers.capture()
                for a in self.sim.arms.values():a['velocity'][:]=0.
                self.last_action={'id':None,'action':'route','ok':True,'message':'示教路径执行完毕：已在抓取姿态保持'}
                self.event('route_done',name=self.route['name'],duration_s=now-run['start'])
                print(self.last_action['message'],flush=True)
                return
            return self.advance_route(now)
        for sd,a in self.sim.arms.items():
            a['velocity'][:]=0.
            a['command']=run['hold'][sd].copy()
        if run['stage']=='move':
            a=self.sim.arms[side]
            sv,sd_=self.route_progress(ph,min(t,ph['T']))
            k=int(np.clip(np.searchsorted(ph['s'],sv,side='right')-1,0,len(ph['s'])-2))
            seg=ph['s'][k+1]-ph['s'][k]
            u=0. if seg<=1e-12 else (sv-ph['s'][k])/seg
            q=ph['q'][k]+u*(ph['q'][k+1]-ph['q'][k])
            tangent=(ph['q'][k+1]-ph['q'][k])/seg if seg>1e-12 else np.zeros(7)
            a['command']=q;a['velocity']=tangent*sd_
        self.sim.mode='moving_route'

    def start_strong(self,now):
        self.strong={'stage':0,'since':now,'locked':False,'peak':{},'dq_hist':{},'note':'','start':now,'full_since':None}
        self.event('strong_start',stages=list(self.STRONG_STAGES))

    def strong_fraction(self):
        return self.STRONG_STAGES[self.strong['stage']]

    def strong_gains(self,i):
        f=self.strong_fraction();j=i-1
        kp0=float(self.config['kp'][j]);kd0=float(self.config['kd'][j])
        return kp0+f*(self.STRONG_KP[j]-kp0),kd0+f*(self.STRONG_KD[j]-kd0),self.STRONG_CAP[j]

    def update_strong(self,now):
        st=self.strong
        if st is None:return
        f=self.strong_fraction()
        if self.grippers:
            g=self.grippers.settings
            self.grippers.strong={'kp':g['kp']+f*(self.STRONG_GRIP['kp']-g['kp']),
                                  'kd':g['kd']+f*(self.STRONG_GRIP['kd']-g['kd']),
                                  'budget':g['torque_limit_nm']+f*(self.STRONG_GRIP['budget']-g['torque_limit_nm'])}
            floor=st.get('grip_floor')   # a held object must not lose grip force when a replay hands over to strong hold
            if floor:
                for k in ('kp','kd','budget'):self.grippers.strong[k]=max(self.grippers.strong[k],floor[k])
        # oscillation: >=8 dq sign changes (beyond a dead-band) within 1 s on any joint
        bad=None
        for side in SIDES:
            for i in IDS:
                if i in self.passive_joints:
                    continue
                dq=self.frames[side][i]['dq_rad_s']
                h=st['dq_hist'].setdefault((side,i),[])
                h.append((now,dq));
                while h and now-h[0][0]>1.:h.pop(0)
                sig=[1 if v>.08 else -1 if v<-.08 else 0 for _,v in h];sig=[x for x in sig if x]
                flips=sum(1 for a,b in zip(sig,sig[1:]) if a!=b)
                if flips>=8 or abs(dq)>3.:bad=(side,i,flips,dq)
                tau=abs(self.frames[side][i]['torque_feedback_nm'])
                if tau>st['peak'].get((side,i),0.):st['peak'][(side,i)]=tau
        if bad and not st['locked']:
            st['locked']=True
            st['stage']=max(0,st['stage']-1);st['since']=now;st['full_since']=None
            st['note']=f'{bad[0]} J{bad[1]} 震荡（1s内{bad[2]}次换向，dq={bad[3]:+.2f}）：退回上一档并锁定'
            for h in st['dq_hist'].values():h.clear()
            self.event('strong_oscillation',side=bad[0],joint=bad[1],flips=bad[2],dq=bad[3],stage=st['stage'])
            print(f'全力矩保持：{st["note"]}',flush=True)
        elif not st['locked'] and st['stage']<len(self.STRONG_STAGES)-1 and now-st['since']>=self.STRONG_STAGE_S:
            st['stage']+=1;st['since']=now
            if st['stage']==len(self.STRONG_STAGES)-1:st['full_since']=now
            self.event('strong_stage',stage=st['stage'],fraction=self.STRONG_STAGES[st['stage']],
                       peak_tau={f'{k[0]}{k[1]}':round(v,2) for k,v in st['peak'].items()})
            print(f'全力矩保持：第{st["stage"]}档（刚度比例 {self.STRONG_STAGES[st["stage"]]:.2f}）',flush=True)
        if st['full_since'] is not None and now-st['full_since']>self.STRONG_LIMIT_S:
            peak={f'{k[0]}{k[1]}':round(v,2) for k,v in st['peak'].items()}
            self.reset_targets()                 # clears strong; targets recaptured at the measured pose
            self.sim.mode='hold'
            msg=f'全力矩保持已满档运行 {self.STRONG_LIMIT_S:.0f} 秒（驱动不读电机温度，按时限退回）：已回到普通位置保持，使能不变。'
            self.last_action={'id':None,'action':'strong','ok':False,'message':msg}
            self.event('strong_expired',limit_s=self.STRONG_LIMIT_S,peak_tau=peak)
            print(msg,flush=True)

    def _finish_recording(self,auto=False):
        """Close the running drag recording, build the replay route and persist it (manual stop and the 30 s auto-stop share this)."""
        if self.recording is None:raise ValueError('当前没有在录制')
        frames=self.recording['frames']
        self.recording=None
        if len(frames)<10:raise ValueError(f'录制帧数太少（{len(frames)}），至少需要0.3秒')
        self.last_recording=self._build_replay_route(frames)
        # keep the untouched drag (time, joints, gripper angle) so replay can reproduce it as recorded
        raw={'t':[round(f['t']-frames[0]['t'],4) for f in frames]}
        for sd in SIDES:
            raw[sd]=[f[sd] for f in frames]
            if all(sd+'_grip' in f for f in frames):raw[sd+'_grip']=[f[sd+'_grip'] for f in frames]
        self.last_recording['raw']=raw
        # persist to disk so it survives restarts
        from datetime import datetime;from zoneinfo import ZoneInfo
        from .paths import config_dir
        stamp=datetime.now(ZoneInfo('Asia/Taipei')).strftime('%Y%m%d_%H%M%S')
        out_path=config_dir()/'routes'/f'replay_{stamp}.json'
        out_path.parent.mkdir(parents=True,exist_ok=True)
        import json as _json
        out_path.write_text(_json.dumps(self.last_recording,indent=1,ensure_ascii=False))
        dur=frames[-1]['t']-frames[0]['t']
        self.event('record_stop',n_frames=len(frames),duration_s=dur,saved=str(out_path),auto=bool(auto))
        head=f'录制已满 {self.RECORD_MAX_S:.0f} 秒，自动停止并保存：' if auto else '录制完成：'
        msg=f'{head}{len(frames)} 帧，{dur:.1f} 秒。已存 {out_path.name}，可以 replay。'
        print(msg,flush=True)
        return msg

    def reset_targets(self):
        self.strong=None
        if self.grippers:self.grippers.strong=None
        self.route_run=None
        self.transition=None
        self.speed_pauses.clear()
        if self.grippers:self.grippers.capture()
        self.sim.release()
        self.previous={side:a['command'].copy() for side,a in self.sim.arms.items()}

    def disable(self,reason='operator',fault=False):
        # Disable EVERY joint before doing any readback, even on partial enable.
        errors=[]
        self.enabled=False
        self.sim.mode='disabled'
        self.reset_targets()
        self.effort_started.clear();self.effort_warnings=[]
        for side in SIDES:
            for i in (*IDS,8) if self.grippers else IDS:
                try:self.sessions[side].bus.disable(i)
                except Exception as exc:errors.append(f'{side} J{i}: {exc}')
        lift_confirmed=True
        if self.lift:
            self.lift.disabled()
            try:self.lift.bus.disable(self.lift.id)
            except Exception as exc:errors.append(f'lift: {exc}')
            try:self.lift.read(0,validate_motion=False)  # it may be sliding: state only
            except Exception as exc:
                errors.append(f'lift readback: {exc}');lift_confirmed=False
        disabled={}
        for side in SIDES:
            s=self.sessions[side]
            try:
                frame=s.read_frame(0)
                if self.grippers:self.grippers.read_side(side,0,validate_motion=False)
                disabled[side]=frame
                s.state=s.safety.set_state(ArmState.DISABLED)
            except Exception as exc:errors.append(f'{side} readback: {exc}')
        self.disable_confirmed=len(disabled)==2 and lift_confirmed
        self.last_disable_errors=errors
        if self.disable_confirmed:self.synchronize(disabled)
        # Latch the original cause; post-stop/coasting readback failures are
        # recorded separately and cannot replace the initiating fault.
        if (fault or not self.disable_confirmed) and self.fault is None:self.fault=reason
        self.event('disable',reason=reason,disabled_confirmed=self.disable_confirmed,
                   disabled_feedback=disabled,disable_errors=errors,fault=self.fault,
                   gripper_rejected_feedback=self.grippers.rejected_feedback.copy() if self.grippers else {})
        return self.disable_confirmed

    def enable(self,now,interrupt=None):
        if not self.authorized:raise ValueError('请先在本地终端回车确认')
        if self.fault:raise ValueError('故障已锁定，请检查后在本地重启控制入口')
        if self.motion_inhibit:raise ValueError('姿态到位失败，检查后须在本地重启控制入口')
        if self.enabled:return
        self.read(0)
        interrupt=interrupt or self.interrupt
        try:
            for side in SIDES:
                if interrupt():raise HardwareStop('stop during enable')
                self.sessions[side].enable()
            if self.grippers:
                for side in SIDES:
                    if interrupt():raise HardwareStop('stop during gripper enable')
                    bus=self.sessions[side].bus
                    bus.enable(8)
                    if interrupt():raise HardwareStop('stop during gripper enable')
                    bus.control_mit(8,0.,self.grippers.settings['kd'],self.grippers.rows[side]['angle_rad'])
            if self.lift:
                # Last, and straight into a hold at the freshly read position:
                # the lift backdrives (slides down) whenever it has no command.
                if interrupt():raise HardwareStop('stop during lift enable')
                self.lift.bus.enable(self.lift.id)
                # A freshly enabled DM motor executes the LAST received MIT
                # setpoint until the next command arrives; if the previous
                # session ended mid-motion that stale velocity command slams
                # the stationary screw (measured 3.8 Nm spikes on enable).
                # Overwrite it with a neutral damping frame before any read.
                self.lift.bus.control_mit(self.lift.id,0.,self.lift.s['kd'],0.,dq=0.,tau=0.)
                self.lift.read(1,validate_motion=False)
                self.lift.capture()
                i,kp,kd,q,dq,tau=self.lift.prepare(time.monotonic(),1/self.config['requested_hz'],False)[0]
                self.lift.bus.control_mit(i,kp,kd,q,dq=dq,tau=tau)
            if interrupt():raise HardwareStop('stop during enable')
            self.read(1)
        except HardwareStop:
            self.disable('stop during enable')
            return False
        except BaseException as exc:
            self.disable(f'partial enable: {exc}',fault=True)
            raise
        self.enabled=True
        self.disable_confirmed=False
        self.sim.mode='hold'
        self.reset_targets()
        # Enabling may block for feedback; ramp starts AFTER both enable checks.
        self.enable_time=time.monotonic()
        self.position_ramp=self.enable_time
        self.last_tick=None
        self.event('enable',frames=self.frames)
        return True

    def legal_pose(self,margin=True):
        for side,s in self.sessions.items():
            for i in IDS:
                if i in self.passive_joints:
                    continue
                s.model[i].check(self.frames[side][i]['q_rad'],s.safety.limit_margin_rad if margin
                                 else -self.config.get('initial_recovery_margin_rad',.005))

    LIFT_WEB={'lift_up':'up','lift_down':'down','lift_stop':None}

    def web_lift_fresh(self,now):
        w=self.web_lift
        return w is not None and now-w[1]<=.35

    def web_lift_request(self,action,received):
        # The console page repeats lift_up/lift_down (~12 Hz) while a button/key is held and
        # sends lift_stop on release. Silence is the deadman: VRLift ignores a request older
        # than input_timeout_s, so a closed page or lost link ends in an active hold.
        if not (self.lift and self.enabled and not self.fault):return
        direction=self.LIFT_WEB[action]
        self.web_lift=None if direction is None else (direction,received)
        self.lift.set_request(direction,received)

    def allowed_actions(self):
        if self.fault:return ['status','disable']
        if not self.authorized:return ['status','disable']
        if self.motion_inhibit:
            return ['status','disable','hold','stop','gravity'] if self.enabled else ['status','disable']
        if not self.enabled:return ['status','disable','enable']
        out=['status','disable','hold','stop']
        if self.transition is None and self.route_run is None:
            out+=['gravity','vr']+(['ready','zero'] if self.pose_moves else [])
            if self.route is not None and self.sim.mode=='hold':out+=['route','route_back']
            if self.sim.mode in ('hold','gravity'):out+=['strong','jog','goto']
            if self.sim.mode=='gravity' and self.recording is None:out.append('record')
            if self.recording is not None:out.append('record_stop')
            if self.last_recording is not None and self.sim.mode in ('hold','gravity'):out.append('replay')
        if self.lift and self.transition is None and self.route_run is None and self.sim.mode in ('hold','vr','strong'):
            out+=['lift_up','lift_down','lift_stop']
        return out

    def action(self,action,request_id=None,now=None,jog=None):
        if action=='status':return
        if request_id is not None:
            if not isinstance(request_id,str) or len(request_id)>128:raise ValueError('invalid request id')
            if request_id in self.actions and action!='disable':return
            self.actions.append(request_id)
        now=time.monotonic() if now is None else now
        try:
            if action not in self.allowed_actions():raise ValueError('当前状态不允许此操作；故障须本地处理')
            if action=='disable':
                if not self.disable('web disable'):raise RuntimeError('未确认双臂失能')
            elif action=='enable':self.enable(now)
            elif action in ('hold','stop','gravity','vr'):
                if action=='vr':
                    if now-self.enable_time<self.config['ramp_s']:raise ValueError('请等待使能力矩渐入完成')
                    # No pose gate: the arm is already AT this pose (it is by
                    # definition reachable); command paths clamp targets into
                    # the taught interval, so entry cannot command anything new.
                was_gravity=self.sim.mode=='gravity'
                self.reset_targets()
                if action=='vr':self.sim.basis=None;self.sim.session=None
                self.sim.mode='hold' if action=='stop' else action
                if was_gravity and action!='gravity':self.position_ramp=now
            elif action=='strong':
                if now-self.enable_time<self.config['ramp_s']:raise ValueError('请等待使能力矩渐入完成')
                was_gravity=self.sim.mode=='gravity'
                self.reset_targets()            # freeze at the measured pose (clears any previous strong state)
                self.sim.mode='strong'
                if was_gravity:self.position_ramp=now   # stiffness comes back over ramp_s, no jump
                self.start_strong(now)
            elif action=='goto':
                if now-self.enable_time<self.config['ramp_s'] or now-self.position_ramp<self.config['ramp_s']:
                    raise ValueError('请等待力矩/位置刚度渐入完成')
                if any(abs(r['dq_rad_s'])>.15 for side,f in self.frames.items()
                           for i,r in f.items() if i not in self.passive_joints):
                    raise ValueError('请先保持，待双臂停稳后再移动')
                target=jog  # reuse the jog kwarg for goto target
                if not isinstance(target,dict) or not target:
                    raise ValueError('goto 需要目标姿态，例如 {"left": {"j1": -24.8, ...}, "right": {...}}')
                deltas={}
                for sd in SIDES:
                    sd_tgt=target.get(sd,{})
                    for k,v in sd_tgt.items():
                        if not (isinstance(k,str) and k.lower() in ('j1','j2','j3','j4','j5','j6','j7') and isinstance(v,(int,float))):
                            raise ValueError(f'goto 参数无效：{sd}/{k}')
                        j=int(k.lower()[1])
                        if j in self.passive_joints:continue
                        current=math.degrees(self.frames[sd][j]['q_rad'])
                        deltas[k]=v-current
                if not deltas:raise ValueError('goto 目标与当前位置相同')
                self.start_jog(now,{int(k.lower()[1]):float(v) for k,v in deltas.items()})
            elif action=='record':
                if self.sim.mode!='gravity':raise ValueError('录制需要在重力补偿模式下进行')
                self.recording={'start':now,'frames':[]}
                self.event('record_start')
                print('开始录制拖动轨迹…（结束请发 record_stop）',flush=True)
            elif action=='record_stop':
                self._finish_recording()
            elif action=='replay':
                if self.last_recording is None:raise ValueError('没有已录制的轨迹，请先 record')
                if now-self.enable_time<self.config['ramp_s'] or now-self.position_ramp<self.config['ramp_s']:
                    raise ValueError('请等待力矩/位置刚度渐入完成')
                if any(abs(r['dq_rad_s'])>.15 for side,f in self.frames.items()
                           for i,r in f.items() if i not in self.passive_joints):
                    raise ValueError('请先保持，待双臂停稳后再执行回放')
                route=self.last_recording
                if route.get('raw'):
                    self.reset_targets()
                    err=self._start_raw_replay(route['raw'],now)
                    self.sim.mode='moving_route'
                    self.event('replay_start',start_error_deg={k:math.degrees(v) for k,v in err.items()},strong_pd=bool(self.raw_replay_strong),raw=True)
                    print('开始原样回放（'+('全力矩' if self.raw_replay_strong else '普通刚度')+'、按录制时间逐帧）：先平滑移到录制起点'
                          +f"（左 {math.degrees(err['left']):.0f}°、右 {math.degrees(err['right']):.0f}°）…",flush=True)
                else:
                    err={sd:float(np.max(np.abs(np.array([self.frames[sd][i]['q_rad'] for i in IDS if i not in self.passive_joints])
                         -np.array([route['paths'][sd][0][i-1] for i in IDS if i not in self.passive_joints])))) for sd in SIDES}
                    self._load_sync_route(self._replay_with_approach(route))
                    self.reset_targets()
                    self.start_sync_route(now,back=False)
                    self.sim.mode='moving_route'
                    self.event('replay_start',start_error_deg={k:math.degrees(v) for k,v in err.items()},
                               strong_pd=bool(self.route.get('strong_pd')))
                    print('开始回放（'+('全力矩' if self.route.get('strong_pd') else '普通刚度、平滑轨迹')+'）：先平滑移到录制起点'
                          +f"（左 {math.degrees(err['left']):.0f}°、右 {math.degrees(err['right']):.0f}°）…",flush=True)
            elif action=='jog':
                if now-self.enable_time<self.config['ramp_s'] or now-self.position_ramp<self.config['ramp_s']:
                    raise ValueError('请等待力矩/位置刚度渐入完成')
                if any(abs(r['dq_rad_s'])>.15 for side,f in self.frames.items()
                           for i,r in f.items() if i not in self.passive_joints):
                    raise ValueError('请先保持，待双臂停稳后再微调')
                deltas=jog
                if not isinstance(deltas,dict) or not deltas:
                    raise ValueError('jog 需要非空参数，例如 {"j1": 15}')
                active=np.zeros(7,bool);amount=[]
                for k,v in deltas.items():
                    if not (isinstance(k,str) and k.lower() in ('j1','j2','j3','j4','j5','j6','j7') and isinstance(v,(int,float)) and math.isfinite(v)):
                        raise ValueError(f'jog 参数无效：{k!r}')
                    j=int(k.lower()[1])
                    if j in self.passive_joints:
                        raise ValueError(f'J{j} 为被动关节（机械限位承力），不能驱动')
                    active[j-1]=True;amount.append(abs(float(v)))
                if math.radians(max(amount))>self.ROUTE_APPROACH_MAX:
                    raise ValueError(f'单次 jog 上限 {math.degrees(self.ROUTE_APPROACH_MAX):.0f}°，当前 {max(amount):.0f}°')
                self.start_jog(now,{int(k.lower()[1]):float(v) for k,v in deltas.items()})
            elif action in ('route','route_back'):
                if now-self.enable_time<self.config['ramp_s'] or now-self.position_ramp<self.config['ramp_s']:
                    raise ValueError('请等待力矩/位置刚度渐入完成')
                if any(abs(r['dq_rad_s'])>.15 for side,f in self.frames.items()
                           for i,r in f.items() if i not in self.passive_joints):
                    raise ValueError('请先保持，待双臂停稳后再执行示教路径')
                if self.route.get('lift_raw') is not None:
                    if not self.lift or self.lift.row is None:raise ValueError('示教路径要求升降在线（它是在固定升降高度下示教的）')
                    d=abs(wrap_delta_rad(self.lift.row['angle_rad']-self.route['lift_raw']))
                    if d>self.route['lift_tol']:
                        raise ValueError(f'升降高度与示教时不一致（电机角差 {d:.2f} rad，允许 {self.route["lift_tol"]:.2f}）：请先把升降调回示教高度')
                phases=None if self.route.get('sync') else (self.route['back_phases'] if action=='route_back' else self.route['phases'])
                err=self.route_start_error(phases,back=action=='route_back')
                worst=max(err.values())
                if worst>self.ROUTE_APPROACH_MAX:
                    side=max(err,key=err.get)
                    raise ValueError(f'{side} 臂离示教起点太远（最大偏差 {math.degrees(worst):.1f}°，自动并入上限 {math.degrees(self.ROUTE_APPROACH_MAX):.0f}°）：请先手动回到初始姿态附近')
                self.reset_targets()
                if self.route.get('sync'):self.start_sync_route(now,back=action=='route_back')
                else:self.start_route(now,phases)
                self.sim.mode='moving_route'
                self.event('route_start',name=self.route['name'],direction='back' if action=='route_back' else 'forward',
                           start_error_deg={k:math.degrees(v) for k,v in err.items()})
            elif action in ('ready','zero'):
                if now-self.enable_time<self.config['ramp_s']:raise ValueError('请等待使能力矩渐入完成')
                self.legal_pose(margin=False)
                if any(abs(r['dq_rad_s'])>.15 for side,f in self.frames.items()
                           for i,r in f.items() if i not in self.passive_joints):
                    raise ValueError('请先保持，待双臂停稳后切换姿态')
                targets={side:(np.zeros(7) if action=='zero' else a['home'].copy()) for side,a in self.sim.arms.items()}
                for side,s in self.sessions.items():
                    for i in IDS:
                        if i in self.passive_joints:
                            continue
                        # Model zero may be on an actual soft limit, never beyond it.
                        s.model[i].check(targets[side][i-1],0. if action=='zero' else s.safety.limit_margin_rad)
                before={side:np.array([self.frames[side][i]['q_rad'] for i in IDS]) for side in SIDES}
                active=np.array([i not in self.passive_joints for i in IDS])
                delta=max(float(np.max(np.abs((targets[s]-before[s])[active]))) for s in SIDES)
                duration=max(self.config['transition_min_s'],1.875*delta/self.config['target_speed_rad_s'],
                             math.sqrt((10/math.sqrt(3))*delta/self.config['target_accel_rad_s2']))
                self.reset_targets()
                self.transition={'before':before,'after':targets,'start':now,'duration':duration,'name':action}
                self.sim.mode='moving_'+action
                self.position_ramp=now
            self.last_action={'id':request_id,'action':action,'ok':True,'message':'已执行'}
        except ValueError as exc:
            self.last_action={'id':request_id,'action':action,'ok':False,'message':str(exc)}
        self.event('action',result=self.last_action)

    def soften(self,reason,now):
        """Position fault -> hold in place, enabled, in this same cycle.

        Operator decision (loaded 4 kg rig, 2026-11-15): keep active support.
        The rejected position frame was never written; targets are recaptured
        from live feedback so the arm freezes exactly where it physically is.
        Position modes stay locked until a local restart. Returns False when
        even the hold frame cannot be sent -- the caller then disables.
        """
        if not (self.gravity_fallback and self.enabled and self.sim.mode!='gravity'):
            return False
        try:
            self.reset_targets()
            self.sim.mode='hold'
            self.motion_inhibit={'reason':'position_fault','action':'hold_fallback','message':
                f'位置保护触发（{reason}）：已保持当前位置（使能不变，双臂仍托着）；'
                '位置模式已锁定，需本地重启入口。'}
            self.soft_fault=reason
            # tolerate_speed: this frame IS the deceleration command (targets
            # recaptured at the measured pose, dq=0); refusing to write it
            # because the joint is still fast would leave nothing but disable.
            # Repeated cycles keep softening while the joint slows, then the
            # normal guards resume.
            for side in SIDES:
                pending,_=self.position_frame(side,now,1/self.config['requested_hz'],tolerate_speed=True)
                for cmd in pending:
                    if self.interrupt():raise HardwareStop('web disable')
                    if len(cmd)==5:
                        i,kp,kd,q,tau=cmd;dq=0.
                    else:i,kp,kd,q,dq,tau=cmd
                    self.sessions[side].bus.control_mit(i,kp,kd,q,dq=dq,tau=tau)
            if self.lift:
                lift_cmd=self.lift.prepare(now,1/self.config['requested_hz'],False)[0]
                if lift_cmd is not None:
                    i,kp,kd,q,dq,tau=lift_cmd
                    self.lift.bus.control_mit(i,kp,kd,q,dq=dq,tau=tau)
        except HardwareStop:
            self.disable('web disable')
            return True
        except Exception as exc:
            self.event('hold_fallback_failed',cause=reason,error=f'{type(exc).__name__}: {exc}')
            return False
        self.last_action={'id':None,'action':'hold','ok':False,'message':self.motion_inhibit['message']}
        # A persistent cause re-enters every cycle: report once per second.
        if now-self._soft_last>1.:
            self._soft_last=now
            self.event('hold_fallback',cause=reason,message=self.motion_inhibit['message'])
            print(self.motion_inhibit['message'],flush=True)
        return True

    def connection_lost(self,reason='connection lost'):
        # Full-torque hold is position holding: controller input loss changes nothing,
        # so it must not knock the arms back to normal stiffness.
        if self.enabled and self.sim.mode!='strong':
            self.action('hold')
            self.event('input_lost',reason=reason)

    def ramp(self,now,start):
        return .5*(1-math.cos(math.pi*min(1.,max(0.,(now-start)/self.config['ramp_s']))))

    def position_frame(self,side,now,dt,tolerate_speed=False):
        s=self.sessions[side];a=self.sim.arms[side];frame=self.frames[side]
        g=s.gravity.torque({i:r['q_rad'] for i,r in frame.items()})
        ramp=self.ramp(now,self.enable_time)
        stiffness=self.ramp(now,self.position_ramp)
        # Drag intentionally uses partial compensation. Position holding needs
        # its own feedforward calibration; do not inherit drag tuning blindly.
        scales=self.config.get('position_gravity_scales',{}).get(side,
            s.config.get('gravity_scales',[s.config['gravity_scale']]*7))
        drag_scales=s.config.get('gravity_scales',[s.config['gravity_scale']]*7)
        pending,rows=[],{}
        for i in IDS:
            row,spec=frame[i],s.model[i]
            q=float(a['command'][i-1]);v=float(a['velocity'][i-1])
            values=[q,v,g[i],row['q_rad'],row['dq_rad_s'],row['torque_feedback_nm'],row['feedback_monotonic_s']]
            if not all(math.isfinite(x) for x in values):raise RuntimeError(f'{side} J{i}: invalid frame')
            if i in self.passive_joints:
                motor_q=float(row.get('angle_rad',spec.joint_to_motor(row['q_rad'])))
                pending.append((i,0.,0.,motor_q,0.,0.))
                rows[str(i)]={**row,'target_rad':row['q_rad'],'target_velocity_rad_s':0.,
                              'leash_clamped':False,'actual_overspeed':False,'kp':0.,'kd':0.,
                              'gravity_model_nm':g[i],'feedforward_nm':0.,'feedforward_scale':0.,
                              'pd_nm':0.,'command_estimate_nm':0.,'passive':True,
                              'motor_position_field_rad':motor_q}
                continue
            fresh=row.get('carried') or time.monotonic()-row['feedback_monotonic_s']<=s.config['max_feedback_age_s']
            if row['state_code']!=1 or not fresh:
                raise RuntimeError(f'{side} J{i}: invalid/stale motor state')
            # Hold may capture an out-of-workspace measured pose. It never
            # commands a return or allows further positional travel outside it.
            if self.sim.mode not in ('hold','strong'):
                margin=0. if self.sim.mode=='moving_zero' else s.safety.limit_margin_rad
                if self.sim.mode=='moving_ready':margin=0. # zero-to-ready may start on the stop
                if self.transition:
                    initial=self.transition['before'][side][i-1]
                    q=float(np.clip(q,min(spec.lower_rad,initial),max(spec.upper_rad,initial)))
                elif self.route_run:
                    # The taught path went here by hand: its own range is legal.
                    lo,hi=self.route_run['range'][side]
                    q=float(np.clip(q,lo[i-1],hi[i-1]))
                elif not (self.sim.mode=='vr'
                          and min(spec.lower_rad+margin,self.previous[side][i-1])-1e-10<=q
                          <=max(spec.upper_rad-margin,self.previous[side][i-1])+1e-10):
                    lo=spec.lower_rad+margin;hi=spec.upper_rad-margin
                    if self.sim.mode=='vr':   # clamp at the limit, keep running
                        lo=min(lo,self.previous[side][i-1]);hi=max(hi,self.previous[side][i-1])
                    q=float(np.clip(q,lo,hi))
            # Raw replay reproduces the recorded hand speed, so its own cap applies instead.
            speed_cap=self.RAW_SPEED_CAP if (self.route_run and self.route_run.get('raw')) else self.config['target_speed_rad_s']
            v=float(np.clip(v,-speed_cap,speed_cap))
            # Clamp-at-limit policy (operator, 2026-11-15): rate-limit the
            # step, leash the tracking error to its limit around the MEASURED
            # pose, and record overspeed -- instead of tripping to a stop.
            step_cap=max(.001,speed_cap*dt*1.05)
            q=float(np.clip(q,self.previous[side][i-1]-step_cap,self.previous[side][i-1]+step_cap))
            leash=self.config['tracking_error_rad']
            route_strong=self.route_run and self.route.get('strong_pd')
            if self.strong or route_strong:
                skp,_,scap=self.strong_gains(i) if self.strong else (self.STRONG_KP[i-1],self.STRONG_KD[i-1],self.STRONG_CAP[i-1])
                leash=max(leash,scap/max(skp,1e-6))
            error=q-row['q_rad']
            leashed=False
            if abs(error)>leash:
                q=row['q_rad']+math.copysign(leash,error)
                v=math.copysign(min(abs(v),self.config['target_speed_rad_s']),v)
                leashed=True
            speed_limit=self.config['actual_speed_limit_rad_s']
            if side in self.speed_pauses:speed_limit=self.config.get('hard_actual_speed_limit_rad_s',speed_limit)
            overspeed=abs(row['dq_rad_s'])>speed_limit
            motor_q=float(np.clip(spec.joint_to_motor(q),-12.5,12.5))   # re-encode AFTER the clamps
            kp=float(self.config['kp'][i-1])*stiffness
            kd=float(self.config['kd'][i-1])
            if self.strong or route_strong:
                skp,skd,_=self.strong_gains(i) if self.strong else (self.STRONG_KP[i-1],self.STRONG_KD[i-1],self.STRONG_CAP[i-1])
                kp=skp*stiffness;kd=skd
            # Blend when switching out of gravity drag; no instantaneous
            # increase from partial drag compensation to position holding.
            ff_scale=drag_scales[i-1]+stiffness*(scales[i-1]-drag_scales[i-1])
            ff=ramp*ff_scale*g[i]
            pd=kp*(q-row['q_rad'])+kd*(v-row['dq_rad_s'])
            cap=self.STRONG_CAP[i-1] if (self.strong or route_strong) else s.config['torque_limit_nm'][i-1]
            kp,kd,ff,pd,limited=saturate(kp,kd,ff,pd,cap)
            pending.append((i,kp,kd,motor_q,v/spec.direction,ff/spec.direction))
            rows[str(i)]={**row,'target_rad':q,'target_velocity_rad_s':v,'leash_clamped':leashed,'actual_overspeed':overspeed,'kp':kp,'kd':kd,
                          'gravity_model_nm':g[i],'feedforward_nm':ff,'feedforward_scale':ff_scale,
                          'pd_nm':pd,'command_estimate_nm':ff+pd,**limited}
        return pending,rows

    def update_speed_pauses(self,now):
        if 'hard_actual_speed_limit_rad_s' not in self.config or self.sim.mode not in ('vr','hold'):return
        soft=self.config['actual_speed_limit_rad_s'];hard=self.config['hard_actual_speed_limit_rad_s']
        for side,a in self.sim.arms.items():
            speed=max(abs(r['dq_rad_s']) for i,r in self.frames[side].items()
                      if i not in self.passive_joints)
            if speed>hard and now-self._overspeed_last.get((side,'hard'),-9)>1:
                self._overspeed_last[(side,'hard')]=now
                self.event('actual_overspeed',side=side,actual_speed_rad_s=speed)
            entry=self.speed_pauses.get(side)
            if speed>soft:
                if entry is None:
                    entry={'started':now,'stable_since':None};self.speed_pauses[side]=entry
                    self.event('tracking_paused',side=side,reason='speed',actual_speed_rad_s=speed)
                entry['stable_since']=None
                if now-entry['started']>.5 and now-self._overspeed_last.get((side,'pers'),-9)>1:
                    self._overspeed_last[(side,'pers')]=now
                    self.event('persistent_actual_overspeed',side=side,actual_speed_rad_s=speed)
            elif entry is not None:
                if speed<soft*.6:
                    if entry['stable_since'] is None:entry['stable_since']=now
                    if now-entry['stable_since']>=.2:
                        del self.speed_pauses[side];a['motion_block']=None
                        self.event('tracking_resumed',side=side,reason='speed_recovered')
                        continue
                else:entry['stable_since']=None
            if side in self.speed_pauses:
                a['motion_block']={'reason':'speed','message':'速度偏高，暂停跟随并保持支撑；停稳后自动恢复。'}
                self.sim.pause_arm(a,a['motion_block'])

    def reject_invalid_vr_commands(self):
        if self.sim.mode!='vr':return
        for side,a in self.sim.arms.items():
            bad=~np.isfinite(a['command'])
            if bad.any():
                a['command']=np.where(bad,self.previous[side],a['command'])
                self.event('nonfinite_command_replaced',side=side,joints=[int(i)+1 for i in np.flatnonzero(bad)])
            s=self.sessions[side]
            for i in IDS:
                if i in self.passive_joints:
                    continue
                lo=min(s.model[i].lower_rad+s.safety.limit_margin_rad,self.previous[side][i-1])
                hi=max(s.model[i].upper_rad-s.safety.limit_margin_rad,self.previous[side][i-1])
                a['command'][i-1]=float(np.clip(a['command'][i-1],lo,hi))

    def cycle(self,packets,now=None,interrupt=lambda:False,target_provider=None):
        """Read -> input -> IK -> validate BOTH -> send. Faults latch until restart."""
        now=time.monotonic() if now is None else now
        self.interrupt=interrupt
        try:
            if interrupt():raise HardwareStop('web disable')
            if self.fault and not self.enabled:
                for p,t in packets:
                    if isinstance(p,dict) and p.get('action')=='disable':
                        self.action('disable',p.get('request_id'),now)
                        break
                return
            if self.enabled and self.last_tick is not None and now-self.last_tick>self.config['max_cycle_s']:
                # Host hiccup. The motors keep their last command and dt below is
                # clamped; fresh feedback is read this cycle. Record, never disable.
                if now-self._overspeed_last.get(('host','gap'),-9)>1:
                    self._overspeed_last[('host','gap')]=now
                    self.event('cycle_gap',gap_s=now-self.last_tick)
            period=1/self.config['requested_hz'] if self.last_tick is None else now-self.last_tick
            dt=min(max(period,.001),.05)
            self.last_tick=now
            phase=time.monotonic()
            self.read(1 if self.enabled else 0)
            read_done=time.monotonic()
            input_count=len(packets)
            enable_handoff_ms=0.
            packets=coalesce_inputs(packets)
            fresh_pose=any(isinstance(p,dict) and 'action' not in p and now-t<=self.config['input_timeout_s'] for p,t in packets)
            # A disable in a batch wins over all older/later enable or pose packets.
            stops=[p for p,t in packets if isinstance(p,dict) and p.get('action')=='disable']
            if stops:
                p=stops[-1];self.action('disable',p.get('request_id'),now);return
            if self.enabled and self.last_packet is not None and now-self.last_packet>self.config['connection_timeout_s']:
                if self.sim.mode not in ('hold','strong','moving_route'):self.connection_lost('heartbeat timeout')   # a console-started route needs no controller stream
            for p,received in packets:
                if interrupt():raise HardwareStop('web disable')
                if p is None:
                    if self.lift and not self.web_lift_fresh(received):self.lift.set_request(None,received)
                    self.connection_lost();continue
                if now-received>self.config['input_timeout_s']:
                    if isinstance(p,dict) and 'action' not in p and not fresh_pose:
                        self.connection_lost('stale pose')
                    continue
                if not isinstance(p,dict) or not isinstance(p.get('session'),str):
                    self.connection_lost('invalid packet');continue
                # Only controller pose packets prove the operator's input link is alive.
                # Console actions (route/hold/...) must NOT refresh this timer: a console
                # command starts no ongoing stream, and treating it as a heartbeat makes
                # any console-triggered motion abort 0.8 s later as a false input loss.
                if 'action' not in p:self.last_packet=now
                if p.get('action') in self.LIFT_WEB:
                    # Console hold-to-move lift buttons are not mode actions: no request id,
                    # no last_action, no heartbeat. The lift's own deadman ends the motion.
                    self.web_lift_request(p['action'],received)
                    continue
                if 'action' in p:
                    was_enabled=self.enabled
                    self.action(p['action'],p.get('request_id'),now,jog=p.get('jog'))
                    if self.enabled and not was_enabled:
                        # Enable performs serial enable/readback transactions,
                        # outside the streaming control deadline. Start the first
                        # frame with a new clock AND new enabled-state feedback.
                        # Never reuse the pre-enable time for ramp/age checks or
                        # replay later commands from the disabled input batch.
                        handoff=time.monotonic()
                        enable_handoff_ms=(handoff-now)*1000
                        now=phase=handoff
                        period=1/self.config['requested_hz']
                        dt=min(max(period,.001),.05)
                        self.last_tick=now
                        self.last_packet=now
                        self.read(1)
                        read_done=time.monotonic()
                        break
                elif self.enabled:
                    if self.lift:
                        from .vr_lift import lift_command
                        if not self.web_lift_fresh(received):self.lift.set_request(lift_command(p),received)
                    old_session=self.sim.session
                    before={side:(a['engaged'],a['origin']) for side,a in self.sim.arms.items()}
                    try:
                        self.sim.accept(p,received)
                        if any(before[side][0] and not a['engaged'] and not a['released']
                               for side,a in self.sim.arms.items()):
                            self.connection_lost('controller tracking lost')
                        for side,a in self.sim.arms.items():
                            if old_session!=self.sim.session or (before[side][0] and not a['engaged']) or (before[side][1] is not None and a['origin'] is None):
                                self.previous[side]=a['command'].copy()
                    except (ValueError,TypeError,KeyError):self.connection_lost('invalid pose')
            if not self.enabled:
                if now-self.last_mirror_feedback>=.1:
                    self.event('mirror_feedback',frames=self.frames)
                    self.last_mirror_feedback=now
                return
            input_done=time.monotonic()
            # Local commissioning only: supplied by the dedicated probe CLI,
            # never by a browser packet. All dual-frame guards below still apply.
            if target_provider is not None:
                if not self.authorized or self.sim.mode not in ('probe','vr'):
                    raise RuntimeError('probe target provider requires authorized probe/VR mode')
                target_provider(self,now,dt)
            if self.sim.mode=='vr' and any(a['engaged'] or a.get('trigger_input_valid') for a in self.sim.arms.values()) and now-self.sim.last_receive>self.config['input_timeout_s']:
                self.connection_lost('pose timeout')
            self.update_speed_pauses(now)
            self.update_strong(now)
            if self.transition:
                tr=self.transition;u=min(1.,max(0.,(now-tr['start'])/tr['duration']))
                h=10*u**3-15*u**4+6*u**5
                dh=(30*u**2-60*u**3+30*u**4)/tr['duration']
                for side,a in self.sim.arms.items():
                    delta=tr['after'][side]-tr['before'][side]
                    a['command']=tr['before'][side]+h*delta;a['velocity']=dh*delta
                if u>=1:
                    settled=all(abs(tr['after'][side][i-1]-self.frames[side][i]['q_rad'])<math.radians(1)
                                and abs(self.frames[side][i]['dq_rad_s'])<.03
                                for side in SIDES for i in IDS if i not in self.passive_joints)
                    if settled:self.sim.mode='hold';self.transition=None
                    elif now-tr['start']>tr['duration']+self.config['settle_timeout_s']:
                        # An unmet accuracy criterion is not loss of the torque
                        # control channel. Preserve the SAME final targets and
                        # feedforward/PD: recapturing q here would drop restoring
                        # torque. Full frame guards below still decide if output
                        # is valid; bus/state/torque/speed faults still disable.
                        self.motion_inhibit={
                            'reason':'transition_not_settled','action':tr['name'],
                            'message':'姿态未到位：继续保持原目标与重力补偿，运动已锁定；请承托并检查。',
                            'joint_error_rad':{side:[float(tr['after'][side][i-1]-self.frames[side][i]['q_rad'])
                                                      for i in IDS if i not in self.passive_joints] for side in SIDES}}
                        for a in self.sim.arms.values():a['velocity'][:]=0.
                        self.transition=None
                        self.sim.mode='hold'
                        self.last_action={'id':None,'action':tr['name'],'ok':False,
                                          'message':self.motion_inhibit['message']}
                        self.event('transition_not_settled',**self.motion_inhibit)
                        print(self.motion_inhibit['message'],flush=True)
            elif self.route_run:
                if self.route_run.get('raw'):self.advance_raw_replay(now)
                elif self.route_run.get('sync'):self.advance_sync_route(now)
                else:self.advance_route(now)
            elif self.sim.mode=='vr':self.sim.update(now,dt)
            self.reject_invalid_vr_commands()
            ik_done=time.monotonic()
            # --- Record gravity-drag trajectory ---
            if self.recording is not None and self.sim.mode=='gravity':
                snap={'t':now}
                for sd in SIDES:
                    snap[sd]=[float(self.frames[sd][i]['q_rad']) for i in IDS]
                    if self.grippers and self.grippers.rows.get(sd):
                        snap[sd+'_grip']=float(self.grippers.rows[sd]['angle_rad'])
                self.recording['frames'].append(snap)
            if self.recording is not None and now-self.recording['start']>=self.RECORD_MAX_S:
                try:
                    msg=self._finish_recording(auto=True)
                    self.last_action={'id':None,'action':'record_stop','ok':True,'message':msg}
                except Exception as exc:
                    self.last_action={'id':None,'action':'record_stop','ok':False,'message':f'自动停止录制失败：{exc}'}
                    print(self.last_action['message'],flush=True)
            pending,rows={},{}
            for side in SIDES:
                if self.sim.mode=='gravity':
                    s=self.sessions[side]
                    pending[side],rows[side]=s.prepare_frame(self.frames[side],s.config['gravity_scale']*self.ramp(now,self.enable_time))
                else:pending[side],rows[side]=self.position_frame(side,now,dt)
                if self.grippers:
                    cmd,row=self.grippers.prepare(side,self.sim.mode,self.sim.arms[side],dt,self.ramp(now,self.enable_time))
                    if cmd is not None:pending[side].append(cmd)
                    rows[side]['8']=row
            lift_cmd=None
            if self.lift:
                # Moves only in plain hold/vr; during pose transitions, gravity
                # drag or a motion lock it decelerates and holds its height.
                allowed=(self.sim.mode in ('hold','vr','strong') and self.transition is None
                         and not self.motion_inhibit)
                lift_cmd,self.lift_row=self.lift.prepare(now,dt,allowed)
            validate_done=time.monotonic()
            if validate_done-now>self.config['max_cycle_s']:
                # Inputs are older than the budget: skip this cycle's writes
                # (motors keep the previous command) and recompute next cycle.
                self.event('frame_skipped',elapsed_s=validate_done-now)
                return
            # Interrupt also checked between CAN writes, with only this thread
            # owning the bus. Partial writes still enter full dual cleanup.
            for side in SIDES:
                for cmd in pending[side]:
                    if interrupt():raise HardwareStop('web disable')
                    if len(cmd)==5:
                        i,kp,kd,q,tau=cmd;dq=0.
                    else:i,kp,kd,q,dq,tau=cmd
                    self.sessions[side].bus.control_mit(i,kp,kd,q,dq=dq,tau=tau)
            if lift_cmd is not None:
                if interrupt():raise HardwareStop('web disable')
                i,kp,kd,q,dq,tau=lift_cmd
                self.lift.bus.control_mit(i,kp,kd,q,dq=dq,tau=tau)
            self.previous={side:a['command'].copy() for side,a in self.sim.arms.items()}
            self.last_rows=rows
            end=time.monotonic()
            active={};warnings=[]
            for side,axes in rows.items():
                for motor,r in axes.items():
                    if r.get('torque_saturated') or r.get('feedback_over_budget'):
                        key=(side,str(motor));started=self.effort_started.get(key,end)
                        active[key]=started
                        warnings.append({'side':side,'motor':int(motor),
                            'duration_s':round(end-started,3),
                            'torque_saturated':bool(r.get('torque_saturated')),
                            'feedback_over_budget':bool(r.get('feedback_over_budget')),
                            'measured_nm':r.get('torque_feedback_nm'),
                            'requested_nm':r.get('requested_estimate_nm'),
                            'limited_nm':r.get('command_estimate_nm'),
                            'limit_nm':r.get('torque_limit_nm')})
            self.effort_started=active;self.effort_warnings=warnings
            self.timing={'period_ms':round(period*1000,2),'read_ms':round((read_done-phase)*1000,2),
                'input_ms':round((input_done-read_done)*1000,2),'ik_ms':round((ik_done-input_done)*1000,2),
                'validate_ms':round((validate_done-ik_done)*1000,2),'write_ms':round((end-validate_done)*1000,2),
                'cycle_ms':round((end-now)*1000,2),'input_packets':input_count,'applied_packets':len(packets),
                'enable_handoff_ms':round(enable_handoff_ms,2),
                'pose_age_ms':round((now-self.sim.last_receive)*1000,2) if math.isfinite(self.sim.last_receive) else None}
            self.event('sample',mode=self.sim.mode,arms=rows,cycle_s=end-now,timing=self.timing,
                effort_warnings=self.effort_warnings,lift=self.lift_row,
                tracking=self.sim.trace(),
                teleop={side:{'engaged':a['engaged'],'tcp_error_m':a['error_m'],'rotation_error_rad':a['error_rad']} for side,a in self.sim.arms.items()})
        except HardwareStop:
            self.disable('web disable')
        except FeedbackLost as exc:
            self.disable(f'FeedbackLost: {exc}',fault=True)
        except Exception as exc:
            # Unforeseen/guard exceptions: freeze in place and keep supporting.
            # Disable only when even the hold frame cannot be written.
            if not self.soften(f'{type(exc).__name__}: {exc}',now):
                self.disable(f'{type(exc).__name__}: {exc}',fault=True)
        except BaseException as exc:
            self.disable(f'{type(exc).__name__}: {exc}',fault=True)
            if isinstance(exc,(KeyboardInterrupt,SystemExit)):raise

    def status(self):
        result=self.sim.status()
        result['control']={'backend':'hardware','mode':self.sim.mode,'enabled':self.enabled,
            'gravity_enabled':self.enabled,'allowed_actions':self.allowed_actions(),
            'last_action':self.last_action,'fault':self.fault,'soft_fault':self.soft_fault,'local_authorized':self.authorized,
            'motion_inhibit':self.motion_inhibit,'route_available':self.route is not None,
            'passive_joints':sorted(self.passive_joints),
            'passive_joint_label':('、'.join(f'J{i}' for i in sorted(self.passive_joints))+
                                   ' 不使能：靠机械限位承力') if self.passive_joints else None,
            'passive_feedback_stale':{side:list(joints) for side,joints in self.passive_feedback_stale.items() if joints},
            'strong':None if not self.strong else {'stage':self.strong['stage'],'stages':len(self.STRONG_STAGES),'locked':self.strong['locked'],'note':self.strong['note'],
                'remaining_s':None if self.strong['full_since'] is None else max(0.,self.STRONG_LIMIT_S-(time.monotonic()-self.strong['full_since']))},
            'disabled_confirmed':self.disable_confirmed,'gripper_enabled':bool(self.grippers) and self.enabled}
        result['control']['disable_errors']=list(self.last_disable_errors)
        result['control']['effort_warnings']=list(self.effort_warnings)
        result['startup']={'active':self.transition is not None,
            'remaining_s':round(max(0.,self.transition['start']+self.transition['duration']-time.monotonic()),1) if self.transition else 0.}
        result['grippers']=self.grippers.status(self.enabled) if self.grippers else {'calibrated':False}
        result['lift']=self.lift.status(self.enabled) if self.lift else {'configured':False}
        result['timing']=self.timing
        result['scene']='real-teleop'
        return result
