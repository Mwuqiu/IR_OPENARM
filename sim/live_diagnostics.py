"""Simulation-only transport and timing observations; no control decisions."""
from collections import deque
import json
import math
from pathlib import Path
import numpy as np


class LiveDiagnostics:
    def __init__(self,path):
        self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True)
        self.file=self.path.open('x');self.poses=deque(maxlen=600);self.disconnects=0
        self.total=0;self.last_write=None;self.last_source=None;self.source_gaps=deque(maxlen=120)
        self.tracked={'left':False,'right':False}
        self.flight_path=self.path.with_name(self.path.stem+'.flight.jsonl')
        self.flight_file=None;self.flight_buffer=deque(maxlen=180)
        self.flight_until=-math.inf;self.last_plant=None

    def capture(self,packets):
        for p,t in packets:
            if p is None:self.disconnects+=1;self.tracked={'left':False,'right':False};continue
            if not isinstance(p,dict) or 'action' in p or 'controllers' not in p:continue
            self.total+=1;self.poses.append(t)
            self.tracked={s:isinstance(p['controllers'].get(s),dict) and p['controllers'][s].get('tracking_valid') is not False
                          and not p['controllers'][s].get('emulated_position',False) for s in self.tracked}
            stamp=p.get('sample_time_s');session=p.get('session')
            if type(stamp) in (int,float) and math.isfinite(stamp):
                if self.last_source and self.last_source[0]==session and stamp>self.last_source[1]:
                    self.source_gaps.append((stamp-self.last_source[1])*1000)
                self.last_source=(session,stamp)

    def snapshot(self,now,owner):
        recent=[t for t in self.poses if 0<=now-t<=2]
        gaps=np.diff(recent)*1000
        latency=getattr(owner,'latency',0) if owner else 0
        age=(now-self.poses[-1])*1000 if self.poses else None
        return dict(owner_connected=owner is not None,peer=str(getattr(owner,'remote_address','')) if owner else None,
                    websocket_rtt_ms=latency*1000 if latency>0 else None,
                    rtt_note='WebSocket ping/pong RTT, sampled by server keepalive; not motion/display latency',
                    pose_rate_hz=(len(recent)-1)/(recent[-1]-recent[0]) if len(recent)>1 and recent[-1]>recent[0] else 0,
                    arrival_gap_p95_ms=float(np.percentile(gaps,95)) if len(gaps) else None,
                    arrival_gap_max_ms=float(max(gaps)) if len(gaps) else None,
                    source_gap_p95_ms=float(np.percentile(self.source_gaps,95)) if self.source_gaps else None,
                    pose_age_ms=age,tracking_present={s:bool(v and age is not None and 0<=age<=300) for s,v in self.tracked.items()},
                    pose_frames_total=self.total,disconnect_events=self.disconnects)

    def write(self,status,now):
        self.record_flight(status,now)
        if self.last_write is None or now-self.last_write>=.5:
            self.file.write(json.dumps(dict(monotonic_s=now,simulation_only=True,**status),allow_nan=False)+'\n')
            self.file.flush();self.last_write=now

    def record_flight(self,status,now,force_reason=None):
        plant=status.get('plant')
        if plant is None:return
        reasons=[]
        if force_reason:reasons.append(force_reason)
        if self.last_plant is not None:
            if plant['data_time_s']<self.last_plant['data_time_s']:
                reasons.append('physics_time_regression')
            if plant['warning_counts']!=self.last_plant['warning_counts']:
                reasons.append('physics_warning_changed')
        speed=max((abs(v) for a in plant['arms'].values() for v in a['actual_dq_rad_s']),default=0.)
        if speed>2.:
            reasons.append('actual_joint_speed_above_2_rad_s')
        row=dict(monotonic_s=now,simulation_only=True,trigger_reasons=reasons,**status)
        self.last_plant=plant
        if reasons:
            if self.flight_file is None:self.flight_file=self.flight_path.open('x')
            for buffered in self.flight_buffer:
                self.flight_file.write(json.dumps(buffered,allow_nan=False)+'\n')
            self.flight_buffer.clear()
            self.flight_until=now+1.
        if now<=self.flight_until:
            self.flight_file.write(json.dumps(row,allow_nan=False)+'\n')
            self.flight_file.flush()
        else:
            self.flight_buffer.append(row)

    def close(self):
        self.file.close()
        if self.flight_file is not None:self.flight_file.close()
