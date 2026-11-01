"""Shared physical access and telemetry. Hardware imports are lazy."""
from contextlib import ExitStack,contextmanager
import json
from pathlib import Path
import sys
import time
import numpy as np

from ..paths import config_dir, sim_dir

_SIM = sim_dir()
if _SIM is not None:
    sys.path.insert(0, str(_SIM))  # Stage B removes this once sim modules are promoted


@contextmanager
def hardware(log=lambda row:None):
    from serial.tools import list_ports
    from check_dual_motors import resolve_dual_ports
    from gravity_drag import GravityDragSession
    from ir_openarm.bus import OpenArmBus
    from ir_openarm.identification import settings
    from ir_openarm.vr_hardware import DualHardwareVR,validate_config
    from vr_core import DualArmVR
    configs={s:settings(config_dir()/f'gravity_drag_{s}.json') for s in ('left','right')}
    ports=resolve_dual_ports(json.loads((config_dir()/'dual_arm_ports.json').read_text()),list(list_ports.comports()))
    c=validate_config(json.loads((config_dir()/'vr_hardware.json').read_text()))
    with ExitStack() as stack:
        sessions={s:GravityDragSession(stack.enter_context(OpenArmBus(ports[s]['device'],timeout=.08,retries=2)),configs[s]) for s in configs}
        backend=DualHardwareVR(sessions,DualArmVR(task='teleop'),c,log)
        backend.preflight()
        try:yield backend,ports
        finally:
            if backend.enabled:backend.disable('commissioning cleanup')


def metrology(backend):
    rows={}
    for side,a in backend.sim.arms.items():
        frame=backend.frames.get(side,{})
        if not frame:continue
        bid=a['tcp'];d=backend.sim.data
        rows[side]=dict(q_rad=[frame[i]['q_rad'] for i in range(1,8)],
             dq_rad_s=[frame[i]['dq_rad_s'] for i in range(1,8)],
             feedback_monotonic_s=min(frame[i]['feedback_monotonic_s'] for i in range(1,8)),
             flange_position_m=d.xpos[bid].tolist(),flange_rotation=d.xmat[bid].reshape(3,3).tolist(),
             tcp_position_m=backend.sim.tcp(side)[0].tolist())
    return rows


def hold_metrics(rows,minimum_seconds=10.):
    if not rows:raise ValueError('no hold samples')
    duration=rows[-1]['time_s']-rows[0]['time_s']
    result={}
    for side in ('left','right'):
        q=np.array([r['arms'][side]['q_rad'] for r in rows])
        target=np.array([r['targets'][side] for r in rows])
        speed=np.array([r['arms'][side]['dq_rad_s'] for r in rows])
        tcp=np.array([r['arms'][side]['tcp_position_m'] for r in rows])
        if not all(np.isfinite(a).all() for a in (q,target,speed,tcp)):raise ValueError('non-finite hold samples')
        joint_error=float(np.max(np.abs(q-target)))
        drift=float(np.max(np.linalg.norm(tcp-tcp[0],axis=1)))
        peak=float(np.max(np.abs(speed)))
        result[side]=dict(max_joint_error_deg=float(np.rad2deg(joint_error)),tcp_drift_mm=drift*1000,
                          max_speed_rad_s=peak,passed=bool(joint_error<=np.deg2rad(1.5) and drift<=.01 and peak<=.05))
    gaps=np.diff([r['time_s'] for r in rows])
    passed=duration>=minimum_seconds and len(rows)>=minimum_seconds*10 and np.max(gaps,initial=0)<=.2 and all(r['passed'] for r in result.values())
    return dict(backend='hardware',acceptance_step='static_hold',passed=bool(passed),duration_s=duration,
                samples=len(rows),arms=result,measurement='encoder/FK hold, not external TCP accuracy')
