"""Load the explicit empty-arm VR tracking trial profile before opening CAN."""
import copy
import json
import math
from pathlib import Path
from .bounded_compensation import BoundedCompensator
from .vr_hardware import validate_config, DualHardwareVR
from .compensated_hardware import CompensatedHardwareVR


def load_tracking_profile(base, path):
    profile=json.loads(Path(path).read_text())
    responsive=profile.get('name')=='empty_arm_responsive_sim_20261028'
    if profile.get('schema')!=1 or profile.get('name') not in (
            'empty_arm_tracking_20261028','empty_arm_responsive_sim_20261028'):
        raise ValueError('unsupported VR tracking profile')
    c=copy.deepcopy(base);c.update(profile['hardware_overrides']);validate_config(c)
    if responsive:
        permitted={'kp','kd','requested_hz','target_speed_rad_s','target_accel_rad_s2',
                   'actual_speed_limit_rad_s','max_translation_m','target_filter_tau_s',
                   'joint_limit_braking_margin_rad','hard_actual_speed_limit_rad_s'}
        if (set(profile['hardware_overrides'])-permitted
            or profile.get('validation')!='simulation_only'
            or c['target_speed_rad_s']>.35 or c['target_accel_rad_s2']>.8
            or c.get('joint_limit_braking_margin_rad')!=.015
            or not .03<=c.get('target_filter_tau_s',0)<=.06):
            raise ValueError('responsive candidate exceeds offline screening bounds')
    if c['requested_hz']!=60 or (not responsive and c['target_speed_rad_s']>.08) or c['actual_speed_limit_rad_s']>.6:
        raise ValueError('VR tracking profile exceeds introductory trial bounds')
    interval=profile['status_poll_interval_s']
    if not isinstance(interval,(int,float)) or not math.isfinite(interval) or not .0002<=interval<=.002:
        raise ValueError('invalid VR tracking polling interval')
    if profile['velocity_scale_rad_s'] not in (.005,.0075):
        raise ValueError('unvalidated VR compensation smoothing')
    if profile.get('continuous_velocity_feedforward') is not True:
        raise ValueError('VR tracking profile requires velocity transfer')
    bands=profile['bands_nm']
    if set(bands)!= {'left','right'}:raise ValueError('VR tracking bands require both arms')
    for values in bands.values():BoundedCompensator(values,[1.,1.,1.,1.,.3,.3,.2],velocity_scale_rad_s=profile['velocity_scale_rad_s'])
    return c,profile


def tracking_backend(sessions,kinematics,config,log,profile=None):
    if profile is None:return DualHardwareVR(sessions,kinematics,config,log)
    b=CompensatedHardwareVR(sessions,kinematics,config,log,bands_nm=profile['bands_nm'],
        compensation_velocity_scale_rad_s=profile['velocity_scale_rad_s'],continuous_velocity_feedforward=True)
    b.compensation_strength=1.
    return b
