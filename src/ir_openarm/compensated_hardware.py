"""Experimental hardware adapter retaining DualHardwareVR's full validation path."""
import math
import numpy as np
from .vr_hardware import DualHardwareVR
from .bounded_compensation import BoundedCompensator
from .velocity_feedforward import transfer_velocity
from .effort_limit import saturate


class CompensatedHardwareVR(DualHardwareVR):
    def __init__(self,*args,bands_nm,compensation_velocity_scale_rad_s=.015,continuous_velocity_feedforward=False,compensation_bias_nm=None,compensation_width_nm=None,**kwargs):
        super().__init__(*args,**kwargs)
        if compensation_velocity_scale_rad_s not in (.015,.0075,.005):raise ValueError('compensation velocity scale outside screened experiment')
        self.compensators={s:BoundedCompensator(bands_nm[s],[1.,1.,1.,1.,.3,.3,.2],velocity_scale_rad_s=compensation_velocity_scale_rad_s,bias_nm=compensation_bias_nm[s] if compensation_bias_nm else None,friction_nm=compensation_width_nm[s] if compensation_width_nm else None) for s in ('left','right')}
        self.compensation_velocity_scale_rad_s=compensation_velocity_scale_rad_s
        self.compensation_strength=0.
        self.support_scale=1.
        self.parking_damping_scale=np.ones(7)
        self.continuous_velocity_feedforward=continuous_velocity_feedforward

    def action(self,action,request_id=None,now=None,jog=None):
        before=self.sim.mode
        super().action(action,request_id,now,jog=jog)
        if before=='gravity' and self.sim.mode!='gravity':
            # No compensation was sent during drag. Its dormant state must not
            # reappear as a torque step when the position ramp starts at zero.
            for c in self.compensators.values():c.reset_disabled()

    def position_frame(self,side,now,dt):
        if not math.isfinite(self.support_scale) or not 0<=self.support_scale<=1:
            raise ValueError('invalid parking support scale')
        pending,rows=super().position_frame(side,now,dt)
        strength=self.compensation_strength*self.ramp(now,self.enable_time)*self.ramp(now,self.position_ramp)
        error=np.array([rows[str(i)]['target_rad']-rows[str(i)]['q_rad'] if i not in self.passive_joints else 0. for i in range(1,8)])
        velocity=np.array([rows[str(i)]['target_velocity_rad_s'] if i not in self.passive_joints else 0. for i in range(1,8)])
        extra=self.compensators[side].step(error,velocity,dt,strength)
        result=[]
        for command in pending:
            i,kp,kd,q,v,ff_motor=command;row=rows[str(i)];direction=self.sessions[side].model[i].direction
            if i in self.passive_joints:
                row.update(base_feedforward_nm=0.,compensation_nm=0.,support_scale=1.,kp=0.,kd=0.,pd_nm=0.,
                           feedforward_nm=0.,command_estimate_nm=0.,velocity_transfer_nm=0.,wire_target_velocity_motor_rad_s=0.,
                           passive=True)
                result.append((i,0.,0.,q,0.,0.))
                continue
            damping_scale=float(self.parking_damping_scale[i-1])
            if not math.isfinite(damping_scale) or not 0<damping_scale<=1:
                raise ValueError('invalid parking damping scale')
            kd=kd*damping_scale
            kp=kp*self.support_scale
            ff=(row['feedforward_nm']+float(extra[i-1]))*self.support_scale
            pd=kp*(row['target_rad']-row['q_rad'])+kd*(row['target_velocity_rad_s']-row['dq_rad_s'])
            wire_velocity=v
            velocity_extra=0.
            if self.continuous_velocity_feedforward:
                bus=self.sessions[side].bus
                motor=bus._motor(i)
                vmax=bus.controller.Limit_Param[motor.MotorType][1]
                correction,zero=transfer_velocity(kd,v,vmax)
                velocity_extra=correction*direction
                ff+=velocity_extra
                wire_velocity=0.
                pd=kp*(row['target_rad']-row['q_rad'])+kd*(zero*direction-row['dq_rad_s'])
            total=ff+pd
            # Full-torque modes keep their own cap; re-saturating at the normal limit here
            # silently halved a strong replay (J1 stalled at 20 Nm, 2026-11-25).
            strong=self.strong or (self.route_run and self.route and self.route.get('strong_pd'))
            cap=self.STRONG_CAP[i-1] if strong else self.sessions[side].config['torque_limit_nm'][i-1]
            base_saturated=row.get('torque_saturated',False)
            base_requested=row.get('requested_estimate_nm')
            kp,kd,ff,pd,limited=saturate(kp,kd,ff,pd,cap)
            velocity_extra*=limited['effort_scale']
            limited['base_torque_saturated']=base_saturated
            limited['base_requested_estimate_nm']=base_requested
            limited['torque_saturated'] |= base_saturated
            total=ff+pd
            row.update(base_feedforward_nm=row['feedforward_nm'],compensation_nm=float(extra[i-1])*self.support_scale,
                       support_scale=self.support_scale,kp=kp,kd=kd,pd_nm=pd,
                       compensation_strength=strength,compensation_velocity_scale_rad_s=self.compensation_velocity_scale_rad_s,feedforward_nm=ff,command_estimate_nm=total,**limited)
            row.update(velocity_transfer_nm=velocity_extra,wire_target_velocity_motor_rad_s=wire_velocity)
            result.append((i,kp,kd,q,wire_velocity,ff/direction))
        return result,rows

    def disable(self,*args,**kwargs):
        try:return super().disable(*args,**kwargs)
        finally:
            for c in getattr(self,'compensators',{}).values():c.reset_disabled()
