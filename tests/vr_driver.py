"""Shared synthetic VR input driver for offline teleoperation tests."""
import copy
from pathlib import Path
import sys

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'sim'))
from ir_openarm.vr_core import rotation_step
from vr_dual import tick
from offline_teleop import ReplayBridge


def frame(n, yaw=0, grip=False, epoch=0):
    rotation = rotation_step(np.array([0., 1., 0.]), yaw)
    quat = np.empty(4); mujoco.mju_mat2Quat(quat, rotation.ravel())
    return {'session':'test-driver', 'sequence':n, 'sample_time_s':n/60,
            'reference_epoch':epoch, 'head':{'position':[0,1.6,0], 'quaternion':np.roll(quat,-1).tolist()},
            'controllers':{s:{'position':(rotation@np.array([x,1.2,-.4])).tolist(),
                              'quaternion':[0,0,0,1], 'grip':grip, 'trigger':0.}
                           for s,x in [('left',-.22),('right',.22)]}}


class Driver:
    def __init__(self, sim, recorder=None):
        self.sim=sim;self.n=-1;self.bridge=ReplayBridge();self.recorder=recorder
        self.records=[]

    def feed(self, packet=None, physics=False):
        self.n+=1;t=self.n/60
        packet=frame(self.n) if packet is None else copy.deepcopy(packet)
        packet.update(sequence=self.n,sample_time_s=t)
        self.records.append({'receive_s':t,'packet':packet})
        self.bridge.frames=[(packet,t)]
        tick(self.sim,self.bridge,t,1/60,recorder=self.recorder)
        if physics:
            # Exact 60Hz controller / 1000Hz physics accumulation.
            steps=round((self.n+1)*1000/60)-round(self.n*1000/60)
            self.sim.step(steps);mujoco.mj_forward(self.sim.model,self.sim.data)

    def action(self, name, request_id=None):
        t=self.n/60+.001
        p={'session':'console','action':name,'request_id':request_id or f'{name}-{self.n}'}
        self.records.append({'receive_s':t,'packet':p})
        self.bridge.frames=[(p,t)];tick(self.sim,self.bridge,t,1/60,recorder=self.recorder)
