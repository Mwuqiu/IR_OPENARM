"""Explicit faster, larger diagnostic, retaining the original derivative guards."""
import copy
import numpy as np


def expanded_plan(original):
    if len(original['nodes_rad'])!=len(original['phases'])+1:
        raise ValueError('expanded diagnostic requires one segment per phase')
    plan=copy.deepcopy(original);center=np.asarray(plan['center_rad']);times=[0.]
    for n,phase in enumerate(plan['phases']):
        duration=phase['end_s']-phase['start_s']
        if phase['joint'] is not None:
            # Left J7's ready center is close to its calibrated lower bound.
            scale=np.array([2.]*6+[1.])
            plan['nodes_rad'][n+1]=(center+scale*(np.asarray(plan['nodes_rad'][n+1])-center)).tolist()
            duration=duration/2 if not phase['name'].endswith('dwell') else .75
        phase['start_s']=times[-1];times.append(times[-1]+duration);phase['end_s']=times[-1]
    plan['times_s']=times;plan['amplitude_deg']=[6.]*6+[1.5]
    plan['id']='dual_expanded_smoothness';plan.pop('screen',None)
    return plan
