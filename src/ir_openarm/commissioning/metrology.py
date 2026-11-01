"""Independent metrology fits; proposals only, never writes motor zero/calibration."""
import numpy as np


def finite(value, shape):
    a=np.asarray(value,dtype=float)
    if a.shape!=shape or not np.isfinite(a).all():raise ValueError(f'expected finite {shape}')
    return a


def rotation(value):
    r=finite(value,(3,3))
    if not np.allclose(r.T@r,np.eye(3),atol=1e-5) or not np.isclose(np.linalg.det(r),1,atol=1e-5):
        raise ValueError('rotation is not SO(3)')
    return r


def pivot_fit(samples):
    if len(samples)<10:raise ValueError('need at least 10 diverse stationary pivot poses')
    matrices=np.array([rotation(s['flange_rotation']) for s in samples])
    points=np.array([finite(s['flange_position_m'],(3,)) for s in samples])
    if any(s.get('stationary') is not True for s in samples):raise ValueError('pivot poses must be stationary')
    train=np.arange(len(samples))%4!=0
    def solve(mask):
        a=np.concatenate([np.c_[r,-np.eye(3)] for r in matrices[mask]])
        b=-points[mask].reshape(-1)
        x,_,rank,values=np.linalg.lstsq(a,b,rcond=None)
        condition=float(values[0]/values[-1]) if values[-1]>1e-12 else float('inf')
        if rank<6 or condition>100:raise ValueError('pivot rotations do not constrain all TCP coordinates')
        return x,condition
    x,condition=solve(train)
    validation=matrices[~train]@x[:3]+points[~train]-x[3:]
    validation_max=float(np.linalg.norm(validation,axis=1).max())
    x,condition=solve(np.ones(len(samples),dtype=bool))
    errors=np.linalg.norm(matrices@x[:3]+points-x[3:],axis=1)
    passed=bool(validation_max<=.003 and np.max(errors)<=.003 and np.linalg.norm(x[:3])<=.5)
    return dict(kind='tcp_pivot',passed=passed,position_calibrated=passed,orientation_calibrated=False,
                position_m=x[:3].tolist(),quaternion_xyzw=[0,0,0,1],calibrated=False,
                pivot_position_m=x[3:].tolist(),fit_rms_mm=float(np.sqrt(np.mean(errors**2))*1000),
                fit_max_mm=float(max(errors)*1000),holdout_max_mm=validation_max*1000,
                condition=condition,samples=len(samples),
                note='TCP translation proposal only; pivot cannot identify tool orientation.')


def zero_check(samples):
    if len(samples)<3:raise ValueError('need at least three independently measured poses')
    if any(not s.get('measurement_method') or s.get('independent_measurement') is not True for s in samples):
        raise ValueError('independent measured joint angles and method are required')
    q=np.array([finite(s['encoder_joint_rad'],(7,)) for s in samples])
    measured=np.array([finite(s['measured_joint_rad'],(7,)) for s in samples])
    rows=[]
    for j in range(7):
        if np.ptp(q[:,j])<np.deg2rad(3):
            rows.append(dict(joint=j+1,passed=False,reason='insufficient motion to verify direction'));continue
        alternatives=[]
        for sign in (1,-1):
            offset=float(np.median(measured[:,j]-sign*q[:,j]))
            error=measured[:,j]-sign*q[:,j]-offset
            alternatives.append((float(np.sqrt(np.mean(error**2))),sign,offset,float(max(abs(error)))))
        rms,sign,offset,max_error=min(alternatives)
        rows.append(dict(joint=j+1,passed=bool(sign==1 and abs(offset)<=np.deg2rad(1) and max_error<=np.deg2rad(1)),
                         proposed_direction_multiplier=sign,proposed_offset_rad=offset,rms_deg=float(np.rad2deg(rms)),
                         max_residual_deg=float(np.rad2deg(max_error))))
    return dict(kind='zero_and_direction',passed=all(r['passed'] for r in rows),joints=rows,
                note='Independent metrology required. Does not write encoder zeros or calibration files.')


def tcp_accuracy(samples):
    if len(samples)<6:raise ValueError('need at least six independent measurement points')
    if any(s.get('coordinate_frame')!='robot_base' or s.get('independent_measurement') is not True for s in samples):
        raise ValueError('measurements must be independently expressed in robot_base coordinates')
    predicted=np.array([finite(s['fk_tcp_m'],(3,)) for s in samples])
    observed=np.array([finite(s['measured_tcp_m'],(3,)) for s in samples])
    if np.linalg.matrix_rank(predicted-predicted.mean(0),tol=.005)<2:raise ValueError('measurement points lack spatial coverage')
    errors=np.linalg.norm(predicted-observed,axis=1)*1000
    return dict(kind='external_tcp_accuracy',passed=bool(np.percentile(errors,95)<=10 and max(errors)<=15),
                p95_mm=float(np.percentile(errors,95)),max_mm=float(max(errors)),
                errors_mm=errors.tolist(),samples=len(samples),measurement='external, not FK consistency')


def tool_orientation(samples):
    if len(samples)<6:raise ValueError('need at least six independent tool orientation measurements')
    if any(s.get('coordinate_frame')!='robot_base' or s.get('independent_measurement') is not True for s in samples):
        raise ValueError('independent robot_base orientation measurements are required')
    flange=np.array([rotation(s['flange_rotation']) for s in samples])
    tool=np.array([rotation(s['measured_tool_rotation']) for s in samples])
    if np.linalg.matrix_rank((flange-flange[0]).reshape(len(samples),9),tol=.05)<2:raise ValueError('orientation samples lack diversity')
    offsets=np.array([r.T@t for r,t in zip(flange,tool)])
    u,_,vt=np.linalg.svd(offsets.mean(0));correction=np.diag([1.,1.,np.linalg.det(u@vt)]);fitted=u@correction@vt
    errors=np.rad2deg([np.arccos(np.clip((np.trace(fitted.T@r)-1)/2,-1,1)) for r in offsets])
    import mujoco
    q=np.empty(4);mujoco.mju_mat2Quat(q,fitted.ravel())
    return dict(kind='tcp_orientation',passed=bool(np.percentile(errors,95)<=2 and max(errors)<=3),
                quaternion_xyzw=np.roll(q,-1).tolist(),rotation=fitted.tolist(),p95_deg=float(np.percentile(errors,95)),
                max_deg=float(max(errors)),samples=len(samples))


def frame_registration(samples):
    if len(samples)<8:raise ValueError('need at least eight external-to-base point pairs')
    if any(s.get('independent_measurement') is not True for s in samples):raise ValueError('independent point pairs required')
    x=np.array([finite(s['external_point_m'],(3,)) for s in samples]);y=np.array([finite(s['robot_base_point_m'],(3,)) for s in samples])
    def fit(a,b):
        ac=a-a.mean(0);bc=b-b.mean(0)
        if np.linalg.matrix_rank(ac,tol=.005)<2:raise ValueError('collinear/insufficient reference points')
        u,_,vt=np.linalg.svd(ac.T@bc);r=vt.T@np.diag([1.,1.,np.linalg.det(vt.T@u.T)])@u.T
        return r,b.mean(0)-r@a.mean(0)
    mask=np.arange(len(x))%4!=0;r,t=fit(x[mask],y[mask]);held=np.linalg.norm((r@x[~mask].T).T+t-y[~mask],axis=1)
    r,t=fit(x,y);errors=np.linalg.norm((r@x.T).T+t-y,axis=1)
    return dict(kind='external_to_robot_base',passed=bool(max(held)<=.003 and max(errors)<=.003),
                rotation=r.tolist(),translation_m=t.tolist(),fit_max_mm=float(max(errors)*1000),
                holdout_max_mm=float(max(held)*1000),note='Apply robot_point = rotation @ external_point + translation.')
