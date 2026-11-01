#!/usr/bin/env python3
"""Bounded autonomous experiment under the user's explicit, attended grant."""
import argparse
from contextlib import ExitStack
from datetime import datetime
import json
from pathlib import Path
import sys
import time
import numpy as np
from ..paths import config_dir, logs_dir, repo_root as _repo_root, sim_dir as _sim_dir
from ir_openarm.tracking_probe import SIDES,Clearance,make_sim,profile,sample,measurements,stop_reason,set_q,digest
from ir_openarm.friction_probe import build_plan,screen
from .friction_probe_real import run_diagnostic,hold_target
from ir_openarm.probe_approach import plan_approach
from ir_openarm.enabled_probe_start import approach_from_enabled_hold,START_TOLERANCE_RAD
from ir_openarm.smoothness_plan import expanded_plan


def parking_entry(backend,plan,park):
    """Choose only a continuous screened return or an already-near-rest taper.

    A rejected preparation must never jump to the ready-to-rest path's start.
    This check happens outside cycle(), so a stale path is a soft hold rather
    than an exception that immediately removes support.
    """
    actual=np.array([backend.sim.data.qpos[backend.sim.arms[s]['q']] for s in SIDES])
    command=np.array([backend.sim.arms[s]['command'] for s in SIDES])
    park=np.asarray(park);before=np.asarray(plan['nodes_rad'][0])
    if not np.isfinite([actual,command,park,before]).all():return 'hold'
    if np.max(abs(actual-park))<=.08 and np.max(abs(command-park))<=.08:return 'taper'
    if np.max(abs(command-before))<=.001 and np.max(abs(actual-before))<=.08:return 'path'
    return 'hold'


def experimental_gain_profile(gains,*,gain_family='previous',control_hz=30):
    from ir_openarm.vr_hardware import validate_config
    from ir_openarm.experimental_profiles import HIGH_DAMPED_GAINS
    original=profile();candidate=profile();candidate.update(kp=gains['kp'],kd=gains['kd'])
    if control_hz not in (30,60):raise ValueError('unsupported experiment rate')
    candidate['requested_hz']=control_hz
    candidate['actual_speed_limit_rad_s']=min(.6,candidate['actual_speed_limit_rad_s'])
    validate_config(candidate)
    if gain_family=='high_damped':
        if any(not np.array_equal(gains[k],HIGH_DAMPED_GAINS[k]) for k in ('kp','kd')):raise ValueError('high-damped gains differ from explicit candidate')
        return candidate
    if gain_family!='previous':raise ValueError('unknown gain family')
    for key,ceilings in [('kp',[3.]*6+[4.]),('kd',[2.]*6+[2.4])]:
        ratios=np.asarray(gains[key])/np.asarray(original[key])
        if np.any(ratios<1) or np.any(ratios>np.asarray(ceilings)+1e-9):
            raise ValueError('gain search outside bounded per-axis experiment')
    return candidate


def validate_gain_screen(screen_result,velocity_scale,control_hz=30):
    if screen_result.get('control_hz',30)!=control_hz:raise ValueError('control rate does not match offline screen')
    control_profile=experimental_gain_profile(screen_result['gains'],gain_family=screen_result.get('gain_family','previous'),control_hz=control_hz)
    checks=screen_result['results']
    if len(checks)!=3 or sorted(r['friction_scale'] for r in checks)!=[.5,1.,1.5] or not all(r['completed'] and r['strength']==1. for r in checks):raise ValueError('gain sensitivity incomplete')
    if screen_result['bounds_sha256']!=digest(logs_dir()/'bounded_compensation_sensitivity_20261028/candidate_bounds.json'):raise ValueError('gain screen bounds mismatch')
    if velocity_scale not in (.015,.0075,.005) or screen_result.get('compensation_velocity_scale_rad_s',.015)!=velocity_scale:
        raise ValueError('compensation velocity scale does not match offline screen')
    return control_profile


def score(rows,plan):
    t=np.array([r['time_s'] for r in rows]);result={s:[] for s in SIDES};ripples=[];stalls=[]
    for j in range(7):
        phases=[p for p in plan['phases'] if p['joint']==j+1];mask=(t>=phases[0]['start_s'])&(t<=phases[-1]['end_s'])
        if not mask.any():return dict(complete=False,accepted=False)
        for s in SIDES:
            q=np.array([r['arms'][s]['actual_q_rad'][j] for r in rows]);ref=np.array([r['arms'][s]['reference_q_rad'][j] for r in rows]);error=np.degrees(q-ref)
            grid=np.arange(phases[0]['start_s'],phases[-1]['end_s']-.2,.05)
            v=(np.interp(grid+.2,t,q)-np.interp(grid,t,q))/.2
            desired=(np.interp(grid+.2,t,ref)-np.interp(grid,t,ref))/.2
            moving=abs(desired)>np.deg2rad(.2)
            if moving.any():
                ripples.append(float(np.sqrt(np.mean((v[moving]-desired[moving])**2)/np.mean(desired[moving]**2))))
                stalls.append(float(np.mean(abs(v[moving])<np.deg2rad(.05))))
            endpoints=[]
            for p in phases:
                if p['name'].endswith('dwell'):
                    end=(t>=p['end_s']-.5)&(t<=p['end_s'])
                    if end.any():endpoints.append(float(np.mean(abs(error[end]))))
            result[s].append(dict(joint=j+1,rms_deg=float(np.sqrt(np.mean(error[mask]**2))),span_ratio=float(np.ptp(q[mask])/np.ptp(ref[mask])),endpoint_error_deg=max(endpoints) if endpoints else 999.))
    allrows=[x for ss in result.values() for x in ss];rms=[r['rms_deg'] for r in allrows];span=min(r['span_ratio'] for r in allrows);end=max(r['endpoint_error_deg'] for r in allrows)
    return dict(complete=True,velocity_ripple=float(np.mean(ripples)),short_stall_fraction=float(np.mean(stalls)),accepted=bool(max(rms)<=1.0 and np.median(rms)<=.7 and span>=.8 and end<=1.15),
                mean_rms_deg=float(np.mean(rms)),max_rms_deg=max(rms),min_span_ratio=span,max_endpoint_error_deg=end,joints=result)


def drive_path(b,plan,clear,stop,event):
    from ir_openarm.probe_approach import command_matches_approach
    if not command_matches_approach(b,plan):
        event(dict(kind='parking_path_rejected',reason='current command differs from screened path start'))
        return False
    b.sim.mode='probe';start=time.monotonic();period=1/b.config['requested_hz']
    def provide(backend,now,dt):
        q,v=sample(plan,now-start);row=measurements(backend.sim,q,clear);reason=stop_reason(row)
        if reason:raise RuntimeError('parking: '+reason)
        for n,s in enumerate(SIDES):backend.sim.arms[s]['command']=q[n].copy();backend.sim.arms[s]['velocity']=v[n].copy()
    while not stop():
        now=time.monotonic();b.cycle([],now,stop,target_provider=provide)
        if b.fault or not b.enabled:raise RuntimeError(b.fault or 'parking disabled')
        if now-start>=plan['times_s'][-1]+5:
            hold_target(b)
            error=max(float(np.max(abs(b.sim.data.qpos[b.sim.arms[s]['q']]-np.array(plan['nodes_rad'][-1][n])))) for n,s in enumerate(SIDES))
            event(dict(kind='parking_reached',error_rad=error));return error<=.08
        time.sleep(max(0,period-(time.monotonic()-now)))
    raise RuntimeError('operator stop during parking')


def taper_support(b,park,stop,event):
    """Only near a pose observed stationary while disabled, prior to enabling.

    Fade position/FF support while keeping damping; stop if it does not stay
    close and stationary. Never issue an instantaneous unsupported disable.
    """
    start=time.monotonic();stable=None;period=1/b.config['requested_hz'];hold_target(b)
    # Return to the previously used low holding damping as support fades.
    # High tracking damping can chatter at nearly zero torque near rest.
    damping_floor=np.minimum(1.,np.asarray(profile()['kd'])/np.asarray(b.config['kd']))
    while not stop():
        now=time.monotonic();elapsed=now-start
        b.support_scale=.5*(1+np.cos(np.pi*min(1.,elapsed/20.)))
        b.parking_damping_scale=damping_floor+(1-damping_floor)*b.support_scale
        b.cycle([],now,stop)
        if b.fault or not b.enabled:raise RuntimeError(b.fault or 'taper disabled')
        q=np.array([b.sim.data.qpos[b.sim.arms[s]['q']] for s in SIDES]);v=np.array([b.sim.data.qvel[b.sim.arms[s]['dof']] for s in SIDES])
        if np.max(abs(q-park))>.08 or np.max(abs(v))>.25:
            event(dict(kind='parking_taper_drift',error_rad=float(np.max(abs(q-park))),speed_rad_s=float(np.max(abs(v)))))
            return False
        if elapsed>=20.:
            if np.max(abs(v))<.03:
                if stable is None:stable=now
                if now-stable>=1.:
                    event(dict(kind='parking_zero_support_stable',q_rad=q.tolist(),speed_rad_s=float(np.max(abs(v)))));return True
            else:stable=None
        if elapsed>30.:return False
        time.sleep(max(0,period-(time.monotonic()-now)))
    return False



def attention_hold(b,stop,event,message):
    """A soft parking failure must not fall through to an unsupported disable."""
    hold_target(b);last=time.monotonic();event(dict(kind='needs_attention',message=message))
    print('NEEDS_ATTENTION: '+message+'; restoring support and holding. Physical E-stop remains available.',flush=True)
    while not stop():
        now=time.monotonic();dt=min(.05,max(.001,now-last));last=now
        b.support_scale=min(1.,b.support_scale+.25*dt)
        b.parking_damping_scale=np.minimum(1.,b.parking_damping_scale+.25*dt)
        b.cycle([],now,stop)
        if b.fault or not b.enabled:raise RuntimeError(b.fault or 'attention hold disabled')
        time.sleep(max(0,1/b.config['requested_hz']-(time.monotonic()-now)))
    raise RuntimeError('operator stopped attention hold')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--grant',type=Path,required=True);parser.add_argument('--strengths',default='0.5,0.75,1.0');parser.add_argument('--gain-screen',type=Path);parser.add_argument('--status-poll-ms',type=float,choices=[.5,2.],default=2.);parser.add_argument('--velocity-scale',type=float,choices=[.015,.0075,.005],default=.015);parser.add_argument('--control-hz',type=int,choices=[30,60],default=30);parser.add_argument('--fitted-compensation-screen',type=Path);parser.add_argument('--expanded-comparison-screen',type=Path);parser.add_argument('--continuous-velocity-feedforward',action='store_true');parser.add_argument('--validate-only',action='store_true');args=parser.parse_args()
    grant=json.loads(args.grant.read_text())
    required=('user_authorized_autonomous_control','no_payload','workspace_clear','attended_estop','finish_natural_down')
    if not all(grant.get(k) is True for k in required):raise ValueError('attended autonomous grant incomplete')
    strengths=[float(x) for x in args.strengths.split(',')]
    if not strengths or len(strengths)>3 or any(x not in (.5,.75,1.) for x in strengths):raise ValueError('strength search outside prechecked envelope')
    candidates=json.loads((logs_dir()/'bounded_compensation_sensitivity_20261028/candidate_bounds.json').read_text())
    sensitivity=json.loads((logs_dir()/'bounded_compensation_sensitivity_20261028/summary.json').read_text())
    if len(sensitivity['results'])!=12 or not all(r['completed'] for r in sensitivity['results']):raise ValueError('offline sensitivity incomplete')
    control_profile=profile()
    if not args.gain_screen and (args.velocity_scale!=.015 or args.control_hz!=30):raise ValueError('modified compensation/rate requires offline screen')
    if args.gain_screen:
        screen_result=json.loads(args.gain_screen.read_text())
        control_profile=validate_gain_screen(screen_result,args.velocity_scale,args.control_hz)
        if strengths!=[1.]:raise ValueError('gain experiment requires fixed previously measured compensation')
    if args.continuous_velocity_feedforward and (not args.gain_screen or screen_result.get('gain_family')!='high_damped' or args.control_hz!=60):raise ValueError('velocity transfer requires screened high-damped 60Hz experiment')
    if args.expanded_comparison_screen:
        comparison=json.loads(args.expanded_comparison_screen.read_text())
        if not args.continuous_velocity_feedforward or comparison.get('expanded') is not True:raise ValueError('expanded comparison requires velocity transfer and offline screen')
        validate_gain_screen(comparison,.005,60)
        if comparison.get('plan_transform_sha256')!=digest(_sim_dir()/'smoothness_plan.py'):raise ValueError('expanded plan transform changed')
    if args.fitted_compensation_screen:
        fitted=json.loads(args.fitted_compensation_screen.read_text())
        if not args.expanded_comparison_screen or args.velocity_scale!=.005:raise ValueError('fitted compensation requires expanded screened plan and .005 scale')
        validate_gain_screen(fitted,.005,60)
        if len(fitted.get('old_model_results',[]))!=3 or not all(r['completed'] for r in fitted['old_model_results']):raise ValueError('old-model sensitivity missing')
        if fitted.get('plan_transform_sha256')!=digest(_sim_dir()/'smoothness_plan.py'):raise ValueError('fitted plan transform changed')
        from ir_openarm.bounded_compensation import BoundedCompensator
        calibration=fitted['fitted_compensation']
        for s in SIDES:BoundedCompensator(calibration['bands_nm'][s],[1.,1.,1.,1.,.3,.3,.2],velocity_scale_rad_s=.005,bias_nm=calibration['bias_nm'][s],friction_nm=calibration['friction_width_nm'][s])
        candidates={**candidates,**calibration}
    if args.validate_only:print('Autonomous grant and synthetic envelope validated; hardware untouched.');return 0
    from serial.tools import list_ports
    from ..ports import resolve_dual_ports
    from ..drag_session import GravityDragSession
    from ir_openarm.bus import OpenArmBus
    from ir_openarm.identification import settings
    from ir_openarm.compensated_hardware import CompensatedHardwareVR
    ports=resolve_dual_ports(json.loads((config_dir()/'dual_arm_ports.json').read_text()),list_ports.comports())
    out=logs_dir()/'autonomous_friction_tune'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True)
    print(f'Autonomous session: {out}',flush=True)
    (out/'grant.json').write_text(json.dumps(grant,ensure_ascii=False,indent=2)+'\n')
    files=['autonomous_friction_tune.py','ir_openarm/experimental_profiles.py','ir_openarm/velocity_feedforward.py','sim/enabled_probe_start.py','sim/smoothness_plan.py','sim/probe_approach.py','sim/probe_validation.py','ir_openarm/compensated_hardware.py','ir_openarm/bounded_compensation.py','sim/friction_probe.py','friction_probe_real.py','ir_openarm/vr_hardware.py','ir_openarm/bus.py','config/vr_hardware.json']
    (out/'runtime.json').write_text(json.dumps(dict(profile=control_profile,continuous_velocity_feedforward=args.continuous_velocity_feedforward,fitted_compensation_screen=str(args.fitted_compensation_screen) if args.fitted_compensation_screen else None,expanded_comparison_screen=str(args.expanded_comparison_screen) if args.expanded_comparison_screen else None,status_poll_interval_ms=args.status_poll_ms,compensation_velocity_scale_rad_s=args.velocity_scale,start_tolerance_rad=float(START_TOLERANCE_RAD),gain_screen=str(args.gain_screen) if args.gain_screen else None,gain_screen_sha256=digest(args.gain_screen) if args.gain_screen else None,bounds=candidates,files={f:digest(_repo_root()/f) for f in files}),indent=2)+'\n')
    active={'events':None};result=dict(backend='hardware',diagnostic_only=True,completed=False,parked=False,trials=[],disabled_confirmed=False);attempted=False;b=None
    stop=lambda:(out/'STOP').exists()
    with ExitStack() as stack,(out/'events.jsonl').open('x') as log:
        def event(row):
            log.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n');log.flush()
            if active['events'] is not None:active['events'].write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n');active['events'].flush()
        sessions={s:GravityDragSession(stack.enter_context(OpenArmBus(ports[s]['device'],timeout=.08,retries=2,status_poll_interval_s=args.status_poll_ms/1000)),settings(config_dir()/f'gravity_drag_{s}.json')) for s in SIDES}
        sim=make_sim();sim.config.update(kp=control_profile['kp'],kd=control_profile['kd'])
        b=CompensatedHardwareVR(sessions,sim,control_profile,event,bands_nm=candidates['bands_nm'],compensation_velocity_scale_rad_s=args.velocity_scale,continuous_velocity_feedforward=args.continuous_velocity_feedforward,compensation_bias_nm=candidates.get('bias_nm'),compensation_width_nm=candidates.get('friction_width_nm'))
        try:
            b.preflight();park=np.array([sim.data.qpos[sim.arms[s]['q']] for s in SIDES]);result['initial_disabled_rest_rad']=park.tolist()
            clear=Clearance(sim);print('Screening complete paths while disabled...',flush=True)
            first=build_plan(sim,clear)
            planning=make_sim();center=np.array(first['center_rad']);set_q(planning,center)
            repeat=build_plan(planning,Clearance(planning))
            if args.expanded_comparison_screen:
                repeat=expanded_plan(repeat);repeat['screen']=screen(planning,repeat,Clearance(planning))
                strengths=[1.] if args.fitted_compensation_screen else [1.,1.]
            validation=json.loads(json.dumps(repeat))
            for k,node in enumerate(validation['nodes_rad']):
                if k>=2:validation['nodes_rad'][k]=(center+(np.array(node)-center)*(2/3)).tolist()
            validation['amplitude_deg']=([4.]*6+[1.]) if args.expanded_comparison_screen else [2.]*6+[1.]
            screen(planning,validation,Clearance(planning))
            park_plan=plan_approach(planning,dict(nodes_rad=[park.tolist()]),Clearance(planning))
            (out/'parking_path.json').write_text(json.dumps(park_plan,indent=2)+'\n')
            print('5-second unpowered countdown; attended autonomous authorization recorded.',flush=True)
            event(dict(kind='explicit_user_autonomous_grant',grant=grant))
            for n in (5,4,3,2,1):
                print(n,flush=True)
                if stop():raise RuntimeError('operator cancelled')
                time.sleep(1)
            b.read(0)
            event(dict(kind='pre_enable_pose_change',max_error_rad=max(float(np.max(abs(sim.data.qpos[sim.arms[s]['q']]-park[n]))) for n,s in enumerate(SIDES)),
                       action='capture enabled hold and screen a new approach before motion'))
            b.authorize();attempted=True;b.enable(time.monotonic(),interrupt=stop)
            period=1/b.config['requested_hz']
            while time.monotonic()-b.enable_time<b.config['ramp_s']+1:
                now=time.monotonic();b.cycle([],now,stop)
                if b.fault or not b.enabled:raise RuntimeError(b.fault or 'enable stopped')
                time.sleep(max(0,period-(time.monotonic()-now)))
            shutdown=type('Stop',(),{'is_set':staticmethod(stop),'wait':staticmethod(lambda dt:time.sleep(max(0,dt)))})()
            best=None
            for index,strength in enumerate(strengths):
                velocity_scale=(.0075,.005)[index] if args.expanded_comparison_screen and not args.fitted_compensation_screen else args.velocity_scale
                b.compensation_velocity_scale_rad_s=velocity_scale
                for c in b.compensators.values():c.velocity_scale=velocity_scale
                print(f'Velocity compensation scale={velocity_scale}',flush=True)
                plan=repeat;directory=out/f'trial_{index+1}_strength_{strength}';directory.mkdir()
                (directory/'planned_path.json').write_text(json.dumps(plan,indent=2)+'\n');b.compensation_strength=strength
                rows=[]
                with (directory/'events.jsonl').open('x') as ev,(directory/'diagnostic.jsonl').open('x') as trace:
                    active['events']=ev
                    def record(row):
                        if row['actual_joint_speed_rad_s']>.6:raise RuntimeError('experimental speed envelope exceeded')
                        rows.append(row);trace.write(json.dumps(row)+'\n');trace.flush()
                    print(f'Trial {index+1}, compensation strength={strength}',flush=True)
                    with (directory/'approach.jsonl').open('x') as approach_trace:
                        def record_approach(row):
                            approach_trace.write(json.dumps(row,allow_nan=False)+'\n');approach_trace.flush()
                        reached=approach_from_enabled_hold(b,plan,clear,shutdown,record_approach,directory/'start_approach')
                    complete=run_diagnostic(b,plan,clear,shutdown,record) if reached else False
                    active['events']=None
                measured=score(rows,plan) if complete else dict(complete=False,accepted=False)
                item=dict(strength=strength,velocity_scale=velocity_scale,**measured);result['trials'].append(item)
                (directory/'result.json').write_text(json.dumps(item,indent=2)+'\n');print('TRIAL_RESULT '+json.dumps({k:v for k,v in item.items() if k!='joints'}),flush=True)
                if not complete:break
                if best is None or (measured.get('accepted') and (not best.get('accepted') or measured['velocity_ripple']<best['velocity_ripple'])):best=item
                if measured['accepted'] and not args.expanded_comparison_screen:break
            if best and b.enabled and not b.fault and not b.motion_inhibit:
                directory=out/'validation';directory.mkdir();(directory/'planned_path.json').write_text(json.dumps(validation,indent=2)+'\n');b.compensation_strength=best['strength'];rows=[]
                with (directory/'events.jsonl').open('x') as ev,(directory/'diagnostic.jsonl').open('x') as trace:
                    active['events']=ev
                    def record(row):
                        if row['actual_joint_speed_rad_s']>.6:raise RuntimeError('validation speed envelope exceeded')
                        rows.append(row);trace.write(json.dumps(row)+'\n');trace.flush()
                    b.compensation_velocity_scale_rad_s=best['velocity_scale']
                    for c in b.compensators.values():c.velocity_scale=best['velocity_scale']
                    print(f'Independent amplitude-scaled validation, strength={best["strength"]}',flush=True)
                    with (directory/'approach.jsonl').open('x') as approach_trace:
                        def record_approach(row):
                            approach_trace.write(json.dumps(row,allow_nan=False)+'\n');approach_trace.flush()
                        reached=approach_from_enabled_hold(b,validation,clear,shutdown,record_approach,directory/'start_approach')
                    complete=run_diagnostic(b,validation,clear,shutdown,record) if reached else False
                    active['events']=None
                result['validation']=score(rows,validation) if complete else dict(complete=False,accepted=False)
                result['selected_strength']=best['strength'];result['selected_velocity_scale']=best['velocity_scale'];(directory/'result.json').write_text(json.dumps(result['validation'],indent=2)+'\n')
                print('VALIDATION_RESULT '+json.dumps({k:v for k,v in result['validation'].items() if k!='joints'}),flush=True)
            # Normal termination returns using the pre-screened reference. Hard
            # communication/torque faults are never cleared in order to move.
            if b.enabled and not b.fault and not stop():
                b.compensation_strength=0.;print('Returning to initial natural-down neighborhood...',flush=True)
                entry=parking_entry(b,park_plan,park)
                event(dict(kind='parking_entry',action=entry))
                if entry=='taper' or (entry=='path' and drive_path(b,park_plan,clear,stop,event)):
                    print('Fading support near recorded disabled-rest pose...',flush=True)
                    result['parked']=taper_support(b,park,stop,event)
                    if not result['parked']:
                        # Maintain damping and announce attention instead of
                        # silently returning from an unsupported arm posture.
                        attention_hold(b,stop,event,'parking taper did not remain in the near-rest envelope')
                else:attention_hold(b,stop,event,'no continuous screened return from current command; holding for physical assistance')
            result['completed']=bool(result.get('validation',{}).get('complete') and result['parked'])
        except (Exception,KeyboardInterrupt) as exc:
            result['error']=f'{type(exc).__name__}: {exc}';print(result['error'],flush=True)
        finally:
            active['events']=None
            if attempted:b.disable('autonomous tuning finished')
            result['disabled_confirmed']=b.disable_confirmed;result['fault']=b.fault
            result['final_q_rad']={s:sim.data.qpos[sim.arms[s]['q']].tolist() for s in SIDES}
            (out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');event(dict(kind='end',**result))
            print('FINAL '+json.dumps({k:v for k,v in result.items() if k not in ('trials','validation')}),flush=True)
    return 0 if result['completed'] and result['disabled_confirmed'] and not result.get('fault') else 2

def cli_main():
    from ..terminal_log import run_logged
    raise SystemExit(run_logged(main))


if __name__ == '__main__':
    cli_main()
