#!/usr/bin/env python3
"""OpenArm lab commissioning front door. Defaults never enable hardware."""
import argparse
import asyncio
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import time

from ..paths import config_dir, logs_dir, repo_root as _repo_root, sim_dir as _sim_dir
def save(path,value):
    if isinstance(value,dict) and value.get('backend')=='hardware':
        from ir_openarm.commissioning.evidence import context
        value.setdefault('context',context())
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
    print(path.resolve());return path


def doctor():
    import importlib.util,shutil
    from ir_openarm.commissioning.evidence import sha
    from ir_openarm.tracking_probe import make_sim
    checks={}
    for name in ('numpy','mujoco','websockets','serial','PIL'):
        checks['python_'+name]=importlib.util.find_spec(name) is not None
    checks['ffmpeg']=shutil.which('ffmpeg') is not None
    checks['adb']=shutil.which('adb') is not None
    sim=make_sim()
    from ..paths import config_dir, sim_dir as _sd
    pkg = Path(__file__).resolve().parent.parent
    files=[config_dir()/'dual_arm_ports.json',config_dir()/'vr_hardware.json',
           pkg/'vr_core.py',Path(__file__).with_name('vr_real.py'),Path(__file__).with_name('probe_real.py')]
    return dict(backend='offline',passed=all(checks['python_'+n] for n in ('numpy','mujoco','websockets','serial')),
                dependencies=checks,files={str(p):sha(p) for p in files},
                start_degrees={s:(a['home']*180/3.141592653589793).tolist() for s,a in sim.arms.items()},
                unresolved=['physical USB mapping/zero/TCP','Quest 3S off-head runtime behavior','real camera identity/latency'],
                no_device_access=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    x=sub.add_parser('doctor');x.add_argument('--out',type=Path,required=True)
    x=sub.add_parser('init');x.add_argument('--out',type=Path,required=True)
    for name in ('status','report'):
        x=sub.add_parser(name);x.add_argument('--session',type=Path,required=True)
    x=sub.add_parser('record');x.add_argument('--session',type=Path,required=True);x.add_argument('--step',required=True);x.add_argument('--result',type=Path,required=True);x.add_argument('--note',default='')
    for name in ('inspect','hold'):
        x=sub.add_parser(name);x.add_argument('--out',type=Path,required=True)
        if name=='hold':x.add_argument('--seconds',type=float,default=15)
    for name in ('pivot','zero-check','tcp-check','orientation','frame-fit'):
        x=sub.add_parser(name);x.add_argument('--input',type=Path,required=True);x.add_argument('--side',choices=('left','right'),required=True);x.add_argument('--out',type=Path,required=True)
    for name in ('capture-pose','vr-check'):
        x=sub.add_parser(name);x.add_argument('--out',type=Path,required=True);x.add_argument('--host',default='127.0.0.1');x.add_argument('--port',type=int,default=8451)
        x.add_argument('--cert',type=Path);x.add_argument('--pair-file',type=Path);x.add_argument('--seconds',type=float,default=3 if name=='capture-pose' else 15)
        if name=='capture-pose':
            x.add_argument('--side',choices=('left','right'),required=True);x.add_argument('--tool-id',required=True)
        else:
            from ir_openarm.commissioning.observer import CASES
            x.add_argument('--case',choices=CASES,required=True);x.add_argument('--event-after',type=float,default=5)
            x.add_argument('--observed',action='store_true');x.add_argument('--notes',default='')
    x=sub.add_parser('template');x.add_argument('--kind',choices=('zero-check','tcp-check','orientation','frame-fit'),required=True);x.add_argument('--side',choices=('left','right'),required=True);x.add_argument('--tool-id',required=True);x.add_argument('--out',type=Path,required=True)
    x=sub.add_parser('native-key');x.add_argument('--out',type=Path,required=True)
    x=sub.add_parser('camera-check');x.add_argument('--config',type=Path);x.add_argument('--synthetic',action='store_true');x.add_argument('--seconds',type=float,default=8);x.add_argument('--observed',action='store_true');x.add_argument('--out',type=Path,required=True)
    x=sub.add_parser('install-tcp');x.add_argument('--left',type=Path,required=True);x.add_argument('--right',type=Path,required=True);x.add_argument('--left-orientation',type=Path);x.add_argument('--right-orientation',type=Path)
    x=sub.add_parser('trajectory');x.add_argument('args',nargs=argparse.REMAINDER)
    x=sub.add_parser('vr');x.add_argument('args',nargs=argparse.REMAINDER)
    args=p.parse_args()
    from ir_openarm.commissioning import evidence
    if args.command=='doctor':
        result=doctor();save(args.out,result);return 0 if result['passed'] else 2
    elif args.command=='init':print(evidence.initialize(args.out))
    elif args.command=='record':print(json.dumps(evidence.record(args.session,args.step,args.result,args.note),ensure_ascii=False))
    elif args.command=='status':print(json.dumps(evidence.status(args.session),ensure_ascii=False,indent=2))
    elif args.command=='report':print(evidence.export_html(args.session))
    elif args.command in ('inspect','hold'):
        cmd=[sys.executable,'-m','ir_openarm.cli.hold_check','--out',str(args.out)]
        cmd+=['--inspect'] if args.command=='inspect' else ['--seconds',str(args.seconds)]
        return subprocess.call(cmd)
    elif args.command in ('trajectory','vr'):
        rest=args.args[1:] if args.args[:1]==['--'] else args.args
        return subprocess.call([sys.executable,'-m','ir_openarm.cli.'+('probe_real' if args.command=='trajectory' else 'vr_real'),*rest])
    elif args.command in ('pivot','zero-check','tcp-check','orientation','frame-fit'):
        from ir_openarm.commissioning.metrology import pivot_fit,zero_check,tcp_accuracy,tool_orientation,frame_registration
        if args.input.is_dir() and args.command=='pivot':
            samples=[json.loads(f.read_text()) for f in sorted(args.input.rglob('result.json'))]
            if not samples or any(r.get('backend')!='hardware' or r.get('side')!=args.side or r.get('context')!=evidence.context() for r in samples):
                raise ValueError('pivot directory must contain current, same-side physical capture results')
            tools={s.get('tool_id') for s in samples}
            if len(tools)!=1 or None in tools:raise ValueError('pivot captures must identify the same tool')
            doc={'backend':'hardware','side':args.side,'samples':samples,'context':evidence.context(),'tool_id':tools.pop()}
        else:
            doc=json.loads(args.input.read_text());samples=doc['samples']
        if doc.get('backend')=='hardware' and doc.get('context')!=evidence.context():raise ValueError('physical measurement configuration changed or missing')
        if doc.get('backend')=='hardware' and args.command in ('pivot','orientation','tcp-check') and not doc.get('tool_id'):raise ValueError('physical TCP measurements require tool_id')
        if any(r.get('side',args.side)!=args.side for r in samples):raise ValueError('mixed-arm measurements')
        if doc.get('side')!=args.side:raise ValueError('measurement side mismatch')
        result={'pivot':pivot_fit,'zero-check':zero_check,'tcp-check':tcp_accuracy,'orientation':tool_orientation,'frame-fit':frame_registration}[args.command](samples)
        kind={'pivot':'tcp_pivot','zero-check':'zero','tcp-check':'external_tcp','orientation':'tcp_orientation','frame-fit':'frame_registration'}[args.command]
        result.update(tool_id=doc.get('tool_id'),backend=doc.get('backend','unverified'),side=args.side,acceptance_step=kind+'_'+args.side,input_sha256=evidence.sha(args.input) if args.input.is_file() else {str(f):evidence.sha(f) for f in sorted(args.input.rglob('result.json'))})
        save(args.out,result);print('passed='+str(result['passed']));return 0 if result['passed'] else 2
    elif args.command in ('capture-pose','vr-check'):
        from ir_openarm.commissioning.observer import capture,stationary_pose,analyze
        if not 1<=args.seconds<=120:raise ValueError('capture duration must be 1–120 seconds')
        if args.out.exists():raise ValueError('output directory already exists')
        args.out.mkdir(parents=True)
        rows=asyncio.run(capture(args.seconds,args.host,args.port,args.cert,args.pair_file,getattr(args,'event_after',args.seconds+1)))
        trace=save(args.out/'telemetry.json',{'rows':rows})
        result=stationary_pose(rows,args.side) if args.command=='capture-pose' else analyze(rows,args.case,args.observed,args.event_after)
        result.update(telemetry_sha256=evidence.sha(trace),notes=getattr(args,'notes',''))
        if args.command=='capture-pose':result['tool_id']=args.tool_id
        save(args.out/'result.json',result)
        if args.command=='vr-check':
            print('passed='+str(result['passed']));return 0 if result['passed'] else 2
    elif args.command=='template':
        from ir_openarm.commissioning.templates import template
        save(args.out,template(args.kind,args.side,args.tool_id))
    elif args.command=='native-key':
        from secure_native import credential
        credential(args.out,create=True);print('Native key written (contents withheld):',args.out)
    elif args.command=='camera-check':
        from ir_openarm.commissioning.camera_check import check
        result=check(args.config,args.synthetic,args.seconds,args.observed,args.out);save(args.out/'result.json',result)
        ok=result.get('capture_pipeline_passed',False) if args.synthetic else result['passed']
        print(('synthetic_pipeline_passed=' if args.synthetic else 'passed=')+str(ok));return 0 if ok else 2
    elif args.command=='install-tcp':
        frames={}
        if bool(args.left_orientation)!=bool(args.right_orientation):raise ValueError('provide both orientation reports or neither')
        for side,path in [('left',args.left),('right',args.right)]:
            r=json.loads(path.read_text())
            if r.get('backend')!='hardware' or r.get('side')!=side or r.get('kind')!='tcp_pivot' or r.get('passed') is not True or r.get('context')!=evidence.context() or not r.get('tool_id'):
                raise ValueError('both sides require passed physical pivot reports')
            from ir_openarm.commissioning.metrology import finite
            pos=finite(r['position_m'],(3,))
            if sum(pos**2)>.25:raise ValueError('TCP offset exceeds 0.5m')
            frames[side]=dict(position_m=pos.tolist(),quaternion_xyzw=[0,0,0,1],calibrated=False,
                              position_calibrated=True,orientation_calibrated=False,tool_id=r['tool_id'],evidence_sha256=evidence.sha(path))
        orientations={}
        if args.left_orientation:
            from ir_openarm.commissioning.metrology import rotation
            for side,path in [('left',args.left_orientation),('right',args.right_orientation)]:
                r=json.loads(path.read_text())
                if r.get('backend')!='hardware' or r.get('side')!=side or r.get('kind')!='tcp_orientation' or r.get('passed') is not True or r.get('context')!=evidence.context() or not r.get('tool_id'):
                    raise ValueError('invalid physical tool orientation report')
                if r['tool_id']!=frames[side]['tool_id']:raise ValueError('pivot and orientation refer to different tools')
                import mujoco,numpy as np
                rot=rotation(r['rotation']);q=finite(r['quaternion_xyzw'],(4,))
                if not np.isclose(np.linalg.norm(q),1,atol=1e-6):raise ValueError('orientation quaternion not unit length')
                mat=np.empty(9);mujoco.mju_quat2Mat(mat,np.roll(q,1))
                if not np.allclose(mat.reshape(3,3),rot,atol=1e-6):raise ValueError('orientation quaternion/rotation mismatch')
                orientations[side]=q.tolist()
                frames[side]['orientation_evidence_sha256']=evidence.sha(path)
        stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        # Translation only; preserve existing orientation, never invent it from a pivot fit.
        updates=[]
        for name in ('vr_config.json','vr_neck_config.json'):
            path=_sim_dir()/name;c=json.loads(path.read_text())
            for side in frames:
                frames[side]['quaternion_xyzw']=orientations.get(side,c.get('tcp_frames',{}).get(side,{}).get('quaternion_xyzw',[0,0,0,1]))
                frames[side]['calibrated']=side in orientations;frames[side]['orientation_calibrated']=side in orientations
                c.setdefault('tcp_frames',{})[side]=dict(frames[side])
            updates.append((path,c))
        for path,c in updates:
            path.with_name(path.name+'.'+stamp+'.bak').write_bytes(path.read_bytes())
            path.write_text(json.dumps(c,indent=2)+'\n')
        print('TCP configuration installed. Orientation calibrated: '+str(bool(orientations))+'. Old trajectory fingerprints invalid: regenerate and retest plans.')
    return 0


def cli_main():
    from ..terminal_log import run_logged
    raise SystemExit(run_logged(main))


if __name__ == '__main__':
    cli_main()
