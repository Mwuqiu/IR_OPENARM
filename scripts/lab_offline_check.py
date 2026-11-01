#!/usr/bin/env python3
"""Repeatable device-free lab suite: never opens robot ports or enables motors."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path)
    p.add_argument('--plan',type=Path,help='optional already sealed plan for --validate-only')
    p.add_argument('--skip-video',action='store_true',help='skip FFmpeg synthetic camera pipeline')
    args=p.parse_args()
    out=(args.out or ROOT/'logs/vr_diagnostics'/('lab_offline_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))).resolve()
    out.mkdir(parents=True,exist_ok=False);results=[]
    def run(name,command):
        log=out/(name+'.log')
        print(name,flush=True)
        with log.open('x') as f:
            proc=subprocess.run(command,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
        results.append(dict(name=name,passed=proc.returncode==0,returncode=proc.returncode,log=str(log)))
        if proc.returncode:print(f'FAILED: {log}',flush=True)
    run('python_tests',[sys.executable,'-m','unittest','discover','-s','tests','-v'])
    for name in ('vr_browser','vr_panel'):run(name,['node','tests/test_'+name+'.cjs'])
    run('javascript_syntax',['node','--check','sim/vr.js'])
    files=['lab_check.py','hold_check.py','vr_real.py','probe_real.py','sim/vr_dual.py','sim/vr_server.py',
           'sim/native_input.py','sim/secure_native.py','sim/real_cameras.py','sim/probe_validation.py']
    files+=list(map(str,(ROOT/'ir_openarm/commissioning').glob('*.py')))
    run('python_syntax',[sys.executable,'-m','py_compile',*files])
    run('doctor',[sys.executable,'lab_check.py','doctor','--out',str(out/'doctor.json')])
    run('ledger_init',[sys.executable,'lab_check.py','init','--out',str(out/'pending_lab_session')])
    run('ledger_report',[sys.executable,'lab_check.py','report','--session',str(out/'pending_lab_session')])
    for kind in ('zero-check','orientation','frame-fit','tcp-check'):
        run('template_'+kind,[sys.executable,'lab_check.py','template','--kind',kind,'--side','left',
                             '--tool-id','REPLACE_WITH_PHYSICAL_TOOL_ID','--out',str(out/(kind+'_blank.json'))])
    if not args.skip_video:
        run('synthetic_video',[sys.executable,'lab_check.py','camera-check','--synthetic','--seconds','5','--out',str(out/'synthetic_cameras')])
        path=out/'synthetic_cameras/result.json'
        good=path.exists() and json.loads(path.read_text()).get('capture_pipeline_passed') is True
        results.append(dict(name='synthetic_video_metrics',passed=good))
    if args.plan:
        run('sealed_plan_validation',[sys.executable,'probe_real.py','--plan',str(args.plan.resolve()),
                                      '--case','check_left_yaw','--layer','joint','--validate-only'])
    result=dict(backend='offline',no_device_access=True,passed=all(r['passed'] for r in results),checks=results,
                physical_acceptance_passed=False,quest_apk_built=False)
    (out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(out/'result.json',flush=True)
    return 0 if result['passed'] else 2


if __name__=='__main__':raise SystemExit(main())
