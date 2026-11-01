#!/usr/bin/env python3
"""Bind completed offline report to reviewed runtime; not hardware authorization."""
import argparse
import json
from pathlib import Path
from ir_openarm.tracking_probe import ROOT,digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    args=p.parse_args()
    plan=json.loads((args.directory/'plan.json').read_text())
    report=json.loads((args.directory/'report.json').read_text())
    if len(plan['cases'])!=36 or set(report['cases'])!={c['id'] for c in plan['cases']}:
        raise ValueError('36-case simulation report is not complete')
    for name,value in plan['files'].items():
        if digest(ROOT/name)!=value:raise ValueError(f'simulation source changed: {name}')
    files=['probe_real.py','sim/probe_validation.py','sim/probe_approach.py','sim/tracking_probe.py','sim/clearance_parts.py','sim/vr_core.py',
           'ir_openarm/vr_hardware.py','ir_openarm/bus.py','ir_openarm/identification.py','gravity_drag.py',
           'ir_openarm/commissioning/evidence.py','ir_openarm/mirror_process.py','sim/hardware_mirror.py',
           'config/vr_hardware.json','config/dual_arm_ports.json','config/joint_calibration.json',
           'config/joint_calibration_right.json']
    data={'hardware_authorized':False,'plan_sha256':digest(args.directory/'plan.json'),
          'report_sha256':digest(args.directory/'report.json'),
          'runtime_files':{f:digest(ROOT/f) for f in files}}
    (args.directory/'deployment_manifest.json').write_text(json.dumps(data,indent=2)+'\n')
    print(args.directory/'deployment_manifest.json')


if __name__=='__main__':main()
