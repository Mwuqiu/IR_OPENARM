#!/usr/bin/env python3
"""Offline screens for bounded gain changes; no hardware imports or access."""
import argparse
import json
from pathlib import Path
from evaluate_bounded_compensation import simulate
from ir_openarm.tracking_probe import ROOT,profile,digest
from ir_openarm.experimental_profiles import HIGH_DAMPED_GAINS


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    p.add_argument('--factor',type=float,choices=[1.5,2.,3.],required=True)
    p.add_argument('--j7-factor',type=float,choices=[4.],help='Only J7: Kp4x, Kd2.4x; other axes retain factor/Kd2x')
    p.add_argument('--velocity-scale',type=float,choices=[.015,.0075,.005],default=.015)
    p.add_argument('--gain-family',choices=['previous','high_damped'],default='previous')
    p.add_argument('--control-hz',type=int,choices=[30,60],default=30)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    base=profile();gains={k:[v*(args.factor if k=='kp' else 2.) for v in base[k]] for k in ('kp','kd')}
    if args.j7_factor is not None:
        gains['kp'][6]=base['kp'][6]*args.j7_factor;gains['kd'][6]=base['kd'][6]*2.4
    if args.gain_family=='high_damped':
        if args.j7_factor is not None:raise ValueError('explicit high-damped profile has its own J7 gains')
        gains={k:list(v) for k,v in HIGH_DAMPED_GAINS.items()}
    bounds=ROOT/'logs/bounded_compensation_sensitivity_20261028/candidate_bounds.json'
    c=json.loads(bounds.read_text());plan=json.loads((ROOT/'logs/friction_probe_ready_20261027/ready_plan.json').read_text())
    results=[]
    for scale in (.5,1.,1.5):
        result=simulate(plan,c['bands_nm'],c['biases_for_synthetic_model_only'],scale,1.,args.out/f'scale_{scale}.jsonl',gains=gains,compensation_velocity_scale_rad_s=args.velocity_scale,control_hz=args.control_hz)
        results.append(result)
        print(json.dumps({k:v for k,v in result.items() if k!='joints'}),flush=True)
    (args.out/'screen.json').write_text(json.dumps(dict(synthetic_only=True,gains=gains,gain_family=args.gain_family,control_hz=args.control_hz,compensation_velocity_scale_rad_s=args.velocity_scale,bounds_sha256=digest(bounds),results=results),indent=2)+'\n')


if __name__=='__main__':main()
