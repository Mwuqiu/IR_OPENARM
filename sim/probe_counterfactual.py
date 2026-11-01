#!/usr/bin/env python3
"""Isolate gravity feedforward in simulation; never changes hardware settings."""
import argparse
import json
from pathlib import Path
import numpy as np
import ir_openarm.tracking_probe as tracking_probe as probe


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    original=probe.make_sim
    def full_gravity():
        sim=original()
        sim.probe_scales={s:np.ones(7) for s in probe.SIDES}
        return sim
    probe.make_sim=full_gravity
    sim=probe.make_sim();clear=probe.Clearance(sim)
    report={'simulation_only':True,'change':'gravity scales 1.0; same hardware PD and torque limits','cases':{}}
    for stage,side,pattern in [('check','left','yaw'),('normal','left','yaw'),('wide','both','reach')]:
        case=probe.build_case(sim,stage,side,pattern)
        checked=probe.preflight(sim,case,clear)
        row={'preflight':checked}
        if checked['accepted']:
            for layer in ('joint','cartesian'):
                row[layer]=probe.run_case(case,layer,args.out/f'{case["id"]}_{layer}.jsonl')
        report['cases'][case['id']]=row
        (args.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        print(case['id'],json.dumps(row),flush=True)


if __name__=='__main__':main()
