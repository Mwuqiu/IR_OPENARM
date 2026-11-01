"""Replay recorded input without a viewer, optionally using archived control code."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'logs/hold_diagnosis_20261026'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--original', action='store_true')
    args = p.parse_args()
    tag = 'original' if args.original else 'fixed'
    if args.original:
        for name in ('vr_core', 'continuous_control'):
            spec = importlib.util.spec_from_file_location(name, OUT/(name+'.before.py'))
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
    from offline_teleop import replay, load_records
    from continuous_control import ContinuousDualArmVR
    trace = ContinuousDualArmVR.trace
    def detailed_trace(self):
        result = trace(self)
        for side,a in self.arms.items():
            result[side]['velocity_rad_s'] = self.data.qvel[a['dof']].tolist()
            result[side]['torque_nm'] = self.data.actuator_force[a['act']].tolist()
        return result
    ContinuousDualArmVR.trace = detailed_trace
    source = ROOT/'logs/vr_pick_place/20261026_013428/input.jsonl'
    meta = json.loads(source.open().readline())
    report = replay(load_records(source), ROOT/'sim/vr_pick_place_config.json',
                    OUT/f'rebound_{tag}_trace.jsonl', initial_state=meta)
    (OUT/f'rebound_{tag}_report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(tag, 'complete')


if __name__ == '__main__':
    main()
