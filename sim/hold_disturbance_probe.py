"""Offline holding regression with a persistent external TCP load; no device IO."""
import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests.test_continuous_control import align, target_packet, CONFIG
from tests.test_preview_control import frame
from continuous_control import ContinuousDualArmVR


def run(case):
    sim = ContinuousDualArmVR(CONFIG)
    driver = align(sim)
    driver.feed(frame(0, grip=True), physics=True)
    packet = target_packet(sim, [.4, 0, 0]) if case == 'unreachable' else frame(0, grip=True)
    if case == 'missing_controller':
        packet['controllers']['left'] = None
    if case == 'released':
        packet = frame(0)
    gap = .001 if case == 'clearance' else 1.
    with patch.object(sim.clearance, 'minimum', return_value=gap):
        driver.feed(packet, physics=True)
        a = sim.arms['left']
        command = a['command'].copy()
        start = sim.tcp('left')[0].copy()
        rows = []
        for i in range(300):
            # Downward 2 N load at the configured TCP, held constant for 5 s.
            jac, _ = sim.tcp_jacobian('left')
            sim.data.qfrc_applied[a['dof']] = jac.T @ np.array([0., 0., -2.])
            driver.feed(packet, physics=True)
            rows.append({'t': (i+1)/60, 'z_drop_mm': float((start[2]-sim.tcp('left')[0][2])*1000),
                         'command_drift_rad': float(np.max(np.abs(a['command']-command)))})
        return {'case': case, 'load_n': 2, 'duration_s': 5,
                'max_command_drift_rad': max(r['command_drift_rad'] for r in rows),
                'final_z_drop_mm': rows[-1]['z_drop_mm'], 'samples': rows}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = [run(c) for c in ('released', 'unreachable', 'clearance', 'missing_controller')]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps([{k:v for k,v in r.items() if k != 'samples'} for r in result], indent=2))
