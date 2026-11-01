#!/usr/bin/env python3
"""A/B feedback timing while disabled. Never enables or writes motor parameters."""
from contextlib import ExitStack
from datetime import datetime
import json
from pathlib import Path
import time
from zoneinfo import ZoneInfo
import numpy as np
from serial.tools import list_ports
from check_dual_motors import resolve_dual_ports
from gravity_drag import GravityDragSession
from ir_openarm.bus import OpenArmBus
from ir_openarm.identification import settings

ROOT=Path(__file__).resolve().parent


def main():
    out=ROOT/'logs/feedback_benchmark'/datetime.now(ZoneInfo('Asia/Taipei')).strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True)
    print('Read-only timing: '+str(out),flush=True)
    mapping=resolve_dual_ports(json.loads((ROOT/'config/dual_arm_ports.json').read_text()),list_ports.comports())
    result=dict(read_only=True,completed=False,phases=[])
    with ExitStack() as stack,(out/'samples.jsonl').open('x') as log:
        sessions={s:GravityDragSession(stack.enter_context(OpenArmBus(mapping[s]['device'],timeout=.08,retries=2)),settings(ROOT/f'config/gravity_drag_{s}.json')) for s in ('left','right')}
        try:
            for session in sessions.values():session.preflight()
            for index,interval in enumerate((.002,.0005,.002,.0005)):
                for session in sessions.values():session.bus.status_poll_interval_s=interval
                durations=[];queries=[];ages=[]
                for n in range(30):
                    began=time.monotonic();frames={s:session.read_frame(0) for s,session in sessions.items()};ended=time.monotonic()
                    duration=(ended-began)*1000;durations.append(duration)
                    queries.extend([r['query_s']*1000 for f in frames.values() for r in f.values()]);ages.extend([(ended-r['feedback_monotonic_s'])*1000 for f in frames.values() for r in f.values()])
                    log.write(json.dumps(dict(phase=index,poll_interval_ms=interval*1000,read_ms=duration,frames=frames))+'\n');log.flush()
                row=dict(poll_interval_ms=interval*1000,frames=len(durations),read_ms_p50_p99_max=np.percentile(durations,[50,99,100]).tolist(),query_ms_p50_p99_max=np.percentile(queries,[50,99,100]).tolist(),max_feedback_age_ms=max(ages))
                result['phases'].append(row);print(json.dumps(row),flush=True)
            result['completed']=True
        finally:(out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    return 0


if __name__=='__main__':
    from ir_openarm.terminal_log import run_logged
    raise SystemExit(run_logged(main))
