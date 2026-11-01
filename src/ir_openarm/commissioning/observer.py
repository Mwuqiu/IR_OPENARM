"""TLS read-only telemetry capture and bounded, human-witnessed VR checks."""
import asyncio
import json
from pathlib import Path
import ssl
import time
from urllib.parse import quote
import numpy as np
from ..paths import sim_dir

CASES=('vr_clutch_left','vr_clutch_right','vr_release','vr_tracking_loss','vr_disconnect','vr_reconnect','vr_disable','neck_tracking')


def _runtime_dir():
    sim = sim_dir()
    if sim is None:
        raise RuntimeError('sim/ runtime directory unavailable outside the repository')
    return sim / '.vr-real-runtime'


async def capture(seconds=15,host='127.0.0.1',port=8451,cert=None,pair_file=None,event_after=5):
    from websockets.asyncio.client import connect
    cert=Path(cert or _runtime_dir()/'cert.pem')
    pair=Path(pair_file or _runtime_dir()/'pairing_token').read_text().strip()
    context=ssl.create_default_context(cafile=str(cert))
    uri=f'wss://{host}:{port}/observe?pair={quote(pair)}';rows=[];start=time.monotonic();announced=False
    async with connect(uri,ssl=context,origin=f'https://{host}:{port}',max_size=2**20,open_timeout=5) as ws:
        while time.monotonic()-start<seconds:
            if not announced and time.monotonic()-start>=event_after:
                print('现在执行本项人工动作；不要重新进入VR或重新握把，除非本项明确要求。',flush=True);announced=True
            await ws.send(json.dumps({'action':'status'}))
            status=json.loads(await asyncio.wait_for(ws.recv(),timeout=2))
            if status.get('control',{}).get('backend')!='hardware':raise ValueError('expected physical backend telemetry')
            rows.append(dict(time_s=time.monotonic()-start,status=status))
            await asyncio.sleep(.05)
    return rows


def analyze(rows,case,observed=False,event_after=5):
    if case not in CASES:raise ValueError('unknown VR acceptance case')
    if len(rows)<20:raise ValueError('not enough telemetry')
    before=[r['status'] for r in rows if r['time_s']<event_after]
    after=[r['status'] for r in rows if r['time_s']>=event_after+1]
    ending=after[-10:]
    reasons=[]
    from .evidence import context
    current=context()
    if any(r['status'].get('configuration_context')!=current for r in rows):reasons.append('configuration mismatch')
    if not before or len(ending)<10:reasons.append('missing before/after observation window')
    def connected(r):
        return r['native'].get('connected',False) if 'native' in r else r.get('input_owner_connected',False)
    def engaged(r,side):return r.get(side,{}).get('engaged') is True
    def both_released(r):return not any(engaged(r,s) for s in ('left','right'))
    if any(r['status']['control'].get('fault') for r in rows):reasons.append('backend fault occurred')
    if max(np.diff([r['time_s'] for r in rows]),default=0)>.5:reasons.append('observer telemetry gap')
    fresh=[]
    for row in rows:
        s=row['status'];now=s.get('server_monotonic_s');m=s.get('metrology',{})
        fresh.append(now is not None and all(k in m and 0<=now-m[k]['feedback_monotonic_s']<=.3 for k in ('left','right')))
    if not all(fresh):reasons.append('missing/stale physical feedback')
    for side in ('left','right'):
        stamps=[r['status'].get('metrology',{}).get(side,{}).get('feedback_monotonic_s',float('nan')) for r in rows]
        if not np.isfinite(stamps).all() or len(set(stamps))<len(rows)*.5 or any(v<0 for v in np.diff(stamps)):
            reasons.append(side+' feedback frozen or reversed')
    if case.startswith('vr_clutch_'):
        side=case.rsplit('_',1)[1];other='right' if side=='left' else 'left'
        if not any(both_released(s) for s in before):reasons.append('no released baseline')
        if not any(engaged(s,side) and not engaged(s,other) for s in after):reasons.append('single-arm clutch not observed')
    elif case in ('vr_release','vr_tracking_loss','vr_disconnect'):
        if not any(not both_released(s) for s in before):reasons.append('no engaged baseline')
        if not ending or not all(both_released(s) for s in ending):reasons.append('tracking not released')
        if case!='vr_release' and not all(s['control']['mode']=='hold' for s in ending):reasons.append('hold not observed')
        if ending and any(abs(v)>.05 for s in ending for a in s.get('metrology',{}).values() for v in a['dq_rad_s']):reasons.append('arms did not settle')
    elif case=='vr_reconnect':
        if not any(not connected(s) and s['control']['mode']=='hold' for s in before):reasons.append('no disconnected hold baseline')
        if not any(connected(s) is True for s in after):reasons.append('reconnection not observed')
        if not all(both_released(s) and s['control']['mode']=='hold' for s in ending):reasons.append('reconnection resumed control')
    elif case=='vr_disable':
        if not any(s['control']['enabled'] for s in before):reasons.append('no enabled baseline')
        if not ending or not all(not s['control']['enabled'] and s['control'].get('disabled_confirmed') is True for s in ending):reasons.append('dual disable not confirmed')
    elif case=='neck_tracking':
        if rows[-1]['time_s']-rows[0]['time_s']<55:reasons.append('neck test needs at least 55s of telemetry')
        fraction=sum(r['status'].get('native',{}).get('connected') is True and
                     all(r['status'].get('native',{}).get('tracking_valid',{}).get(k) is True for k in ('left','right'))
                     for r in rows)/len(rows)
        if fraction<.95:reasons.append('native tracking availability below 95%')
        if not all(any(engaged(s,k) for s in after) for k in ('left','right')):reasons.append('both hands were not exercised')
    if not observed:reasons.append('physical action not witnessed/confirmed by operator')
    return dict(backend='hardware',acceptance_step=case,passed=not reasons,reasons=reasons,
                operator_observed=observed,samples=len(rows),cue_s=event_after,
                note='Cue time is not a measured physical fault timestamp; not a certified reaction-time test.')


def stationary_pose(rows,side):
    if side not in ('left','right') or len(rows)<20:raise ValueError('need side and at least 20 samples')
    samples=[r['status']['metrology'][side] for r in rows]
    stamps=[s['feedback_monotonic_s'] for s in samples]
    if len(set(stamps))<10:raise ValueError('repeated feedback is not a stationary measurement')
    q=np.array([s['q_rad'] for s in samples]);v=np.array([s['dq_rad_s'] for s in samples])
    if not np.isfinite(q).all() or not np.isfinite(v).all() or np.max(np.abs(v))>.02 or np.max(np.ptp(q,axis=0))>.003:
        raise ValueError('arm moved during pivot sampling')
    for row,sample in zip(rows,samples):
        age=row['status']['server_monotonic_s']-sample['feedback_monotonic_s']
        if not 0<=age<=.3:raise ValueError('stale metrology feedback')
    sample=samples[len(samples)//2]
    from .evidence import context
    current=context()
    if any(r['status'].get('configuration_context')!=current for r in rows):raise ValueError('configuration changed during sampling')
    return dict(backend='hardware',side=side,stationary=True,context=context(),**sample)
