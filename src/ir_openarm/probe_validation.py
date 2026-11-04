"""Shared probe artifact validation and physical progression gates (no IO to devices)."""
import json
from pathlib import Path
import numpy as np
from .tracking_probe import (ROOT, STAGES, SIDES, Clearance, build_case, digest,
                            make_sim, preflight, probe_baseline)


def load_case(plan_path, case_id, layer):
    plan_path = Path(plan_path)
    manifest = json.loads(plan_path.with_name('deployment_manifest.json').read_text())
    if manifest['plan_sha256'] != digest(plan_path) or manifest['report_sha256'] != digest(plan_path.with_name('report.json')):
        raise ValueError('plan/report changed after validation')
    for name, expected in manifest['runtime_files'].items():
        if digest(ROOT/name) != expected:
            raise ValueError(f'probe runtime changed: {name}; rerun regression and seal')
    plan = json.loads(plan_path.read_text())
    if plan.get('schema') != 1 or plan.get('profile') != probe_baseline():
        raise ValueError('plan schema/profile does not match current code')
    for name, expected in plan['files'].items():
        if digest(ROOT/name) != expected:
            raise ValueError(f'plan source changed: {name}; rerun simulation')
    matches = [c for c in plan['cases'] if c['id'] == case_id]
    if len(matches) != 1:
        raise ValueError('case missing or duplicated')
    case = matches[0]
    sim = make_sim(probe_baseline())
    rebuilt = build_case(sim, case['stage'], case['side'], case['pattern'])
    for key in rebuilt:
        if rebuilt[key] != case[key]:
            raise ValueError(f'case modified: {key}')
    check = preflight(sim, case, Clearance(sim))
    if not check['accepted']:
        raise ValueError(f'path rejected: {check["reasons"]}')
    report = json.loads(plan_path.with_name('report.json').read_text())
    result = report['cases'][case_id].get(layer, {})
    if not result.get('completed') or result.get('torque_saturated',True):
        raise ValueError('this layer did not complete simulation within the stop envelope')
    # Accuracy failure can be diagnosed only in the first tier. Higher tiers
    # require both simulated accuracy and previous physical-tier success.
    if case['stage'] != 'check' and not result.get('passed'):
        raise ValueError('higher tier failed simulated accuracy gates')
    return sim, case, digest(plan_path)


def requirements(case, layer):
    needed = []
    stage,side,pattern = case['stage'],case['side'],case['pattern']
    tiers = list(STAGES)
    if stage != tiers[0]:
        needed.append((f'{tiers[tiers.index(stage)-1]}_{side}_{pattern}', layer))
    if layer == 'cartesian':
        needed.append((case['id'], 'joint'))
    if side == 'both':
        needed.extend((f'{stage}_{s}_{pattern}',layer) for s in SIDES)
    return needed


def check_evidence(case, layer, paths, plan_hash):
    from ir_openarm.commissioning.evidence import context
    current=context()
    proofs = [json.loads(Path(p).read_text()) for p in paths]
    for case_id, required_layer in requirements(case,layer):
        if not any(p.get('backend')=='hardware' and p.get('case_id')==case_id
                   and p.get('layer')==required_layer and p.get('plan_sha256')==plan_hash
                   and p.get('context')==current and p.get('passed') is True and p.get('disabled_confirmed') is True for p in proofs):
            raise ValueError(f'missing successful physical run: {case_id} / {required_layer}')


def check_start(sim, case, tolerance_rad=.02):
    if not np.isfinite(tolerance_rad) or not .005<=tolerance_rad<=.05:
        raise ValueError('start tolerance outside 0.005–0.05rad')
    expected = np.asarray(case['nodes_rad'][0])
    for n,s in enumerate(SIDES):
        a=sim.arms[s]
        actual=sim.data.qpos[a['q']]
        if not np.isfinite(actual).all() or np.max(np.abs(actual-expected[n])) > tolerance_rad:
            raise ValueError(f'{s}: not at planned start (tolerance {tolerance_rad:g}rad)')
        velocity=sim.data.qvel[a['dof']]
        if not np.isfinite(velocity).all() or np.max(np.abs(velocity)) > .03:
            raise ValueError(f'{s}: arm has not settled')
        if np.any(actual<a['limits'][:,0]) or np.any(actual>a['limits'][:,1]):
            raise ValueError(f'{s}: outside working interval')
