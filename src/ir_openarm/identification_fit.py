"""Offline, pose-balanced empirical calibration. Never modifies runtime parameters."""
import json
from pathlib import Path

import numpy as np


def rmse(values):
    return float(np.sqrt(np.mean(np.square(values))))


def load_runs(paths):
    runs = []
    seen = set()
    for path in paths:
        path = Path(path).resolve()
        if path in seen:
            continue
        seen.add(path)
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if not rows or rows[0].get('kind') != 'meta' or rows[-1].get('kind') != 'end':
            raise ValueError(f'incomplete log: {path}')
        if not rows[-1].get('complete'):
            continue  # stopped/faulted runs must not train coefficients
        meta = rows[0]
        samples = [r for r in rows if r.get('kind') == 'sample' and r['phase'] == 'record']
        if not samples:
            continue
        runs.append({'meta': meta, 'samples': samples, 'path': str(path)})
    if not runs:
        raise ValueError('no completed recording runs')
    reference = runs[0]['meta']
    for run in runs:
        for key in ('side', 'load_note', 'files', 'joint_mapping'):
            if run['meta'][key] != reference[key]:
                raise ValueError(f'cannot mix different {key}: {run["path"]}')
    return runs


def static_point(run, joint, source):
    rows = [sample['joints'][str(joint)] for sample in run['samples']]
    good = [r for r in rows if abs(r['dq_rad_s']) < .025 and abs(r['target_rad']-r['q_rad']) < np.deg2rad(5)]
    if len(good) < 20 or len(good) < .7*len(rows):
        return None
    g = np.array([r['gravity_model_nm'] for r in good])
    y = np.array([r[source] for r in good])
    if not np.isfinite(g).all() or not np.isfinite(y).all():
        return None
    return np.array([np.median(g), np.median(y)])


def fit_runs(runs, torque_verified=False):
    source = 'torque_feedback_nm' if torque_verified else 'command_estimate_nm'
    train_labels={r['meta']['label'] for r in runs if r['meta']['split']=='train'}
    validation_labels={r['meta']['label'] for r in runs if r['meta']['split']=='validation'}
    if train_labels & validation_labels:
        raise ValueError('training and validation run labels overlap')
    report = {'schema':1, 'side':runs[0]['meta']['side'], 'load_note':runs[0]['meta']['load_note'],
              'source':source, 'automatically_applied':False,
              'method':'empirical per-joint gravity scale+bias; not mass/COM/inertia identification',
              'limitations':['Static friction may appear as bias; current torque is not a joint torque sensor.',
                             'Command estimate is reconstructed PD+FF, not independent measured torque.',
                             'Fit files are offline candidates, never loaded by motion scripts.'],
              'runs':[{'path':r['path'],'label':r['meta']['label'],'split':r['meta']['split'], 'mode':r['meta']['mode']} for r in runs],
              'gravity':{}, 'friction':{}, 'acquisition_summary':[]}
    for run in runs:
        samples=run['samples']
        times=np.array([s['t_s'] for s in samples])
        intervals=np.diff(times)
        info={'label':run['meta']['label'],'mode':run['meta']['mode'],
              'samples':len(samples),'record_duration_s':float(times[-1]-times[0]),
              'median_hz':float(1/np.median(intervals)) if len(intervals) and np.median(intervals)>0 else None,
              'joints':{}}
        for i in range(1,8):
            rows=[s['joints'][str(i)] for s in samples if str(i) in s['joints']]
            if not rows or not all('q_rad' in r and 'target_rad' in r for r in rows):
                continue
            error=np.array([r['target_rad']-r['q_rad'] for r in rows])
            info['joints'][str(i)]={'tracking_rmse_deg':float(np.rad2deg(rmse(error))),
                                     'max_error_deg':float(np.rad2deg(np.max(np.abs(error)))),
                                     'position_change_deg':float(np.rad2deg(rows[-1]['q_rad']-rows[0]['q_rad'])),
                                     'max_speed_rad_s':float(max(abs(r['dq_rad_s']) for r in rows)),
                                     'feedback_vs_command_rmse_nm':rmse([r['torque_feedback_nm']-r['command_estimate_nm'] for r in rows])}
        report['acquisition_summary'].append(info)
    for joint in range(1, 8):
        train, validation, train_labels, val_labels = [], [], [], []
        for run in runs:
            if run['meta']['mode'] != 'hold':
                continue
            point = static_point(run, joint, source)
            if point is None:
                continue
            if run['meta']['split'] == 'train':
                train.append(point);train_labels.append(run['meta']['label'])
            else:
                validation.append(point);val_labels.append(run['meta']['label'])
        info = {'train_poses':len(train), 'validation_poses':len(validation), 'status':'insufficient_data'}
        report['gravity'][str(joint)] = info
        if len(set(train_labels)) < 5 or len(set(val_labels)) < 2:
            continue
        if set(train_labels) & set(val_labels):
            info['status'] = 'train_validation_labels_overlap'; continue
        t, v = np.array(train), np.array(validation)
        # Gravity-only joints near zero do not identify a meaningful ratio.
        if np.ptp(t[:, 0]) < .3 or np.max(np.abs(t[:, 0])) < .3:
            info['status'] = 'gravity_excitation_too_small'; continue
        design = np.c_[t[:, 0], np.ones(len(t))]
        solution, _, rank, _ = np.linalg.lstsq(design, t[:, 1], rcond=None)
        scale, bias = map(float, solution)
        if rank < 2 or not 0 < scale <= 1.5:
            info.update(status='implausible_fit', scale=scale, bias_nm=bias);continue
        train_error = t[:, 1]-(scale*t[:, 0]+bias)
        val_error = v[:, 1]-(scale*v[:, 0]+bias)
        baseline = v[:, 1]-.8*v[:, 0]
        info.update(status='offline_candidate', scale=scale, bias_nm=bias,
                    train_rmse_nm=rmse(train_error), validation_rmse_nm=rmse(val_error),
                    baseline_08_validation_rmse_nm=rmse(baseline),
                    validation_improved=rmse(val_error)<rmse(baseline),
                    gravity_range_nm=[float(t[:, 0].min()), float(t[:, 0].max())])
    # Dynamic residuals are tentative: use only low-acceleration bidirectional
    # samples and independently labelled validation sweeps. No online application.
    for joint in range(1, 8):
        info = {'status':'requires_validated_gravity_and_bidirectional_sweeps'}
        report['friction'][str(joint)] = info
        gravity = report['gravity'][str(joint)]
        if gravity.get('status') != 'offline_candidate' or not gravity.get('validation_improved'):
            continue
        groups = {'train':[], 'validation':[]}
        for run in runs:
            if run['meta']['mode'] != 'sweep' or run['meta']['axis'] != joint:
                continue
            previous = None
            for sample in run['samples']:
                row = sample['joints'][str(joint)]
                if previous is not None:
                    tprev, velocityprev = previous
                    dt = sample['t_s']-tprev
                    acceleration = (row['dq_rad_s']-velocityprev)/dt if dt > 0 else np.inf
                    speed = row['dq_rad_s']
                    if .005 < abs(speed) < .10 and abs(acceleration) < .08:
                        residual = row[source]-gravity['scale']*row['gravity_model_nm']-gravity['bias_nm']
                        groups[run['meta']['split']].append([np.sign(speed), speed, residual])
                previous = (sample['t_s'], row['dq_rad_s'])
        train, val = np.array(groups['train']), np.array(groups['validation'])
        if len(train) < 60 or len(val) < 30:
            continue
        if any(np.sum(group[:, 0] == sign) < 10 for group in (train, val) for sign in (-1, 1)):
            continue
        if np.ptp(np.abs(train[:, 1])) < .01:
            info['status']='speed_excitation_too_small';continue
        design = train[:, :2]
        # Normalized condition number detects inseparable Coulomb/viscous terms.
        cond = float(np.linalg.cond(design/np.linalg.norm(design, axis=0)))
        if cond > 30:
            info['status']='ill_conditioned';continue
        coef, _, _, _ = np.linalg.lstsq(design, train[:, 2], rcond=None)
        if np.any(coef < 0) or not np.isfinite(coef).all():
            info['status']='nonphysical_or_confounded_fit';continue
        info.update(status='offline_candidate', coulomb_nm=float(coef[0]),
                    viscous_nm_s_rad=float(coef[1]), samples_train=len(train), samples_validation=len(val),
                    validation_rmse_nm=rmse(val[:, 2]-val[:, :2]@coef),
                    uncompensated_validation_rmse_nm=rmse(val[:, 2]),
                    warning='Acceleration coupling, feedback quantization and static-model error remain confounders.')
    return report


def write_report(report, folder):
    folder = Path(folder);folder.mkdir(parents=True, exist_ok=True)
    # Exclusive output prevents accidental replacement of earlier evidence.
    with (folder/'candidate.json').open('x') as out:
        json.dump(report, out, ensure_ascii=False, indent=2, allow_nan=False)
    lines = ['# 实机辨识报告（离线候选，不自动应用）', '',
             f'力矩来源：`{report["source"]}`。负载备注：{report["load_note"]}。', '',
             '这是逐轴重力比例/偏置与低速摩擦估计，不是完整质量、质心或惯量辨识。', '',
             '| 轴 | 状态 | 重力比例 | 偏置 Nm | 验证 RMSE Nm | 原0.8验证 RMSE Nm |',
             '|---|---|---|---|---|---|']
    for joint, row in report['gravity'].items():
        def value(key):
            v=row.get(key);return f'{v:.4f}' if isinstance(v,(int,float)) else '—'
        lines.append(f'| J{joint} | {row["status"]} | {value("scale")} | {value("bias_nm")} | {value("validation_rmse_nm")} | {value("baseline_08_validation_rmse_nm")} |')
    lines += ['', '## 摩擦估计', '']
    for joint, row in report['friction'].items():
        lines.append(f'- J{joint}: `{row["status"]}`'+(f'，库仑项 {row["coulomb_nm"]:.4f} Nm，黏性项 {row["viscous_nm_s_rad"]:.4f} Nm·s/rad。' if 'coulomb_nm' in row else ''))
    lines += ['', '## 采集质量', '', '| 标签 | 模式 | 样本数 | 有效记录时长 s | 采样频率中位数 Hz |', '|---|---|---|---|---|']
    for row in report['acquisition_summary']:
        hz=f'{row["median_hz"]:.1f}' if row['median_hz'] is not None else '—'
        lines.append(f'| {row["label"]} | {row["mode"]} | {row["samples"]} | {row["record_duration_s"]:.2f} | {hz} |')
    lines += ['', '逐轴跟踪误差、位置变化、速度、反馈与指令力矩差值详见 candidate.json 的 acquisition_summary。反馈/指令差值不是力矩精度的独立标定。']
    lines += ['', '## 使用限制', '']+[f'- {s}' for s in report['limitations']]
    (folder/'report.md').write_text('\n'.join(lines)+'\n')
