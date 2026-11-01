"""Append-only, hash-linked evidence ledger; missing steps never count as passed."""
from datetime import datetime,timezone
import hashlib
import html
import json
from pathlib import Path
import uuid

STEPS=('read_only_preflight','zero_left','zero_right','tcp_pivot_left','tcp_pivot_right',
       'tcp_orientation_left','tcp_orientation_right','external_tcp_left','external_tcp_right','static_hold','joint_trajectory','cartesian_trajectory',
       'vr_clutch_left','vr_clutch_right','vr_release','vr_tracking_loss','vr_disconnect',
       'vr_reconnect','vr_disable','real_cameras','neck_tracking')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def context():
    from ..paths import config_dir, sim_dir
    cfg = config_dir()
    sim = sim_dir()
    names = ['dual_arm_ports.json', 'vr_hardware.json', 'gravity_drag_left.json',
             'gravity_drag_right.json', 'joint_calibration.json', 'joint_calibration_right.json',
             'joint_ranges.json', 'joint_ranges_right.json']
    result = {f'config/{name}': sha(cfg / name) if (cfg / name).exists() else None for name in names}
    for name in ('vr_config.json', 'vr_neck_config.json'):
        path = (sim / name) if sim else None
        result[f'sim/{name}'] = sha(path) if path and path.exists() else None
    return result


def initialize(directory):
    root=Path(directory);root.mkdir(parents=True,exist_ok=False)
    (root/'session.json').write_text(json.dumps(dict(schema=1,id=uuid.uuid4().hex,created=datetime.now(timezone.utc).isoformat(),steps=STEPS,context=context()),indent=2)+'\n')
    (root/'evidence.jsonl').touch()
    return root


def record(directory,step,path,note=''):
    root=Path(directory)
    if step not in STEPS:raise ValueError('unknown acceptance step')
    session=json.loads((root/'session.json').read_text())
    path=Path(path).resolve();result=json.loads(path.read_text())
    # A real result must explicitly identify physical provenance. A synthetic
    # report must not turn green just because its unit tests passed.
    if result.get('backend')!='hardware':raise ValueError('only physical evidence may complete a lab step')
    if result.get('acceptance_step')!=step:raise ValueError('report belongs to a different acceptance step')
    if step in ('joint_trajectory','cartesian_trajectory') and (result.get('side')!='both' or result.get('disabled_confirmed') is not True):
        raise ValueError('trajectory acceptance requires a dual-arm run with confirmed disable')
    if result.get('context')!=session['context'] or context()!=session['context']:
        raise ValueError('robot/calibration/control configuration changed; start a new acceptance session')
    previous=(root/'evidence.jsonl').read_bytes()
    row=dict(step=step,path=str(path),sha256=sha(path),passed=result.get('passed') is True,
             previous_sha256=hashlib.sha256(previous).hexdigest(),note=note,
             time=datetime.now(timezone.utc).isoformat())
    with (root/'evidence.jsonl').open('a') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    return row


def status(directory):
    root=Path(directory);session=json.loads((root/'session.json').read_text())
    state={s:dict(status='pending') for s in session['steps']};prefix=b''
    for line in (root/'evidence.jsonl').read_bytes().splitlines(keepends=True):
        row=json.loads(line)
        if row['previous_sha256']!=hashlib.sha256(prefix).hexdigest():raise ValueError('evidence ledger changed')
        prefix+=line
        path=Path(row['path']);intact=path.exists() and sha(path)==row['sha256']
        state[row['step']]=dict(status=('passed' if row['passed'] else 'failed') if intact else 'evidence_changed',**row)
    unchanged=context()==session['context']
    groups={'first_lab_round':['read_only_preflight','zero_left','zero_right','static_hold','joint_trajectory',
              'vr_clutch_left','vr_clutch_right','vr_release','vr_tracking_loss','vr_disconnect','vr_reconnect','vr_disable'],
            'calibrated_tracking':['tcp_pivot_left','tcp_pivot_right','tcp_orientation_left','tcp_orientation_right',
              'external_tcp_left','external_tcp_right','joint_trajectory','cartesian_trajectory'],
            'full_two_modes':list(STEPS)}
    milestones={name:unchanged and all(state[k]['status']=='passed' for k in keys) for name,keys in groups.items()}
    return dict(session_id=session['id'],steps=state,configuration_current=unchanged,
                complete=unchanged and all(r['status']=='passed' for r in state.values()),milestones=milestones)


def export_html(directory):
    root=Path(directory);report=status(root)
    summary='<p>配置仍匹配：'+str(report['configuration_current'])+'</p><p>'+html.escape(str(report['milestones']))+'</p>'
    rows=''.join('<tr><td>'+html.escape(step)+'</td><td>'+html.escape(row['status'])+'</td><td>'+html.escape(row.get('path',''))+'</td></tr>' for step,row in report['steps'].items())
    page='<!doctype html><meta charset="utf-8"><title>OpenArm 实验室验收</title><style>body{font:16px system-ui;margin:36px;max-width:1200px}td,th{border-bottom:1px solid #ccc;padding:12px;text-align:left;overflow-wrap:anywhere}table{width:100%}</style><h1>OpenArm 实验室验收</h1><p>只读报告；未测项目保持 pending。离线测试不会自动变成实机通过。</p><table><tr><th>项目</th><th>状态</th><th>证据文件</th></tr>'+rows+'</table>'
    out=root/'report.html';out.write_text(page+summary);return out
