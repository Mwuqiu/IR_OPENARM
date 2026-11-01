"""Reproduce tonight's static diagnostic; never operates hardware or edits raw logs."""
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ir_openarm.identification import ROOT
from ir_openarm.identification_fit import static_point

out = ROOT/'logs/review_20261022'
out.mkdir(exist_ok=True)
base = json.loads((ROOT/'config/identification.json').read_text())
# Conservative trial, deliberately smaller changes than unconstrained least squares.
scales = [.84, .82, .8, .78, .8, .8, .8]
trial = dict(base, gravity_scales=scales)
trial_path = ROOT/'config/identification_trial_20261022.json'
trial_path.write_text(json.dumps(trial,ensure_ascii=False,indent=2)+'\n')
(out/'baseline_config.json').write_text(json.dumps(base,indent=2)+'\n')
audit, runs = [], []
for path in sorted((ROOT/'logs/identification').rglob('*.jsonl')):
    rows=[json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    if not rows or rows[0].get('kind')!='meta':
        continue
    meta=rows[0]
    if meta.get('config') != base:
        continue  # do not silently mix future trial runs
    rec=[r for r in rows if r.get('phase')=='record']
    end=rows[-1]
    duration=rec[-1]['t_s']-rec[0]['t_s'] if rec else 0
    usable=bool(rec) and duration >= base['record_s']-2/base['requested_hz']
    entry={'path':str(path), 'record_samples':len(rec),'record_span_s':duration,
           'original_complete':end.get('complete',False),'error':end.get('error'),
           'disable_errors':end.get('disable_errors',[]),'diagnostic_segment_only':usable and not end.get('complete',False),
           'used_for_diagnostic':usable}
    audit.append(entry)
    if usable:
        runs.append({'path':str(path),'meta':meta,'samples':rec})
# Evidence must describe the same physical configuration.
for run in runs[1:]:
    for key in ('files','joint_mapping','load_note','side'):
        if run['meta'][key] != runs[0]['meta'][key]:
            raise ValueError(f'incompatible {key}')
terminal=[]
for path in sorted((ROOT/'logs/terminal').glob('20261022_*.log')):
    text=path.read_text()
    terminal.append({'path':str(path),'command':next((s[9:] for s in text.splitlines() if s.startswith('Command: ')),None),
                     'exit':next((s for s in text.splitlines() if s.startswith('Exit code: ')),None),
                     'stops':[s for s in text.splitlines() if s.startswith('停止：')]})
report={'audit':audit,'terminal_audit':terminal,'source':'reconstructed PD+FF command, not independent measured torque',
        'validation':'no held-out validation; five pose segments include three runs with later termination problems',
        'trial_scales':scales,'hardware_tested':False,'joints':{}}
lines=['# 2026-10-22 全晚实机数据复核与下一轮试验参数', '',
       f'完整检查 {len(audit)} 次采集和 {len(terminal)} 份终端日志；{len(runs)} 段完整记录用于诊断。原始日志不修改，失败数据不伪装为完整成功。', '',
       '使用每个记录段的稳定样本中位数，每个姿态等权。三段所在运行在记录之后异常结束，只纳入诊断，不改变正式 fit 的成功检查。没有独立验证姿态，估计力矩来源为原控制器 PD+前馈，不能证明真实动力学参数。', '',
       '|轴|原比例|试验比例|原残差 RMS Nm|试验预测残差 RMS Nm|', '|---|---:|---:|---:|---:|']
for i in range(1,8):
    pts=[static_point(r,i,'command_estimate_nm') for r in runs]
    p=np.array([v for v in pts if v is not None]);g=p[:,0];y=p[:,1]
    fitted=float(g@y/(g@g))
    loo=[]
    for k in range(len(g)):
        mask=np.arange(len(g))!=k
        s=float(g[mask]@y[mask]/(g[mask]@g[mask]))
        loo.append(float(y[k]-s*g[k]))
    rms=lambda a:float(np.sqrt(np.mean(np.square(a))))
    before=rms(y-.8*g);after=rms(y-scales[i-1]*g)
    report['joints'][str(i)]={'poses':len(p),'gravity_range_nm':[float(min(g)),float(max(g))],
        'scale_only_fit':fitted,'leave_one_pose_out_rmse_nm':rms(loo),
        'baseline_residual_rmse_nm':before,'trial_predicted_residual_rmse_nm':after}
    lines.append(f'|J{i}|0.80|{scales[i-1]:.2f}|{before:.4f}|{after:.4f}|')
lines += ['', 'J1/J2 略加补偿，J4 小幅降低；弱激励腕轴不改。没有充分的动态激励数据，因此不改 Kp/Kd、不增加积分项、不标定摩擦。上述预测基于旧数据重放，不是试验配置实机表现。逐轴比例在原配置的同一渐入曲线内生效。', '',
          '原 config/identification.json 保留；试验参数单独存于 config/identification_trial_20261022.json，不与旧批次续采混用。', '',
          '下一步只做一次受承托保护的新 hold，选先前能稳住、远离限位的姿态。记录时无外力接触，结束先承托再回车；故障仍可能失能。比较误差、额外PD力矩与速度，不稳定停止。通过后再补两个独立验证姿态，然后才做低速双向摩擦和动态PD。', '',
          '## 采集审计', '']
lines += [f'- {a["path"]}：{a["record_samples"]} 个记录帧；原完成标志 {a["original_complete"]}；诊断使用 {a["used_for_diagnostic"]}；错误 {a["error"] or a["disable_errors"]}' for a in audit]
(out/'analysis.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
(out/'report.md').write_text('\n'.join(lines)+'\n')
print(out/'report.md')
for i in ('1','2','4'):
    print(i,report['joints'][i])
