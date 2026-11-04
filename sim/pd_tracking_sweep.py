#!/usr/bin/env python3
"""Offline PD tracking sweep: representative trajectory + OPC-style metrics.

Ported methodology (~/OPC/z1sim/tune_tracking.py): a fixed trajectory that
mimics VR operation — smooth phase, fast point-to-point, quick reversal,
hold — is driven through the full target chain (filter -> IK -> rate limits
-> command) into a torque-servo plant with measured torque caps, gravity
feedforward and the identified friction bands from vr_tracking_tuned.json
(coulomb with smooth stiction transition; CAN latency and backlash are NOT
modelled, so absolute numbers remain optimistic and candidates still need
on-arm tiers).

Metrics per candidate:
- lag_ms: cross-correlation delay of J2 actual vs reference (跟手性)
- rmse/max: TCP tracking error (mm)
- osc: RMS of first difference of the TCP error series (jitter energy)
- sat: fraction of physics steps with any axis above 95% torque cap
- servo_rmse_mrad: actual-vs-command joint error (servo layer visibility)

Score = lag_ms + 2*rmse_mm + 10*osc, rejecting failures and sat >= 5%.
Candidates stay inside validate_config commissioning bounds
(kp<=150, kd<=5, speed<=0.5 rad/s, accel<=1.0 rad/s^2).

Run: .venv/bin/python sim/pd_tracking_sweep.py
"""
import itertools
import json
import math
from datetime import datetime
from pathlib import Path

import mujoco
import numpy as np

from ir_openarm.bounded_compensation import BoundedCompensator
from ir_openarm.paths import config_dir, logs_dir
from ir_openarm.tracking_probe import SIDES, make_sim, packet, set_q

TUNED_KP = np.array([120., 120., 120., 120., 35., 35., 35.])
TUNED_KD = np.array([4.5, 4.5, 4., 4.5, 1.8, 1.8, 1.6])
DEFAULT_KP = np.array([24., 30., 24., 24., 7.8, 7.8, 6.5])
DEFAULT_KD = np.array([1.5, 1.8, 1.2, 1.5, .6, .6, .5])
KP_MAX, KD_MAX = 150., 5.
STICTION_SCALE = .01  # rad/s; smooth coulomb transition, matches comp envelope

# Joint-space trajectory around the VR home pose (rad). Dominant J2/J4,
# moderate J1/J6; phase boundaries are continuous and end at zero offset.
AMP_SMOOTH = np.array([.10, .15, 0, .15, 0, .05, 0])      # 3 s sinusoid
AMP_P2P = np.array([0, .20, 0, -.15, 0, 0, 0])            # 0.6 s out / 0.6 s back
AMP_REVERSAL = np.array([0, .04, 0, .04, 0, 0, 0])        # 0.6 s period
T_SMOOTH, T_P2P, T_REVERSAL, T_HOLD = 3., 1.2, 1.2, 1.
DURATION = T_SMOOTH + T_P2P + T_REVERSAL + T_HOLD


def offset(t):
    if t < T_SMOOTH:
        return AMP_SMOOTH * math.sin(2 * math.pi * t / T_SMOOTH)
    if t < T_SMOOTH + T_P2P:
        s = (t - T_SMOOTH) / (T_P2P / 2)
        h = 10 * s**3 - 15 * s**4 + 6 * s**5 if s < 1 else 10 * (s - 1)**3 - 15 * (s - 1)**4 + 6 * (s - 1)**5
        return AMP_P2P * (h if s < 1 else 1 - h)
    if t < T_SMOOTH + T_P2P + T_REVERSAL:
        return AMP_REVERSAL * math.sin(2 * math.pi * (t - T_SMOOTH - T_P2P) / .6)
    return np.zeros(7)


def friction_bands():
    profile = json.loads((config_dir() / 'vr_tracking_tuned.json').read_text())
    bands = profile['bands_nm']
    return {side: np.array(bands[side], dtype=float) for side in SIDES}


def run_config(kp, kd, speed, accel, compensate, bands, filter_tau=.06, hz=60):
    sim = make_sim()
    sim.config.update(kp=list(kp), kd=list(kd), control_hz=hz,
                      max_joint_speed_rad_s=speed, max_joint_accel_rad_s2=accel,
                      target_filter_tau_s=filter_tau, max_translation_m=.3,
                      joint_velocity_feedforward=True)
    kp_a, kd_a = np.asarray(kp), np.asarray(kd)
    comps = ({side: BoundedCompensator(np.maximum(bands[side], .3), [1.]*7,
                                       velocity_scale_rad_s=.005)
              for side in SIDES} if compensate else None)
    q0 = np.array([sim.arms[side]['command'] for side in SIDES])
    sim.accept(packet(sim, q0, q0, 0, -1 / hz), -1 / hz)
    scratch = mujoco.MjData(sim.model)
    dt = 1 / hz
    sim_dt = sim.model.opt.timestep
    steps_per_tick = int(round(dt / sim_dt))
    t_seq, act_seq, cmd_seq, tcp_act_seq, sats = [], [], [], [], []

    def physics_step():
        sim.gravity.qpos[:] = sim.data.qpos
        sim.gravity.qvel[:] = 0
        mujoco.mj_forward(sim.model, sim.gravity)
        saturated = False
        for side in SIDES:
            a = sim.arms[side]
            v = sim.data.qvel[a['dof']]
            torque = (kp_a * (a['command'] - sim.data.qpos[a['q']])
                      + kd_a * (a['velocity'] - v)
                      + sim.probe_scales[side] * sim.gravity.qfrc_bias[a['dof']]
                      - bands[side] * np.tanh(v / STICTION_SCALE))
            if comps is not None:
                torque = torque + comps[side].value
            lo, hi = sim.model.actuator_ctrlrange[a['act']].T
            saturated |= bool(np.any((torque < lo) | (torque > hi)))
            sim.data.ctrl[a['act']] = np.clip(torque, lo, hi)
        mujoco.mj_step(sim.model, sim.data)
        return saturated

    for n in range(int(DURATION * hz)):
        t = n * dt
        q = q0.copy()
        for i, side in enumerate(SIDES):
            sign = -1 if side == 'right' else 1
            q[i] += sign * offset(t)
        set_q(sim, q, scratch)
        sim.accept(packet(sim, q, q0, n + 1, t), t)
        sim.update(t, dt)
        if comps is not None:
            for side in SIDES:
                a = sim.arms[side]
                comps[side].step(a['command'] - sim.data.qpos[a['q']], a['velocity'], dt, 1.)
        for k in range(steps_per_tick):
            sats.append(bool(physics_step()))
            tk = t + (k + 1) * sim_dt
            t_seq.append(tk)
            act_seq.append(np.array([sim.data.qpos[sim.arms[s]['q']] for s in SIDES]))
            cmd_seq.append(np.array([sim.arms[s]['command'] for s in SIDES]))
            tcp_act_seq.append([sim.tcp(s)[0].copy() for s in SIDES])

    t_seq = np.array(t_seq)
    act = np.array(act_seq)          # (N_ms, 2, 7)
    cmd = np.array(cmd_seq)
    tcp_act = np.array(tcp_act_seq)  # (N_ms, 2, 3)
    ref = np.empty_like(act)
    tcp_ref = np.empty_like(tcp_act)
    for n, tk in enumerate(t_seq):
        q = q0.copy()
        for i, side in enumerate(SIDES):
            sign = -1 if side == 'right' else 1
            q[i] += sign * offset(tk)
        ref[n] = q
        set_q(sim, q, scratch)
        for i, s in enumerate(SIDES):
            tcp_ref[n, i] = sim.tcp(s, scratch)[0]
    err = np.linalg.norm(tcp_act - tcp_ref, axis=2)  # (N_ms, 2) m

    if not np.isfinite(err).all() or err.max() > .15:
        return dict(fail=True, rmse=999., max=999., lag_ms=999., osc=999., sat=1.,
                    servo_rmse_mrad=999.)

    moving = t_seq < T_SMOOTH + T_P2P + T_REVERSAL
    lag_ms = 0.
    for i in range(2):
        a = ref[moving, i, 1] - ref[moving, i, 1].mean()
        b = act[moving, i, 1] - act[moving, i, 1].mean()
        corr = np.correlate(b, a, mode='full')
        lag_ms = max(lag_ms, (int(np.argmax(corr)) - (len(a) - 1)) * sim_dt * 1000)

    rmse = float(np.sqrt(np.mean(err**2))) * 1000
    osc = float(np.sqrt(np.mean(np.diff(err, axis=0)**2))) * 1000
    sat = float(np.mean(sats))
    servo = float(np.sqrt(np.mean((act - cmd)**2))) * 1000
    return dict(fail=False, rmse=rmse, max=float(err.max()) * 1000,
                lag_ms=float(lag_ms), osc=osc, sat=sat, servo_rmse_mrad=servo)


def fmt(r):
    flag = ' FAIL' if r['fail'] else ''
    return (f"rmse={r['rmse']:6.1f}mm max={r['max']:6.1f}mm lag={r['lag_ms']:5.1f}ms "
            f"osc={r['osc']:5.2f} sat={r['sat']:.3f} servo={r['servo_rmse_mrad']:5.1f}mrad{flag}")


def score(r):
    return r['lag_ms'] + 2 * r['rmse'] + 10 * r['osc']


def main():
    out = logs_dir() / 'pd_sweep' / datetime.now().strftime('%Y%m%d_%H%M%S')
    out.mkdir(parents=True, exist_ok=False)
    bands = friction_bands()
    print(f'摩擦模型: 辨识 bands (J1~{bands["left"][0]:.2f} J4~{bands["left"][3]:.2f} Nm) '
          f'+ 重力前馈 + 实测力矩上限；不含 CAN 延迟/背隙')
    results = []

    anchors = [('default-now', DEFAULT_KP, DEFAULT_KD, .25, .5),
               ('tuned-1028', TUNED_KP, TUNED_KD, .35, .8)]
    for name, kp, kd, speed, accel in anchors:
        for comp in (False, True):
            r = run_config(kp, kd, speed, accel, comp, bands)
            r.update(name=f'{name}{" +comp" if comp else ""}', kp=kp.tolist(), kd=kd.tolist(),
                     speed=speed, accel=accel, comp=comp)
            results.append(r)
            print(f'[{r["name"]}] {fmt(r)}')

    print('=== 网格: kp×kd×速度×补偿 (accel=0.8) ===')
    for kp_s, kd_s, speed, comp in itertools.product(
            [.5, .75, 1., 1.25], [.5, 1., 2.], [.25, .35, .5], [False, True]):
        kp = np.minimum(TUNED_KP * kp_s, KP_MAX)
        kd = np.minimum(TUNED_KD * kd_s, KD_MAX)
        r = run_config(kp, kd, speed, .8, comp, bands)
        r.update(name=f'kp×{kp_s} kd×{kd_s} v={speed}{" +comp" if comp else ""}',
                 kp=kp.tolist(), kd=kd.tolist(), speed=speed, accel=.8, comp=comp)
        results.append(r)
        print(f"kp×{kp_s:<5}kd×{kd_s:<4}v={speed:<5}comp={int(comp)}  {fmt(r)}")

    ok = [r for r in results if not r['fail'] and r['sat'] < .05]
    ok.sort(key=score)
    print('\n=== 综合榜 (top 8, score=lag+2·rmse+10·osc) ===')
    for r in ok[:8]:
        print(f"  {r['name']:<26} score={score(r):6.1f}  {fmt(r)}")
    payload = dict(created=datetime.now().isoformat(), duration_s=DURATION,
                   trajectory=dict(smooth=AMP_SMOOTH.tolist(), p2p=AMP_P2P.tolist(),
                                   reversal=AMP_REVERSAL.tolist()),
                   plant=('torque servo: measured caps + gravity FF + identified friction bands '
                          '(coulomb, smooth stiction); no CAN latency/backlash'),
                   score='lag_ms + 2*rmse_mm + 10*osc; reject fail or sat>=5%',
                   results=results, top=ok[:8])
    (out / 'results.json').write_text(json.dumps(payload, ensure_ascii=False, indent=1))
    print(f'结果: {out}/results.json')


if __name__ == '__main__':
    main()
