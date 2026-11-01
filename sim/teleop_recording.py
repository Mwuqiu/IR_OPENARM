"""Canonical input recording, beginning at a released VR handoff only."""
import json
from pathlib import Path


class InputRecorder:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.path.open('x')
        self.origin = None

    def capture(self, sim, packets, now):
        if self.origin is None:
            preview = sim.config.get('interaction_mode') in ('preview_execute', 'continuous')
            if sim.mode not in (('hold', 'preview', 'vr') if preview else ('vr',)) or sim.startup is not None or any(a['engaged'] for a in sim.arms.values()):
                return
            if not packets:
                return
            if sim.session is not None:
                raise ValueError('recording must begin before the first VR input session')
            self.origin = min(now, *(t for _, t in packets))
            config = dict(sim.config)
            config['model'] = str(sim.model_path.resolve())
            self.file.write(json.dumps({'kind': 'meta', 'schema': 1, 'simulation_only': True,
                'config': config, 'initial_qpos': sim.data.qpos.tolist(),
                'initial_qvel': sim.data.qvel.tolist(), 'initial_physics_s': float(sim.data.time),
                'initial_mode': sim.mode,
                'initial_preview_targets': ({s: [p.tolist(), r.tolist()] for s, (p, r) in sim.preview_targets.items()} if preview else None),
                'initial_heading': ({'basis': sim.fixed_basis.tolist(), 'key': list(sim.heading_calibration.key)}
                    if sim.heading_calibration is not None and sim.fixed_basis is not None else None)})+'\n')
        for packet, received in packets:
            self.file.write(json.dumps({'receive_s': max(0., received-self.origin), 'packet': packet},
                                       allow_nan=False)+'\n')
        self.file.flush()

    def close(self):
        self.file.close()
