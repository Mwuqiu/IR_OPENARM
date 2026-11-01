#!/usr/bin/env python3
"""Exercise three-camera worker against live physics, without a viewer/device."""
import argparse
import io
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw
from camera_worker import CameraWorker
from ir_openarm.control_clock import PhysicsClock
from ir_openarm.vr_core import DualArmVR


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seconds', type=float, default=5.)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    sim = DualArmVR(task='teleop')
    worker = CameraWorker(sim.model_path)
    try:
        # Wait for first render without counting interpreter/model startup as fps.
        deadline = time.monotonic()+30
        first = None
        while first is None and time.monotonic() < deadline:
            worker.submit(sim, time.monotonic())
            first = worker.poll()
            if worker.error: raise RuntimeError(worker.error)
            time.sleep(.02)
        if first is None: raise RuntimeError('camera worker startup timeout')
        clock = PhysicsClock(sim.model.opt.timestep)
        start = last = time.monotonic()
        next_submit = start
        periods, render_ms, ages = [], [], []
        output = first
        while time.monotonic()-start < args.seconds:
            now = time.monotonic()
            elapsed = now-last
            periods.append(elapsed*1000)
            last = now
            sim.step(clock.advance(elapsed))
            if now >= next_submit:
                worker.submit(sim, now);next_submit += 1/30
                if next_submit < now: next_submit = now+1/30
            rendered = worker.poll()
            if worker.error: raise RuntimeError(worker.error)
            if rendered:
                output = rendered
                render_ms.append(rendered['render_ms'])
                ages.append((time.monotonic()-rendered['snapshot_time'])*1000)
            time.sleep(max(0, 1/60-(time.monotonic()-now)))
        for name, frame in output['frames'].items():
            (args.out/(name+'.jpg')).write_bytes(frame)
        montage = Image.new('RGB', (1920, 510), '#11202b')
        draw = ImageDraw.Draw(montage)
        for i, name in enumerate(('left_wrist', 'chest', 'right_wrist')):
            montage.paste(Image.open(io.BytesIO(output['frames'][name])), (640*i, 30))
            draw.text((640*i+12, 9), name.upper()+' / SIMULATION', fill='white')
        montage.save(args.out/'three_cameras.jpg')
        def stats(values):
            return None if not values else {'p50': float(np.percentile(values, 50)),
                'p95': float(np.percentile(values, 95)), 'max': float(max(values))}
        report = {'simulation_only': True, 'seconds': time.monotonic()-start,
            'rendered_sets': len(ages), 'received_sets_per_second': len(ages)/(time.monotonic()-start),
            'control_period_ms': stats(periods[1:]), 'render_ms': stats(render_ms),
            'snapshot_to_host_ms': stats(ages), 'clock': clock.status(),
            'note': 'Host-side offscreen rendering only; no network/Quest decoding/display latency measured.'}
        (args.out/'report.json').write_text(json.dumps(report, indent=2)+'\n')
        print(json.dumps(report, indent=2))
    finally:
        worker.close()


if __name__ == '__main__':
    main()
