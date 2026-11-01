"""Capture-only camera acceptance; never enables or connects robot buses."""
import json
from pathlib import Path
import threading
import time


def check(path,synthetic,seconds,observed,out):
    from ..real_cameras import RealCameras,NAMES
    if not 3<=seconds<=60:raise ValueError('camera test duration must be 3–60 seconds')
    if synthetic and path:raise ValueError('choose real config or synthetic test')
    if not synthetic and path is None:raise ValueError('real camera configuration is required')
    from .evidence import context,sha
    provenance=dict(context=context(),camera_config_sha256=sha(path) if path else None)
    config=(dict(width=640,height=480,fps=20,cameras={n:dict(kind='testsrc',source=n) for n in NAMES})
            if synthetic else json.loads(Path(path).read_text()))
    class Bridge:
        lock=threading.Lock()
    bridge=Bridge();out=Path(out);out.mkdir(parents=True,exist_ok=False)
    with (out/'samples.jsonl').open('x') as log:
        cameras=RealCameras(config,allow_synthetic=synthetic)
        try:
            deadline=time.monotonic()+10
            while time.monotonic()<deadline:
                status=cameras.publish(bridge)
                if status['ready']:break
                time.sleep(.05)
            if not status['ready']:
                return dict(backend='synthetic' if synthetic else 'hardware',acceptance_step='real_cameras',passed=False,
                            reason='three cameras did not become ready',status=status,**provenance)
            start=time.monotonic();counts={n:status['cameras'][n]['frames'] for n in NAMES};all_fresh=True
            while time.monotonic()-start<seconds:
                status=cameras.publish(bridge);all_fresh &= status['ready']
                log.write(json.dumps(dict(elapsed_s=time.monotonic()-start,**status))+'\n');log.flush()
                time.sleep(.05)
            elapsed=time.monotonic()-start
            rates={n:(status['cameras'][n]['frames']-counts[n])/elapsed for n in NAMES}
            for n,jpeg in bridge.camera_frames.items():(out/(n+'.jpg')).write_bytes(jpeg)
            from PIL import Image,ImageDraw
            montage=Image.new('RGB',(640*3,520),'#17212e');draw=ImageDraw.Draw(montage)
            for i,n in enumerate(NAMES):
                if (out/(n+'.jpg')).exists():montage.paste(Image.open(out/(n+'.jpg')).resize((640,480)),(640*i,40))
                draw.text((640*i+15,12),('SYNTHETIC TEST' if synthetic else 'PHYSICAL CAMERA')+' / '+n,fill='white')
            montage.save(out/'three_cameras.jpg')
            return dict(backend='synthetic' if synthetic else 'hardware',acceptance_step='real_cameras',
                        passed=bool(all_fresh and min(rates.values())>=10 and observed and not synthetic),
                        capture_pipeline_passed=bool(all_fresh and min(rates.values())>=10),
                        roles_and_motion_witnessed=observed,**provenance,fps=rates,seconds=elapsed,
                        note='Host receipt freshness only. Verify physical role, motion, orientation and glass-to-glass latency on site.')
        finally:cameras.close()
