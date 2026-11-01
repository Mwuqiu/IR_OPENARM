"""Three latest-frame FFmpeg capture workers; no robot IO or control-thread decoding."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import threading
import time

NAMES=('left_wrist','chest','right_wrist')


def validate(config,allow_synthetic=False):
    if set(config.get('cameras',{}))!=set(NAMES):raise ValueError('need explicit chest/left_wrist/right_wrist camera identities')
    w,h=config.get('width',640),config.get('height',480);fps=config.get('fps',20)
    if type(w) is not int or type(h) is not int or not 160<=w<=1280 or not 120<=h<=720 or not 1<=fps<=30:
        raise ValueError('camera resolution/fps outside capture bounds')
    seen=set()
    for row in config['cameras'].values():
        kind=row.get('kind');source=row.get('source')
        if kind not in ('v4l2','avfoundation','rtsp','testsrc') or not isinstance(source,str) or not source:
            raise ValueError('invalid source')
        if kind=='testsrc' and not allow_synthetic:raise ValueError('synthetic sources are forbidden for hardware video')
        if kind=='rtsp' and not source.startswith(('rtsp://','rtsps://')):raise ValueError('RTSP URL required')
        identity=(kind,source)
        if identity in seen:raise ValueError('each camera must have a distinct configured source')
        seen.add(identity)
    return config


def command(config,row):
    exe=shutil.which('ffmpeg')
    if not exe:raise RuntimeError('ffmpeg is not installed')
    kind,source=row['kind'],row['source'];fps=config.get('fps',20)
    args=[exe,'-nostdin','-hide_banner','-loglevel','error']
    if kind=='v4l2':args+=['-f','v4l2','-framerate',str(fps),'-i',source]
    elif kind=='avfoundation':args+=['-f','avfoundation','-framerate',str(fps),'-i',source]
    elif kind=='rtsp':args+=['-rtsp_transport','tcp','-fflags','nobuffer','-i',source]
    else:args+=['-re','-f','lavfi','-i',f"testsrc2=size={config.get('width',640)}x{config.get('height',480)}:rate={fps}"]
    args+=['-an','-vf',f"scale={config.get('width',640)}:{config.get('height',480)},fps={fps}",
           '-threads','1','-q:v','5','-f','image2pipe','-vcodec','mjpeg','pipe:1']
    return args


class Capture:
    def __init__(self,args):
        self.lock=threading.Lock();self.jpeg=None;self.received=None;self.count=0;self.error='';self.closed=False
        self.process=subprocess.Popen(args,stdout=subprocess.PIPE,stderr=subprocess.PIPE,bufsize=0)
        self.reader=threading.Thread(target=self.read,daemon=True);self.reader.start()
        self.errors=threading.Thread(target=self.read_error,daemon=True);self.errors.start()

    def read_error(self):
        while not self.closed:
            data=self.process.stderr.read(1024)
            if not data:break
            # Decoder errors can contain camera credentials. Expose only a
            # generic flag; never return raw argv/stderr to the browser/log.
            with self.lock:self.error='capture process reported an error'

    def read(self):
        buf=bytearray()
        while not self.closed:
            data=self.process.stdout.read(65536)
            if not data:break
            buf.extend(data)
            if len(buf)>4*1024*1024:
                with self.lock:self.error='oversize/invalid JPEG stream'
                break
            while True:
                start=buf.find(b'\xff\xd8');end=buf.find(b'\xff\xd9',max(0,start+2))
                if start<0 or end<0:break
                jpeg=bytes(buf[start:end+2]);del buf[:end+2]
                with self.lock:self.jpeg=jpeg;self.received=time.monotonic();self.count+=1
        if not self.closed:
            with self.lock:self.error='capture stopped'

    def snapshot(self):
        with self.lock:return self.jpeg,self.received,self.count,self.error

    def close(self):
        self.closed=True
        if self.process.poll() is None:
            self.process.terminate()
            try:self.process.wait(timeout=1)
            except subprocess.TimeoutExpired:self.process.kill();self.process.wait(timeout=1)
        self.reader.join(timeout=1);self.errors.join(timeout=1)
        self.process.stdout.close();self.process.stderr.close()


class RealCameras:
    def __init__(self,config,allow_synthetic=False):
        self.config=validate(config,allow_synthetic);self.workers={};self.started=time.monotonic()
        try:
            for name,row in config['cameras'].items():self.workers[name]=Capture(command(config,row))
        except BaseException:
            self.close();raise
        self.synthetic=any(row['kind']=='testsrc' for row in config['cameras'].values())

    def publish(self,bridge):
        now=time.monotonic();health={};frames={};stamps={}
        for name,worker in self.workers.items():
            jpeg,t,count,error=worker.snapshot();age=None if t is None else now-t
            fresh=t is not None and age<=.5 and not error
            health[name]=dict(fresh=fresh,age_ms=None if age is None else age*1000,frames=count,error=error)
            if fresh:frames[name]=jpeg;stamps[name]=t
        with bridge.lock:
            bridge.camera_frames=frames;bridge.camera_timestamps=stamps
            bridge.frame_jpeg=frames.get('chest');bridge.camera_timestamp=stamps.get('chest')
        return dict(backend='synthetic' if self.synthetic else 'real',configured=True,
                    ready=len(frames)==3,cameras=health,timestamp_semantics='host_received; sensor/network delay not measured')

    def close(self):
        for worker in self.workers.values():worker.close()
