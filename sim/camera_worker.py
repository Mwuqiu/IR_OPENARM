"""Latest-state rendering in a separate process with its own model/MjData."""
import io
import multiprocessing as mp
import queue
import time


def _latest_put(channel, value):
    try:
        channel.put_nowait(value)
        return True
    except queue.Full:
        try:
            channel.get_nowait()
        except queue.Empty:
            return False
        try:
            channel.put_nowait(value)
            return True
        except queue.Full:
            return False


def _render(model_path, incoming, outgoing, stop, width, height):
    try:
        import mujoco
        import numpy as np
        from PIL import Image
        from cameras import CAMERAS
        model = mujoco.MjModel.from_xml_path(model_path)
        data = mujoco.MjData(model)
        options = mujoco.MjvOption()
        options.sitegroup[:] = 0
        with mujoco.Renderer(model, height=height, width=width) as renderer:
            while not stop.is_set():
                try:
                    state = incoming.get(timeout=.1)
                except queue.Empty:
                    continue
                started = time.monotonic()
                data.qpos[:] = np.asarray(state['qpos'])
                data.qvel[:] = np.asarray(state['qvel'])
                data.time = state['physics_s']
                mujoco.mj_forward(model, data)
                frames = {}
                for name in state.get('camera_names', CAMERAS):
                    renderer.update_scene(data, camera=name, scene_option=options)
                    buf = io.BytesIO()
                    Image.fromarray(renderer.render()).save(buf, format='JPEG', quality=80)
                    frames[name] = buf.getvalue()
                _latest_put(outgoing, {'frames': frames, 'snapshot_time': state['snapshot_time'],
                    'render_ms': (time.monotonic()-started)*1000, 'physics_s': data.time})
    except BaseException as exc:
        _latest_put(outgoing, {'error': f'{type(exc).__name__}: {exc}'})


class CameraWorker:
    def __init__(self, model_path, width=640, height=480):
        ctx = mp.get_context('spawn')
        self.incoming, self.outgoing = ctx.Queue(1), ctx.Queue(1)
        self.stop = ctx.Event()
        self.process = ctx.Process(target=_render, args=(str(model_path), self.incoming,
            self.outgoing, self.stop, width, height), daemon=True)
        self.process.start()
        self.error = None
        self.submitted = self.dropped = 0

    def submit(self, sim, now, camera_names=None):
        from cameras import CAMERAS
        names=tuple(CAMERAS if camera_names is None else camera_names)
        if not names or any(name not in CAMERAS for name in names):
            raise ValueError('unknown or empty camera selection')
        self.submitted += 1
        ok = _latest_put(self.incoming, {'qpos': sim.data.qpos.copy(), 'qvel': sim.data.qvel.copy(),
            'physics_s': float(sim.data.time), 'snapshot_time': now,'camera_names':names})
        self.dropped += not ok

    def poll(self):
        try:
            result = self.outgoing.get_nowait()
        except queue.Empty:
            if not self.process.is_alive():
                self.error = self.error or 'renderer exited'
            return None
        if 'error' in result:
            self.error = result['error']
            return None
        return result

    def close(self):
        self.stop.set()
        self.process.join(timeout=3)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout=2)
        for channel in (self.incoming, self.outgoing):
            channel.cancel_join_thread()
            channel.close()
