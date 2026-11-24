"""Optional, one-way log viewer. Rendering never runs in the CAN loop."""
import os
import subprocess
import sys
from pathlib import Path

from .paths import repo_root


def model_metadata(sim, grippers=None):
    # Both the command pose and feedback TCP are expressed in the MuJoCo
    # model's world frame. The mirror loads this exact model path, so no
    # controller/headset-frame conversion belongs in the renderer.
    return dict(model_path=str(sim.model_path.resolve()), world_frame='model',
        tcp_frames={s:{'position_m':a['tcp_offset'].tolist(),
                       'rotation':a['tcp_rotation'].tolist(),
                       'calibrated':a['tcp_calibrated']} for s,a in sim.arms.items()},
        gripper_calibration=grippers)


def start_mirror(backend, root, log_path, stack, disabled=False):
    backend.event('mirror_model',**model_metadata(backend.sim,backend.config.get('grippers')))
    if disabled:return None
    try:
        mirror=MirrorProcess(root,log_path)
        stack.callback(mirror.close)
        print('已启动只读同步窗口：灰色模型=真机反馈，青色骨架/RGB轴=已下发目标。',flush=True)
        return mirror
    except OSError as exc:
        print(f'同步窗口启动失败：{exc}；控制流程仍保留本地确认。',flush=True)
        return None


class MirrorProcess:
    """只读同步窗口子进程。

    interpreter: 渲染进程解释器，默认 $IR_OPENARM_MIRROR_PYTHON 或 sys.executable
    （macOS 上需要 viewer 时可显式传 mjpython 路径）。
    root: 仓库根（含 sim/hardware_mirror.py）；默认经 paths.repo_root() 探测。
    """
    def __init__(self, root, log_path, interpreter=None):
        root = Path(root) if root else repo_root()
        if root is None:
            raise RuntimeError('repo root unavailable; pass root explicitly')
        log_path=Path(log_path)
        interpreter = interpreter or os.environ.get('IR_OPENARM_MIRROR_PYTHON') or sys.executable
        self.output_path=log_path.with_suffix('.mirror.log')
        self.output=self.output_path.open('x')
        try:
            self.process=subprocess.Popen([interpreter,
                str(root/'sim/hardware_mirror.py'),'--log',str(log_path)],
                cwd=root,stdin=subprocess.DEVNULL,stdout=self.output,stderr=subprocess.STDOUT)
        except BaseException:
            self.output.close()
            raise
        self.reported_exit=False

    def check(self):
        code=self.process.poll()
        if code is not None and not self.reported_exit:
            self.reported_exit=True
            print(f'同步显示窗口已退出（{code}）；控制流程继续。窗口日志：{self.output_path}',flush=True)

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill();self.process.wait(timeout=2)
        self.output.close()
