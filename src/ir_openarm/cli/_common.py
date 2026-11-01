"""CLI 公共层：共享参数、总线上下文与日志入口包装。"""
from contextlib import contextmanager

from ..bus import OpenArmBus
from ..terminal_log import run_logged


def entry(main):
    """console_scripts 入口：统一经 run_logged 留档。"""
    raise SystemExit(run_logged(main))


@contextmanager
def dual_buses(ports, timeout=0.08, retries=2):
    """双臂总线上下文：{'left': OpenArmBus, 'right': OpenArmBus}，退出时统一关闭。"""
    from contextlib import ExitStack
    with ExitStack() as stack:
        buses = {side: stack.enter_context(OpenArmBus(ports[side]['device'], timeout=timeout, retries=retries))
                 for side in ('left', 'right')}
        yield buses
