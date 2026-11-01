"""轴验证：--id 单轴（verify_axis）；--ids 多轴（verify_axes）。"""
import sys

from ..terminal_log import run_logged


def main():
    argv = sys.argv[1:]
    if '--ids' in argv:
        from . import verify_axes as impl
    else:
        from . import verify_axis as impl
    return impl.main()


def cli_main():
    raise SystemExit(run_logged(main))


if __name__ == '__main__':
    cli_main()
