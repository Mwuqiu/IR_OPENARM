"""电机只读检查：默认单臂；--dual 双臂（按 USB 身份识别左右）。"""
import sys

from ..terminal_log import run_logged


def main():
    argv = sys.argv[1:]
    if '--dual' in argv:
        argv.remove('--dual')
        sys.argv = [sys.argv[0], *argv]
        from . import check_dual_motors as impl
    else:
        from . import check_motors as impl
    return impl.main()


def cli_main():
    raise SystemExit(run_logged(main))


if __name__ == '__main__':
    cli_main()
