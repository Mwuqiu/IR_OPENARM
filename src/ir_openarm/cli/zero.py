"""电机设零：默认单臂八轴；--dual 双臂。"""
import sys

from ..terminal_log import run_logged


def main():
    argv = sys.argv[1:]
    if '--dual' in argv:
        argv.remove('--dual')
        sys.argv = [sys.argv[0], *argv]
        from . import set_dual_zero as impl
    else:
        from . import set_zero as impl
    return impl.main()


def cli_main():
    raise SystemExit(run_logged(main))


if __name__ == '__main__':
    cli_main()
