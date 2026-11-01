"""Mirror CLI output to a per-run file without changing stdin or confirmations."""
from datetime import datetime
from pathlib import Path
import shlex
import sys
import threading
import traceback


class _Tee:
    def __init__(self, stream, log, lock):
        self.stream, self.log, self.lock = stream, log, lock

    def write(self, text):
        with self.lock:
            self.log.write(text)
            self.log.flush()
            return self.stream.write(text)

    def flush(self):
        with self.lock:
            self.log.flush()
            self.stream.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


def run_logged(main):
    root = Path(__file__).resolve().parents[1]
    directory = root / 'logs' / 'terminal'
    directory.mkdir(parents=True, exist_ok=True)
    now = datetime.now().astimezone()
    name = Path(sys.argv[0]).stem
    path = directory / f'{now:%Y%m%d_%H%M%S_%f}_{name}.log'
    # Open before calling main: a logging setup failure must precede hardware access.
    with path.open('x', encoding='utf-8', buffering=1) as log:
        log.write(f'Start: {now.isoformat()}\nCWD: {Path.cwd()}\n')
        log.write(f'Command: {shlex.join([sys.executable] + sys.argv)}\n')
        stdout, stderr = sys.stdout, sys.stderr
        lock = threading.RLock()
        code = 1
        try:
            sys.stdout = _Tee(stdout, log, lock)
            sys.stderr = _Tee(stderr, log, lock)
            print(f'终端日志：{path}', file=sys.stderr, flush=True)
            result = main()
            code = result if result is not None else 0
            return result
        except SystemExit as exc:
            code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
            if isinstance(exc.code, str):
                print(exc.code, file=sys.stderr)
            raise
        except KeyboardInterrupt:
            code = 130
            print('KeyboardInterrupt', file=sys.stderr)
            return code
        except BaseException:
            traceback.print_exc()
            return 1
        finally:
            sys.stdout, sys.stderr = stdout, stderr
            log.write(f'\nEnd: {datetime.now().astimezone().isoformat()}\nExit code: {code}\n')
