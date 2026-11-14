#!/bin/sh
# Real-robot VR bridge (local Enter + 3 s countdown before enabling).
set -eu
SIM_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
ROOT="$SIM_DIR/.."
# The read-only mirror window needs mjpython on macOS.
if [ -z "${IR_OPENARM_MIRROR_PYTHON:-}" ] && [ -x "$ROOT/.venv/bin/mjpython" ]; then
    export IR_OPENARM_MIRROR_PYTHON="$ROOT/.venv/bin/mjpython"
fi
exec "$ROOT/.venv/bin/python" -m ir_openarm.cli.vr_real "$@"
