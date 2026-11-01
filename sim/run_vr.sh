#!/bin/sh
set -eu
SIM_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
exec "$SIM_DIR/../.venv-sim/bin/mjpython" "$SIM_DIR/vr_dual.py" "$@"
