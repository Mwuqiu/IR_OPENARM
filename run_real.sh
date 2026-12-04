#!/bin/sh
# Real-robot session from the frozen commit, while the main tree is being edited.
# Code + web pages come from this worktree; config, routes and logs stay in ~/IR_OpenArm.
set -eu
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
MAIN=/Users/wuqiu/IR_OpenArm
export PYTHONPATH="$HERE/src"
export IR_OPENARM_HOME="$MAIN/config"
export IR_OPENARM_LOG_DIR="$MAIN/logs"
export IR_OPENARM_MIRROR_PYTHON="$MAIN/.venv/bin/mjpython"
cd "$MAIN"
exec "$MAIN/.venv/bin/python" -m ir_openarm.cli.vr_real "$@"
