#!/bin/sh
set -eu
TASK_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
RUN_DIR="$TASK_DIR/../logs/vr_pick_place/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RUN_DIR"
exec "$TASK_DIR/run_vr.sh" --config "$TASK_DIR/vr_pick_place_config.json" --port 8444 \
  --record-input "$RUN_DIR/input.jsonl" --diagnostics "$RUN_DIR/diagnostics.jsonl" "$@"
