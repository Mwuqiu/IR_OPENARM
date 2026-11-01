#!/bin/sh
set -eu
CONTINUOUS_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
RUN_DIR="$CONTINUOUS_DIR/../logs/vr_continuous/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RUN_DIR"
exec "$CONTINUOUS_DIR/run_vr.sh" --config "$CONTINUOUS_DIR/vr_continuous_config.json" --port 8444 \
  --record-input "$RUN_DIR/input.jsonl" --diagnostics "$RUN_DIR/diagnostics.jsonl" "$@"
