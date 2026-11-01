#!/bin/sh
set -eu
PREVIEW_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
RUN_DIR="$PREVIEW_DIR/../logs/vr_preview/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RUN_DIR"
exec "$PREVIEW_DIR/run_vr.sh" --config "$PREVIEW_DIR/vr_preview_config.json" --port 8444 \
  --record-input "$RUN_DIR/input.jsonl" --diagnostics "$RUN_DIR/diagnostics.jsonl" "$@"
