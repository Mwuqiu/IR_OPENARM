#!/bin/sh
# Simulation-only VR teleop. When a Quest is attached over authorized USB
# debugging, the server port is reversed so the headset can open
# https://127.0.0.1:8443 without Wi-Fi.
set -eu
SIM_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
ROOT="$SIM_DIR/.."
PY="$ROOT/.venv-sim/bin/mjpython"
[ -x "$PY" ] || PY="$ROOT/.venv/bin/mjpython"
PORT=8443
prev=
for a in "$@"; do [ "$prev" = --port ] && PORT=$a; prev=$a; done
ADB=$(command -v adb || true)
for n in VR Quest; do
  [ -n "$ADB" ] && break
  c="/Applications/Meta $n Developer Hub.app/Contents/Resources/bin/adb"
  [ -x "$c" ] && ADB=$c
done
if [ -n "$ADB" ] && "$ADB" get-state >/dev/null 2>&1 && "$ADB" reverse "tcp:$PORT" "tcp:$PORT" >/dev/null 2>&1; then
  echo "Quest USB 已连接：在 Quest 浏览器打开 https://127.0.0.1:$PORT （首次需确认证书）。"
else
  echo "未检测到已授权的 Quest USB 调试，只能走 Wi-Fi 地址。"
fi
exec "$PY" "$SIM_DIR/vr_dual.py" "$@"
