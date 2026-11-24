#!/bin/sh
# Simulation-only VR teleop. When a Quest is attached over authorized USB
# debugging, the server port is reversed so the headset can open
# http://127.0.0.1:8452 (plain HTTP on loopback is a WebXR secure context)
# without Wi-Fi or a certificate.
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
HTTP_PORT=$((PORT + 9))
URL="http://127.0.0.1:$HTTP_PORT/"
if [ -n "$ADB" ] && "$ADB" get-state >/dev/null 2>&1 && "$ADB" reverse "tcp:$HTTP_PORT" "tcp:$HTTP_PORT" >/dev/null 2>&1; then
  echo "Quest USB 已连接：Quest 浏览器将自动打开本地页 ${URL}（无证书、无网址输入）。"
  # One VIEW intent after the server is up; repeating it restarts the browser.
  (sleep 4; "$ADB" shell am start -a android.intent.action.VIEW -d "$URL" >/dev/null 2>&1) &
else
  echo "未检测到已授权的 Quest USB 调试，只能走 Wi-Fi 地址。"
fi
exec "$PY" "$SIM_DIR/vr_dual.py" "$@"
