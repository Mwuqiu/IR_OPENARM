#!/bin/sh
set -eu
PROJECT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")/quest-client" && pwd)
: "${UNITY_EDITOR:?Set UNITY_EDITOR to the Unity 2022.3 executable with Android Build Support}"
exec "$UNITY_EDITOR" -batchmode -quit -projectPath "$PROJECT_DIR" -buildTarget Android -executeMethod BuildQuest.Build -logFile "$PROJECT_DIR/build.log"
