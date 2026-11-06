#!usr/bin/env bash
# IR_OpenArm 一键安装（Linux；macOS 也可用）。在解压后的项目根目录运行：
#     bash scripts/install_linux.sh             # 默认用清华 PyPI 镜像
#     bash scripts/install_linux.sh --no-mirror # 用 pip 自己的源配置
#     PYTHON=python3.12 bash scripts/install_linux.sh
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PYTHON:-python3}
MIRROR=(-i https://pypi.tuna.tsinghua.edu.cn/simple)
[[ "${1:-}" == "--no-mirror" ]] && MIRROR=()

echo "== 1/4 检查 Python =="
if ! command -v "$PY" >/dev/null; then
    echo "找不到 $PY。Ubuntu：sudo apt install python3 python3-venv" >&2; exit 1
fi
"$PY" - <<'EOF'
import sys
if sys.version_info < (3, 10):
    sys.exit(f'需要 Python >= 3.10，当前 {sys.version.split()[0]}；可用 PYTHON=python3.12 指定')
print('Python', sys.version.split()[0])
EOF

echo "== 2/4 创建虚拟环境 .venv =="
if [[ ! -x .venv/bin/python ]]; then
    "$PY" -m venv .venv || { echo "创建失败。Ubuntu/Debian：sudo apt install python3-venv" >&2; exit 1; }
fi

echo "== 3/4 安装依赖（numpy、pyserial、mujoco、Pillow、scipy）=="
.venv/bin/python -m pip install -q --upgrade pip "${MIRROR[@]}"
.venv/bin/python -m pip install -q -e ".[sim,dev]" "${MIRROR[@]}"

echo "== 4/4 自检 =="
.venv/bin/python - <<'EOF'
from ir_openarm.keyboard_teleop import make_keyboard_sim
from ir_openarm.fonts import find_cjk_font
sim = make_keyboard_sim(from_zero=True)
print('仿真模型加载成功：', sim.model_path.name)
font = find_cjk_font()
print('中文字体：', font or '未找到（窗口内面板会显示方框）')
EOF

if [[ "$(uname)" == "Linux" ]]; then
    if ! (command -v fc-list >/dev/null && fc-list :lang=zh | grep -q .); then
        echo "提示：没有中文字体，窗口内操作面板会显示方框。安装：sudo apt install fonts-noto-cjk"
    fi
    if ! id -nG | grep -qw dialout; then
        echo "提示：接真机需要串口权限：sudo usermod -aG dialout \$USER，然后重新登录"
    fi
fi

cat <<'EOF'

安装完成。常用命令（在项目根目录）：
  仿真（带窗口）        .venv/bin/python -m ir_openarm.cli.keyboard_teleop
  仿真，从零位演练      .venv/bin/python -m ir_openarm.cli.keyboard_teleop --from-zero
  无显示器 / 仅状态行   .venv/bin/python -m ir_openarm.cli.keyboard_teleop --no-viewer
  真机                  .venv/bin/ir-openarm-keyboard --hardware
  跑测试                .venv/bin/python -m unittest discover -s tests -t .
说明见 安装说明_Linux.md 和 docs/键盘遥操作_20261104.md
EOF
