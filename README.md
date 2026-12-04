# IR_OpenArm

OpenArm 双臂（达妙 DM 电机，USB-CAN）控制工作区：核心库 + 命令行工具 + MuJoCo 仿真/VR 遥操作。

## 安装

```bash
cd /Users/wuqiu/IR_OpenArm
python3.12 -m venv .venv
env -u http_proxy -u https_proxy uv pip install --python .venv/bin/python -e ".[sim,dev]"   # 本机代理变量损坏，需绕过
```

核心库只依赖 numpy + pyserial；`sim` extra（mujoco + Pillow）用于仿真、重力模型和窗口内面板，`vr`/`commissioning`/`dev` 按需。

## 结构

```
src/ir_openarm/        # 可安装核心包（纯 Python，不依赖 ROS）
  bus.py               # CAN 总线适配（反馈新鲜度追踪、量程校验、看门狗）
  controller.py        # 整臂生命周期：状态机 + 安全链（所有整臂控制必经此层）
  safety.py            # 纯计算安全判定（限位/跳变/跟踪误差/反馈超时）
  joint_model.py       # 电机角↔关节角换算与保守限位交集
  gravity.py           # 重力补偿前馈（MuJoCo 模型，包内 data/mjcf/）
  identification.py    # 有界采集会话（交互回调可注入，ROS/自动化可复用）
  drag_session.py      # 重力拖动会话
  commissioning/       # 实验室验收（证据留档、计量）
  cli/                 # 全部命令行入口（ir-openarm-*）
  paths.py             # 统一资源定位（见下）
sim/                   # MuJoCo 场景构建、WebXR、演示脚本
config/                # 本机配置（robot.json、串口别名、标定）
tests/                 # 450+ 个单元/集成测试
docs/                  # 调试与验收文档
```

资源定位（`ir_openarm.paths`）：配置 `$IR_OPENARM_HOME` → 仓库 `./config` → `~/.config/ir_openarm`；日志 `$IR_OPENARM_LOG_DIR` → 仓库 `./logs`。Jetson/部署环境设 `IR_OPENARM_HOME` 即可。

## 常用命令

**实机日常操作见 [`docs/实机操作手册.md`](docs/实机操作手册.md)**（`scan` / `arm` / `lift` / 录制回放 / 全力矩 / USB 适配器角色 / 故障对照）。

```bash
scan                             # 只读联通检查（三路适配器 + 升降）
arm                              # 双臂会话，J6 被动
arm replay | arm j6              # 预载最新录制；j6 = J6 使能
arm replay strong                # 全力矩回放（夹爪 7 Nm）
lift | lift hold                 # 键盘调升降 / 保持高度
```

所有实机入口经 `run_logged` 自动留档到 `logs/terminal/`。

```bash
ir-openarm-check                 # 单臂只读检查（ID 1–8，不使能）
ir-openarm-check --dual          # 双臂只读检查（按 USB 身份识别左右）
ir-openarm-zero                  # 单臂设零（需机械零位 + 人工确认）
ir-openarm-zero --dual           # 双臂设零
ir-openarm-drag                  # 单臂重力拖动（Kp=0，重力+阻尼）
ir-openarm-drag --dual           # 双臂拖动
ir-openarm-identify inspect      # 辨识预检（只读）
ir-openarm-identify hold         # 有界保持采集（人工确认 + 3s 倒计时）
ir-openarm-verify --id N --port P    # 单轴验证
ir-openarm-verify --ids 1 2 3 --port P # 多轴验证
ir-openarm-watchdog --port P     # 读取电机侧通信超时（看门狗）
ir-openarm-lab doctor --out DIR  # 实验室验收·依赖检查
```

`--dual` 变体之外，原独立命令也保留为 `ir-openarm-check-motors`/`ir-openarm-check-dual` 等。完整列表见 `pyproject.toml [project.scripts]`。

仿真/VR 入口不变：`sim/run_vr.sh`（仿真）、`sim/run_vr_real.sh`（真机桥，需本地确认）。

## 键盘双臂遥操作

用键盘代替 VR：左手 QWE/ASD 控制左臂，右手 UIO/JKL 控制右臂，按住 Shift 变旋转。仿真和真机共用同一张窗口内操作面板。

```bash
.venv/bin/mjpython -m ir_openarm.cli.keyboard_teleop --from-zero   # 仿真，演练上电流程
IR_OPENARM_MIRROR_PYTHON=.venv/bin/mjpython ir-openarm-keyboard --hardware   # 真机
```

真机流程：回车授权 → `0` 回准备姿态（关节在软限位外时先自动慢速回区）→ 回车跟随 → 键盘操作 → 空格 → `9` 回零位 → Esc 失能。详见 [docs/键盘遥操作_20261104.md](docs/键盘遥操作_20261104.md)。

打包：`env -u http_proxy -u https_proxy uv build`（wheel 含仿真场景，装好即可在仓库外跑键盘仿真）。改了 `sim/vr_config.json` 或场景后先运行 `scripts/sync_package_data.py`。

## 测试

```bash
.venv/bin/python -m unittest discover -s tests -t .
```

全部测试应通过（无已知失败）。

## 安全注意

- 失能后负载可能使关节位置改变；使能/拖动前必须承托。
- 电机侧看门狗（`ir-openarm-watchdog --set`）首次部署前必须在台架验证拔线自动失能。
- 未经标定（`joint_calibration.json` 不存在）时关节角=电机角；标定文件一经写入，左右臂限位/方向即刻生效，先只读核对再运动。
