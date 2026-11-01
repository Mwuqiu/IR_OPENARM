# IR_OpenArm

## 双臂只读检查（2026-10-24）

```bash
.venv-sim/bin/python check_dual_motors.py
```

按USB位置识别左右适配器，读取两侧各8台电机及量程，不使能、不发送运动指令，自动保存终端和JSON结果。接线配置、状态与退出码说明见 [双臂只读电机检查](docs/双臂只读电机检查.md)。

## 实机重力补偿与摩擦采集（2026-10-22）

入口 `identify_arm.py`，使用 `.venv-sim/bin/python`。
先阅读 [实机辨识操作计划](docs/实机重力与摩擦辨识操作计划.md)，执行只读 `inspect`，
再逐个姿态进行有确认的保持/低速采集。离线拟合结果不会自动应用到机器人。

## 完整双臂 VR 仿真（2026-10-22）

已固定使用 `sim/openarm_v2_dual.xml`，支持 Quest 3S 浏览器遥操作：

```bash
./sim/run_vr.sh
```

使用独立 Python3.12 `.venv-sim` 环境；头显访问终端打印的 HTTPS 地址。
包含双臂七轴 IK、握把相对控制、夹爪、PD + 重力补偿物理仿真和头显实时画面。
详见 [VR 使用说明](sim/VR使用说明.md)。

OpenArm 的底层电机调试工作目录。目前提供八电机只读监测、八电机设零和 8 号电机慢速往返示例。所有电机命令与状态解码都使用项目内复制的达妙 [官方 `DM_CAN.py`](ir_openarm/vendor/damiao/DM_CAN.py)；项目适配层只负责配置、串口生命周期和确认反馈是本次请求的新数据。官方文件及许可、版本信息见 [UPSTREAM.md](ir_openarm/vendor/damiao/UPSTREAM.md)。运行不依赖 `Downloads` 目录。

## 准备

```bash
cd /Users/wuqiu/Documents/IR_OpenArm
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python check_motors.py --list-ports
```

此前本机的适配器是 `/dev/cu.usbmodem00000000050C1`；设备重连后端口名可能变化，以 `--list-ports` 当前结果为准。运行前停止其他占用同一串口的程序。当前设备配置位于 [config/robot.json](config/robot.json)：ID 1–7 的型号来自本地参考代码，8 号 `DM4310`、ESC ID `0x08` 和 Master ID `0x18` 来自 [OpenArm_WS 的编号记录](/Users/wuqiu/Downloads/OpenArm_WS/README.md)。硬件清单、关节映射与控制架构见 [docs/architecture.md](docs/architecture.md)。

## 只读查询 ID 1–8

```bash
.venv/bin/python check_motors.py --port /dev/cu.usbmodem00000000050C1
```

默认持续轮询，`Ctrl+C` 停止。用 `--once` 只查一轮，`--json` 输出逐轮 JSON。状态超时显示 `--`，不会显示旧角度。此程序仅调用官方库的参数读取与 `refresh_motor_status`，不会使能电机。

## 同一轮设置八个零位

将八个关节摆到各自目标机械零位并扶稳后运行：

```bash
.venv/bin/python set_zero.py --port /dev/cu.usbmodem00000000050C1
```

程序先检查 ID 1–8 均在线且明确失能；输入 `ZERO ALL` 后再次复核，然后使用官方库的 `set_zero_position` 逐台发送一次设零命令，最后逐台回读。八台都接近 0° 且保持失能才报告成功。CAN 命令无法原子化；中途失败时可能部分电机已设零，应先只读检查再决定是否重试。

## 仅移动 8 号电机

8 号按项目记录默认使用 `DM4310`：

```bash
.venv/bin/python move_motor8.py --port /dev/cu.usbmodem00000000050C1
```

程序确认 8 号接近零位、失能、Master ID 为 `0x18`、实际量程与配置型号一致且为 MIT 模式后，要求输入 `RUN 8`。随后仅对 8 号调用官方库的 `enable`、`controlMIT` 和 `disable`，以默认最大 3°/秒的平滑轨迹走到 30° 再回到 5°。运行中检查新反馈；结束或异常时尝试失能并确认。其他电机不会收到使能、运动或失能命令。失能后负载可能使关节位置改变。如铭牌与项目记录不符，先核对并修正配置；`--motor-type` 可临时覆盖。

## 调试输出自动留档

根目录实机调试脚本保持原命令用法，终端输出与报错自动同步保存至 `logs/terminal/`，每次运行使用独立时间戳文件，并记录命令、开始/结束时间和退出状态。无需手动添加 `tee`。日志路径在启动时显示；操作确认仍在当前终端输入。

`identify_arm.py hold/sweep` 另存逐帧数据至 `logs/identification/`（或指定的 `--out`）。运行结束后告诉助手“好了”，助手直接读取本地日志分析。未正常结束的进程可能没有结束标记，不能据此认定机械臂已失能。脚本启动前的 shell 错误、任意第三方程序输出和此前未留档的终端历史不在此范围内。

## 验证与当前限制

```bash
.venv/bin/python -m unittest discover -s tests -v
```

集成测试通过模拟 USB-CAN 串口验证了官方库的八电机查询、无新反馈时显示超时、全体设零前检查、以及运动程序只向 8 号发送控制。当前 USB-CAN 设备未出现在串口列表中，因此官方库迁移后的版本**尚未完成真实硬件回归**。重连设备后，先执行只读查询并核对八台的角度、Master ID 和状态，再运行写入或运动程序。
