# IR_OpenArm 安装说明（Linux）

OpenArm 双臂控制代码。本包可以：用键盘在 MuJoCo 仿真里控制双臂；接上真机后，用同样的按键控制真实双臂。

## 1. 安装（约 2 分钟）

需要 Python ≥ 3.10。Ubuntu 22.04/24.04 自带的 python3 可以直接用。

```bash
unzip IR_OpenArm_*.zip && cd IR_OpenArm
sudo apt install python3-venv fonts-noto-cjk     # venv 和中文字体（面板上的中文需要）
bash scripts/install_linux.sh                    # 建 .venv 并装依赖，默认走清华镜像
```

- 不想用镜像：`bash scripts/install_linux.sh --no-mirror`
- 指定 Python：`PYTHON=python3.12 bash scripts/install_linux.sh`
- 也可以手动装：`python3 -m venv .venv && .venv/bin/pip install -e ".[sim,dev]"`

脚本最后会自检。打印出“仿真模型加载成功”就说明装好了。

## 2. 先在仿真里试

```bash
.venv/bin/python -m ir_openarm.cli.keyboard_teleop               # 从准备姿态开始，按回车即可跟随
.venv/bin/python -m ir_openarm.cli.keyboard_teleop --from-zero   # 从零位开始，演练真机上电流程
.venv/bin/python -m ir_openarm.cli.keyboard_teleop --no-viewer   # 没有显示器 / ssh 远程：只看状态行
```

**按键要打在启动程序的那个终端里**，不是仿真窗口里。仿真窗口左上角有完整的键位图，还会提示终端当前是否在前台。

```
 左手 → 左臂                    右手 → 右臂
   Q 下   W 前   E 上             U 下   I 前   O 上
   A 左   S 后   D 右             J 左   K 后   L 右
 按住 Shift：同一个键变成旋转（前倾/后仰/左倾/右倾/左转/右转）
 回车 开始跟随   空格 立即保持   1/2/3 步长   0 回准备姿态   9 回零位   Esc 退出
```

## 3. 接真机

1. **串口权限**：`sudo usermod -aG dialout $USER`，然后重新登录。
2. **核对左右臂串口**：`config/dual_arm_ports.json` 里的 USB 位置是在 macOS 上记录的，Linux 下的格式不同（例如 `1-1.3:1.0`），必须重新核对。两个 USB-CAN 适配器的序列号相同，只能靠 USB 口的位置区分左右。
   ```bash
   .venv/bin/python -m serial.tools.list_ports -v   # 记下左、右臂各自的 location
   ```
   把左右臂的 `location` 改成这里显示的值。之后插拔或换 USB 口，都要重新核对一次。
3. **启动并操作**（上电时双臂在零位、失能）：
   ```bash
   .venv/bin/ir-openarm-keyboard --hardware
   ```
   托稳双臂按**回车** → 在当前位置渐入保持 → 按 **0**（关节在软限位外时先自动慢速回区，再去准备姿态）→ 显示“已到准备姿态”后按**回车**开始控制 → 结束时按**空格** → **9** 回零位 → **Esc** 失能退出。

会同时打开一个只读的同步窗口：灰色是真机实测姿态，青色是已下发的目标，左上角是同一张键盘操作面板。

## 4. 常见问题

| 现象 | 处理 |
|---|---|
| 解压后 `docs/` 里的中文文件名乱码 | 改用 `python3 -m zipfile -e IR_OpenArm_*.zip .` 解压（不影响运行，只影响文档文件名） |
| 窗口里的中文是方框 | `sudo apt install fonts-noto-cjk` |
| 打不开仿真窗口（ssh、无显示器） | 加 `--no-viewer`；或者在有桌面的机器上运行 |
| 窗口黑屏 / OpenGL 报错 | 先试 `MUJOCO_GL=glfw`；虚拟机或远程桌面需要支持 OpenGL |
| 按键没反应 | 先点一下终端窗口；切换到英文输入法；关闭 Caps Lock |
| `Permission denied: ~/dev/ttyACM0` | 没加 dialout 组，或者加了还没重新登录 |
| `USB身份匹配到0个设备` | 按第 3 节重新核对 `config/dual_arm_ports.json` |

详细说明见 `docs/键盘遥操作_20261104.md`。
