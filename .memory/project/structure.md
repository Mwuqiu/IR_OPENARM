# IR_OpenArm 项目结构与约定（2026-11 重构后）

- 核心库 `src/ir_openarm/`（src 布局，pip install -e）；分层：bus（CAN 适配）→ joint_model/safety（纯计算）→ controller（状态机+安全链）→ identification/drag_session（会话，交互回调可注入）→ vr_*/commissioning（VR 桥/验收）→ cli/（入口）。
- 依赖方向铁律：cli/sim → 库；库不得反向依赖。sim/ 只剩场景构建与演示脚本。
- 所有路径经 `ir_openarm.paths`；环境变量：IR_OPENARM_HOME / IR_OPENARM_LOG_DIR / IR_OPENARM_MIRROR_PYTHON。
- 测试：`.venv/bin/python -m unittest discover -s tests -t .`（-t . 必须）；443 tests；既有失败 test_readonly_observer_never_owns_or_controls_backend。
- 本机代理变量损坏：pip/git 网络操作需 `env -u http_proxy -u https_proxy ...` 前缀或 curl --noproxy。
- 实机确认偏好：一次回车；会话交互全部回调注入（confirm/log/stop_watcher）。
- 旧仓库 ~/Documents/IR_OpenArm 为只读参考（12GB 旧日志在其中）。

## VR 代码精简（2026-11-04）
- 原生 Quest APK 输入链已删除（native_input/secure_native/quest_usb_relay/native/Unity 工程/neck 配置）：真机 32 会话 100% WebXR，2026-10-25 已弃用 APK。输入只有 WebXR 一条路。
- preview/execute 预览模式已删除（2026-10-26 文档宣布退役）；仿真交互只剩默认 teleop 与 continuous（pick-place 依赖 continuous）。
- heading_calibration/joint_trajectory/pick_place 在包内（src/ir_openarm/），库不再依赖 sim/。
- 测试共享输入驱动在 tests/vr_driver.py（Driver/frame）。
- 旧日志（12GB）在只读仓库 ~/Documents/IR_OpenArm/logs。

## 键盘遥操作（2026-11-04）
- `ir_openarm/keyboard_teleop.py`（库）+ `cli/keyboard_teleop.py`（入口 `ir-openarm-keyboard`，默认仿真，`--hardware` 真机）。按键→与 Quest 同格式位姿包（固定单位参考系），下游完全复用 VR 链路与真机整帧校验。
- 键位：左 QWE/ASD、右 UIO/JKL 镜像；Shift=同键旋转（准模式）；回车跟随、空格保持、1/2/3 步长、0 回准备、Esc 退出。说明 docs/键盘遥操作_20261104.md。
- 重新安装入口点：pip -e 因缺 setuptools/代理失败时用 `env -u http_proxy -u https_proxy uv pip install --python .venv/bin/python -e . --no-deps`。
- v0.2.0：键盘遥操作打包。包内 `data/sim/` 带 teleop 场景/网格/vr_config 副本（`scripts/sync_package_data.py` 同步，测试查漂移），wheel 装在仓库外即可跑键盘仿真；仓库内仍优先 `sim/`。
- 真机键盘流程：回车授权 → `0`（`ReadySequencer`：软限位外先 `probe_approach.start_recovery` 非阻塞回区，再自动 ready）→ 回车跟随 → 空格 → `9` 回零 → Esc。真机 HUD 经日志 `keyboard_hud` 事件由 `sim/hardware_mirror.py` 画在同步窗口左上角。
- 打包：`env -u http_proxy -u https_proxy uv build` → dist/（gitignore）。
