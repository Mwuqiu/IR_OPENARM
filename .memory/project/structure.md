# IR_OpenArm 项目结构与约定（2026-11 重构后）

- 核心库 `src/ir_openarm/`（src 布局，pip install -e）；分层：bus（CAN 适配）→ joint_model/safety（纯计算）→ controller（状态机+安全链）→ identification/drag_session（会话，交互回调可注入）→ vr_*/commissioning（VR 桥/验收）→ cli/（入口）。
- 依赖方向铁律：cli/sim → 库；库不得反向依赖。sim/ 只剩场景构建与演示脚本。
- 所有路径经 `ir_openarm.paths`；环境变量：IR_OPENARM_HOME / IR_OPENARM_LOG_DIR / IR_OPENARM_MIRROR_PYTHON。
- 测试：`.venv/bin/python -m unittest discover -s tests -t .`（-t . 必须）；443 tests；既有失败 test_readonly_observer_never_owns_or_controls_backend。
- 本机代理变量损坏：pip/git 网络操作需 `env -u http_proxy -u https_proxy ...` 前缀或 curl --noproxy。
- 实机确认偏好：一次回车；会话交互全部回调注入（confirm/log/stop_watcher）。
- 被动关节由控制配置 `passive_joints` 声明；当前双臂 J6 不使能，输出惰性零力矩帧并跳过其状态/位置门槛。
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

## VR 逻辑审视（2026-11-14，参考 OPC Z1 会话；报告原文曾在 /private/tmp/opc_vr_lessons.md）
- 真机 VR 日志审计（~/Documents/IR_OpenArm/logs/vr_real，10/28–29）：控制实际 ~56 Hz，读 14 电机占 ~10.8 ms/周期；
  “不可达”暂停主因左 J7（~15°）到限 + 旧加权 6D DLS。已改为位置优先 IK、仅位置残差暂停、姿态受限显式提示（3192eef）；
  回放复现日志暂停率（21.9% vs 22.5%）为验证手段。真正位置不可达仍保持（10/26 设计约束）。
- 未改、待真机 A/B 的两条：(1) 输入/控制拍频：20% 周期 0 包、7% 两包，IK 差分速度前馈会放大；候选=时间戳重采样（加延迟）。
  (2) MIT 目标零阶保持锯齿 kp·|v|·dt p95≈0.75 Nm@56Hz；候选=半周期前引或提高写入频率。
- 升降（DM4310 ID1，独立 USB-CAN，`vr_real --lift`）：不自锁，失能即以 ~20°/s（电机角）下滑；上升命令实测 ~-50°/s、~0.47 Nm；
  电机角 ±12.5 rad 回绕。按键松开→限力矩减速→位置保持 + 学习的重力前馈；故障=全体失能（升降随之下滑）。下降方向未实测。
- tests/*.cjs（浏览器）已纳入 unittest（test_browser_scripts.py）；改 vr.js 必跑。

## 示教路径的正确终态（用户 2026-11-18 确认）
- 抓取后的正确状态是**重力补偿（gravity）且保持使能**，不是位置保持。下一次直接走到这里：`rack_side_sync_20261118.json`（schema 2 sync，`end_mode: gravity`）。
- 出发前先张开夹爪并等到位，再动手臂；路径文件的夹爪序列在示教闭合点前一直为张开。

## 2026-11-22 J6 机械限位改造（进行中）
- 操作者已调整 J6 机械结构：J6 靠机械限位承力，电机不再驱动。要求所有控制程序不使能 J6（`passive_joints` 配置，子任务改造中）。
- USB 位置再次变化（Hub 换口）：左臂 3-1.3.4、右臂 3-1.3.2、升降 3-1.3.3；`dual_arm_ports.json`/`vr_lift.json` 已按电机应答更新。
- 升降方向修正：实测负电机速度=上升，`up_sign` 由 1 改为 -1（11-15 的 1 是错的，此前靠脚本交换面键掩盖）；`lift_run.py`/`lift_via_vr.py` 已取消交换。证据：logs/lift_keyboard/20261118_*.jsonl（down 请求带载慢速≈上升；up 请求≈570°/s 下降）。
- 钉钉(DingTalk)独占监听 127.0.0.1:8451，本机连 vr_real 必须用 https://192.168.110.226:8451（LAN IP），否则 404——很可能是 11-18 lift_run.py 反复中断的原因。
- 夹爪标定已重绑新 USB 位置：config/vr_grippers_20261122.json（2026-11-22）。
- 2026-11-22 22:5x 重力拖动中记录的姿态（logs/identification/drag_dual_20261122_224234_730880.jsonl）：
  left  J1 -28.9° J2 -14.5° J3 3.9° J4 78.4° J5 -15.0° J6 -18.4° J7 0.4°
  right J1 28.4° J2 11.6° J3 -0.8° J4 70.9° J5 12.9° J6 19.8° J7 4.1°
- Quest USB 调试一直“无法授权/unauthorized”：根因是 Meta VR Developer Hub 自带 adb server 占着 5037，头显授权弹窗不出或授权不落盘。修复：退出 MQDH（`osascript -e 'quit app "Meta VR Developer Hub"'`）→ `"/Applications/Meta VR Developer Hub.app/Contents/Resources/bin/adb" kill-server` → `start-server` → `devices` 应显示 `device`。只 kill-server 不退 MQDH 无效（它会立刻重拉）。
- Quest 走 USB 遥操作（不依赖 Wi-Fi）：`vr_real` 用 `adb reverse` 映射 8451/8460，Quest 浏览器打开 `http://127.0.0.1:8460/?input=1`（127.0.0.1 是安全上下文，免证书）。`sim/quest_webxr.py` 只在 DevTools 不通（浏览器未运行）时发 VIEW intent，且 30 s 内最多一次；浏览器在跑就复用已有标签页。重复发 intent 会让浏览器卡在启动画面（2026-11-24 事故）。DevTools 在浏览器未运行时抛 `http.client.RemoteDisconnected`，不是 URLError，必须一并捕获。
