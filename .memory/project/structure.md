# IR_OpenArm 项目结构与约定（2026-11 重构后）

- 核心库 `src/ir_openarm/`（src 布局，pip install -e）；分层：bus（CAN 适配）→ joint_model/safety（纯计算）→ controller（状态机+安全链）→ identification/drag_session（会话，交互回调可注入）→ vr_*/commissioning（VR 桥/验收）→ cli/（入口）。
- 依赖方向铁律：cli/sim → 库；库不得反向依赖。sim/ 只剩场景构建与演示脚本。
- 所有路径经 `ir_openarm.paths`；环境变量：IR_OPENARM_HOME / IR_OPENARM_LOG_DIR / IR_OPENARM_MIRROR_PYTHON。
- 测试：`.venv/bin/python -m unittest discover -s tests -t .`（-t . 必须）；443 tests；既有失败 test_readonly_observer_never_owns_or_controls_backend。
- 本机代理变量损坏：pip/git 网络操作需 `env -u http_proxy -u https_proxy ...` 前缀或 curl --noproxy。
- 实机确认偏好：一次回车；会话交互全部回调注入（confirm/log/stop_watcher）。
- 旧仓库 ~/Documents/IR_OpenArm 为只读参考（12GB 旧日志在其中）。
