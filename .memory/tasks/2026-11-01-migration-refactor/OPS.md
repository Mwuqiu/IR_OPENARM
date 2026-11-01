# OPS 证据轨迹（append-only）

## 2026-11-01
- 13:xx 基线迁移：rsync 排除 logs/.venv/.venv-sim/downloads/__pycache__/.DS_Store/MUJOCO_LOG.TXT/vendor/dm-sdk/sim runtime 目录/Unity 构建目录。git init，基线 commit b41ef08 "Import snapshot from Documents/IR_OpenArm (pre-refactor baseline)"，368 files / 132M。
- 13:xx 结构重构派给 executor 6e29726b-5b2a-48a3-8939-a88a29fc9b95（gpt-5.6-terra:xhigh），任务规范含 12 条锁定设计决策与验收标准。
- 审查产物：
  - 结构/迁移审查（kimi-k3）：~/.pi/agent/sessions/--Users-wuqiu-IR_OpenArm--/subagent-artifacts/d3d1cabb-750f-40d8-b863-5cb322511ffa_critic_output.md
  - 正确性/安全审查（fable-5-1）：~/.pi/agent/sessions/--Users-wuqiu-IR_OpenArm--/subagent-artifacts/2882149b-7dfc-451b-9c14-f0eaa0a073f0_critic_output.md
  - 注：gpt-5.6-sol 两次 429（Retry-After ~70h，当日不可用），改派 fable-5-1 / kimi-k3。
- H1 经主代理代数复核确认：direction=-1 时完美跟踪报 2|t| 假误差、电机 m≈t 卡死漏检；offset≠0 时报 2·offset 假误差。当前未触发仅因 joint_calibration.json 不存在（恒等映射）。
- 13:xx executor 6e29726b（gpt-5.6-terra）429 失败（Retry-After ~70h；gpt 系当日配额耗尽，sol 同样）。改派 claude-sonnet-5-5:xhigh，run 9bcad2a3-49e1-4b88-806d-905c93be16e2，任务不变（补充：本机代理环境变量损坏，pip 需 env -u 绕过）。

## 2026-11-01 executor 9bcad2a3（claude-sonnet-5-5）结构重构开始
- 环境：.venv（python3.12.14）已建，numpy/pyserial/mujoco3.16/websockets/Pillow/pyyaml 装好（env -u 绕代理）。
- 基线全套测试（431 tests, 115s）4 项失败，均为迁移前既有：
  1. test_probe_grasp_lift：缺 scipy（sim/payload_grasp_path 依赖；旧 .venv-sim 有 scipy 1.18.1，requirements 未声明）。
  2. test_smoothness_plan：读 logs/friction_probe_ready_20261027/ready_plan.json（logs 未迁移，17KB，需做成 fixture）。
  3. test_teleop_offline.readonly_observer：断言 {'test':42}，但 hardware=True 的 status 恒带 'webxr' 键（测试陈旧）。
  4. test_wrist_views：单独跑通过，全套跑失败（GLContext 缺失）——库代码 import 时 os.environ.setdefault('MUJOCO_GL','disable')，先于渲染测试 import mujoco，顺序依赖。
- 发现：IdentificationSession 用 sim/openarm_v2_dual.xml + sim/assets(8MB)，所以 package data 必须含 dual.xml 与 assets，不止 left/right。
- 发现：根脚本对 sim 的传递闭包=17 个模块（tracking_probe/friction_probe/probe_approach/probe_validation/enabled_probe_start/smoothness_plan/clearance_parts/payload_grasp_path/pick_place/heading_calibration/joint_trajectory/vr_server/quest_webxr/native_input/secure_native/vr_core/real_cameras），CLI 进包后均需可从 ir_openarm 导入。
- 14:xx executor 9bcad2a3 运行 30min 超时，零落盘（全程分析）。教训：单个子代理 run 装不下整体重构，拆为阶段 A（src 布局+paths+数据文件）/B（sim 模块提升+断反向边+去交互化）/C（CLI 收编）/D（测试+文档）。已 resume 为 run 8dece759，限缩为仅 Stage A，验收标准明确。
- 14:xx resume 的 run 8dece759 环境残缺：shell 工具不可用（"Tool Bash not found"），未做任何修改。教训：resume 复活的会话可能丢工具；改用全新 executor run 710913e3（claude-sonnet-5-5:xhigh）执行 Stage A，任务首步要求自检 shell 可用性，失败即报。
- 14:xx Stage A 由主代理完成并提交：src 布局、pyproject、paths.py（7 处 parents[1] 全替换）、joint/gripper ranges 入 config/、MJCF 入包数据。验证：editable install 后 config/gravity(左右臂)/joint_model/paths 全部通过，无 sys.path hack。教训：executor agent 无 bash 工具（两次验证），实现类任务应派 codex-exec-writer 或由主代理执行。
- 14:xx Stage B 派给 codex-exec-writer 3c227868（Codex CLI 带写权限）：sim 模块提升、断反向边、mirror_process 参数化、sessions 去交互化、tests import 修复。验收含 import 无烟测试与 unittest 尾部输出。
- 15:xx codex-exec-writer 失败：codex CLI 不在 PATH（本机只有 claude CLI）。Stage B 改派 claude-code-writer fe0b781b，任务不变。
- 15:xx Stage B 由主代理完成（executor 无 bash、codex CLI 不存在、claude CLI 401，全部外部实现代理不可用）。
  完成：6 个 sim 模块提升进包（全部 importer 改 ir_openarm.*）；resolve_dual_ports→ports.py、GravityDragSession→drag_session.py（根脚本留 re-export）；commissioning 纯包内 import；mirror_process 解释器参数化（IR_OPENARM_MIRROR_PYTHON/sys.executable）；IdentificationSession/collect/AutoTuneProgram 回调注入化；teach_mirror→根目录；修复替换误伤（fingerlog、autotune lambda 递归）。
  关键发现：gravity.py/sim_bus.py 的 os.environ.setdefault('MUJOCO_GL','disable') 污染 spawn 子进程渲染（'disable' 非合法取值→gl_context 无 GLContext→AttributeError），是 test_wrist_views 在全量 discover 下失败的机制（旧仓库基线同样失败=既有 bug）。已删除，全量 433 测试仅余 1 个既有失败（readonly observer，旧仓库同样失败，observer 收到额外 webxr 键——未修复，超范围）。
  验收：imports OK；src/ 无 sys.path.insert；433 tests / 1 pre-existing failure。
- 21:xx Stage C 由主代理完成：29 个 ir-openarm-* entry points；4 组重复合并（check/zero/drag --dual、verify --id/--ids）；9 个 sim 库级模块再提升（tracking_probe 等）；测试 patch 目标全部改为新缝（ir_openarm.ports/drag_session/config_dir/logs_dir/_sim_dir）；vr_server Web 资产经 _asset() 解析。教训：批量 sed remap 两类误伤——字符串 patch 目标漏改、"import X as Y" 被二次包装；且测试通过 patch ROOT 属性间接重定向路径，重构时这类隐藏契约必须改为显式缝。全量 433 tests / 1 既有失败。
- 22:xx H1–H4 + 次级修复完成（主代理）：H1 坐标系统一（关节系，附 direction=-1/offset 回归测试）；H2 BaseException→estop→re-raise；H3 TIMEOUT 寄存器读写 + ir-openarm-watchdog CLI（台架验证前不得部署）；H4 enable 回滚/disable 全尝试；M2 上下文退出 best-effort 失能；M3 DM_CAN 实例化帧缓冲；M4 master/slave 不相交校验；L1 离线轴整帧拒绝；L3 整帧先校验后下发；L4 Approach 键校验。443 tests / 1 既有失败。注意：修复过程中自查发现一个我引入的 bug（to_fault 返回值误赋给 self.state），已修正并有测试覆盖。
- 22:xx Stage D 完成：README/AGENTS.md 重写（新结构/命令/约定），docs/迁移重构_20261101.md 新旧命令对照。最终全量 443 tests / 1 既有失败（readonly observer）。迁移重构任务收尾；遗留：readonly observer 既有 bug（webxr 键）、H3 看门狗台架验证、friction_probe 的 DEFAULT_VALIDATION 依赖旧 logs 数据（旧仓库 logs/friction_probe_start_20261028/）。
