# EPISTEMIC：当前理解模型

## 代码质量判断
核心包骨架健康（无环 DAG、纯计算安全层、保守限位交集）。风险集中在：潜伏的正确性 bug（H1）、进程边界外的安全真空（H2/H3）、以及安装/部署时的路径断裂（7 处 parents[1]）。

## 已确认的问题（证据见 OPS 两份审查产物）
- H1 tracking-error 坐标系错位（safety.py vs controller.py:118/identification.py:181）——标定文件一旦存在即触发，误报+漏报双向。**下次上真机前必须修。**
- H2 execute_trajectory 只捕 SafetyError，串口异常逃逸时电机保持使能。
- H3 无电机侧看门狗（DM TIMEOUT 寄存器 RID 9 从未配置）——无缆移动场景升级为必须。
- H4 enable/disable 中途失败无回滚。
- M2 bus.__exit__ 不失能电机；M3 DM_CAN.send_data_frame 类属性共享；M4 config 不校验 master/slave 不相交；L1–L5 次级。
- 结构：库→sim 反向边 3 条、commissioning→根脚本、IdentificationSession 内嵌 input()（ROS2 阻塞项）、GravityModel 静默降级。

## H1–H4 修复设计规范（阶段 3 用）
- H1：check_feedback 统一关节坐标系——调用方直接传关节目标（controller/identification 手里本来就是关节量），safety 内 motor_to_joint(actual) 与关节目标比。加 direction=-1、offset≠0 测试：完美跟踪无 fault、卡死有 fault。
- H2：execute_trajectory 主循环 try/except BaseException → estop → re-raise（含 KeyboardInterrupt）。command_joint 改 validate-all-then-send（对齐 identification.command_frame，同时修 L3）。
- H3：bus 增加 configure_watchdog/verify_watchdog（读写 DM TIMEOUT 寄存器，先读 DM_CAN.py 确认写参接口与单位），preflight/verify_model_limits 断言已配置；CLI 暴露。真机验证留待上机。
- H4：enable 中途异常→反向回滚已使能轴→置 DISABLED→re-raise；disable 收集异常继续全部失能，最后 re-raise 首个错误。
- M2：bus 跟踪 enabled 集合，__exit__ best-effort 失能残留。
- M3：send_data_frame 改实例属性。M4：config.py 校验 master_id 集合与 id 集合不相交。
- L1：command_joint 对离线目标轴 fail-fast；L4：Approach 校验 start/target 键一致；L5：移除无效 MUJOCO_GL='disable'。

## 待裁决/未验证
- GravityModel 静默降级：迁移后需在依赖重力补偿的会话入口加启动断言。
- H3 的 TIMEOUT 寄存器单位/语义需从 DM_CAN.py 或达妙文档确认。
- ROS2 包装层（ir_openarm_ros）未开工，依赖本次去交互化结果。
