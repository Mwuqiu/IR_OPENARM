# 实机调试协作

- 用户要求终端输出和采集数据自动留档，不再让用户复制粘贴输出。
- 所有实机 CLI（`ir-openarm-*`）通过 `ir_openarm.terminal_log.run_logged` 自动保存 stdout/stderr、命令、时间和退出状态至 `logs/terminal/`（路径经 `ir_openarm.paths.logs_dir()` 解析）。新增实机入口：在 `src/ir_openarm/cli/` 建模块、写 `cli_main()`（参考 `_common.entry`），并在 `pyproject.toml [project.scripts]` 注册。
- `identify_arm`（`ir-openarm-identify`）hold/sweep 的逐帧数据保存在 `logs/identification/`，或用户显式指定的 `--out` 路径；终端日志记录该路径。
- 用户说“好了”“运行完了”时，主动读取最新相关终端日志和采集文件，核对时间、命令、完整性及失能结果，再分析。不要仅凭存在日志就认定采集成功。
- 读取日志不需要再次确认；保留实机操作的本地确认。不要为了获取日志而自动运行使能、运动或设零命令。
- 自动留档覆盖脚本 Python 标准输出和标准错误；不代表能读取任意外部终端历史，也不记录 stdin 中的操作确认输入。

- 用户确认交互偏好：以后调试确认用一次回车，不要求输入特定口令。采集流程（`IdentificationSession`/`collect`）的确认、提示、停止监听均为**可注入回调**（`confirm`/`log`/`stop_watcher`），CLI 传 stdin 实现；新增调试流程沿用此偏好。ROS/无头调用方必须传自己的回调，不能依赖 stdin。

- 仿真保留两个独立任务：默认 `teleop` 为无桌子/物体的双臂联调空场景，从零位平滑进入VR准备姿态；`pick-place` 保留桌子、方块、篮子和取放逻辑。切换任务，不删除桌面任务资产。
- `sim/run_vr.sh` 仍只控制仿真。用户于2026-10-24明确授权接入真机桥，独立入口为 `sim/run_vr_real.sh` / `ir-openarm-vr-real`；实机控制仍须本地一次回车、3秒倒计时。网页模式/失能仅控制该入口拥有的双CAN，不控制另一个独立补偿进程。夹爪ID8默认不使能；用户已授权实现失能示教与VR扳机控制，仅显式传入经左右分别示教、USB身份匹配的 `--grippers` 文件后纳入本入口使能和统一失能。

## 结构约定（2026-11 重构后）

- 核心库在 `src/ir_openarm/`（src 布局，pip install -e）。**库不得依赖 `sim/` 或 `cli/`**；sim/cli 可以依赖库。
- 所有配置/日志/数据路径经 `ir_openarm.paths`（`config_dir`/`logs_dir`/`mjcf_model`/`sim_dir`/`repo_root`）；禁止再写 `Path(__file__).parents[...]` 定位资源。
- 环境变量：`IR_OPENARM_HOME`（配置/模型覆盖）、`IR_OPENARM_LOG_DIR`、`IR_OPENARM_MIRROR_PYTHON`。
- 测试：`.venv/bin/python -m unittest discover -s tests -t .`（`-t .` 必须，部分测试以 `tests.` 包形式互相引用）。
- 本机 pip 需绕过损坏的代理变量：`env -u http_proxy -u https_proxy .venv/bin/pip ...`。
- 电机控制核心（bus/controller/safety/identification/drag_session）修改必须配套单元测试；曾发生的问题类别：坐标系不一致（H1）、异常逃逸保持使能（H2）、无主机外看门狗（H3）、部分使能无回滚（H4）、环境污染（MUJOCO_GL）。
