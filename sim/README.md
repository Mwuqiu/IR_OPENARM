# 仿真（MuJoCo）

## 当前统一入口：完整双臂 + Quest 3S

使用 `openarm_v2_dual.xml`；配置固定在 `vr_config.json`。
2026-10-23 已加入桌面方块入篮任务：双指接触辅助夹持、物理释放落下、成功判定及 A/X 重置，详见下方 VR 教程。
Python 3.12 / MuJoCo 3.16.0，环境 `.venv-sim`。运行：

```bash
cd /Users/wuqiu/Documents/IR_OpenArm
./sim/run_vr.sh
```

头显连接、按键、验收与限制见 [VR 双臂仿真教程](VR使用说明.md)。
所有网格已放入 `sim/assets/openarm_v2/`，此入口不依赖 Downloads。
下方为早期单臂无头物理实验的说明，不是当前 VR 环境的安装方式。

在真实硬件就绪前，用 MuJoCo 验证上层控制链（joint_model / safety / 重力补偿 / 轨迹跟踪）。
物理引擎无头运行，不需要图形窗口。

## 环境

本机 venv 为 Python 3.9，对应 MuJoCo 最高到 `2.3.7`（新版 MuJoCo 要求 Python ≥3.10）。
MuJoCo 2.3.7 在新版 macOS 上 `import` 时会尝试加载已移除的 OpenGL framework，
因此**必须设 `MUJOCO_GL=disable` 走无头物理**（脚本已自动设置）。实时 3D 窗口在本机不保证可用，
物理仿真与数据导出不受影响。

```bash
cd /Users/wuqiu/Documents/IR_OpenArm
.venv/bin/python -m pip install "mujoco==2.3.7" pyyaml
.venv/bin/python sim/demo_sim.py
```

## 文件

| 文件 | 说明 |
|---|---|
| `openarm_v2_dynamics.json` | 官方 v2.0 动力学 bundle（质量/质心/惯量/轴向/原点/限位），来自 enactic/openarm_description (Apache-2.0)，由其 yaml 合并 |
| `build_model.py` | 从 bundle 生成单臂 MJCF；用官方惯量作**精确动力学**，不依赖 .dae 网格（几何仅可视化） |
| `openarm_v2_right.xml` | 生成的单臂模型，7 关节，关节编号与 config 的 motor_id 一致（jointi → ID i） |
| `sim_bus.py` | 与 `ir_openarm.bus.OpenArmBus` 接口对齐的仿真总线：`status/enable/disable/control_mit`，外加 `gravity_torque`（= `qfrc_bias`，即重力补偿前馈） |
| `demo_sim.py` | 整链验证：重力补偿悬停、安全层拦截、带补偿的轨迹跟踪 |

## 与实机的对应

仿真与实机共用同一套 `joint_model` 和 `safety`。切换到实机时：
- `SimBus` → `OpenArmBus`（`status/enable/disable/control_mit` 同名同义）。
- `gravity_torque()` 的 `qfrc_bias` → 由**真实关节姿态**代入同一动力学模型算出的前馈力矩 `tau_ff`，
  经 `control_mit(..., tau=tau_ff)` 下发。
- 重力补偿的前提：先用实读的每台 `TMAX`（尤其 8009P/4340P 的 P 变体）核准力矩标度，
  见 `config/robot.json` 的 `limits_verified`。

## 重力补偿原理

MuJoCo 的 `data.qfrc_bias` 是当前姿态下抵抗重力+科氏/离心所需的广义力。静止时即纯重力矩。
把它作为 MIT 模式的前馈力矩 `tau_ff` 下发，电机即可在该姿态悬停（demo 中漂移 < 1e-4 rad）。
实机做法完全相同，只是姿态来自真实编码器反馈。
