# 下一阶段调试计划（PID 自动整定 + 加速）

接续 `docs/tuning_log.md`。当前：重力补偿 scale=0.8、单轴/wave/hello 动作已通，follow 略僵硬、整体偏慢。
本阶段目标：用自动整定给出每轴 kp/kd 初值并验证，同时把动作调快到舒适节奏。

## 一、自动调 PID —— 三档，建议 B→A 组合

### 档 A：离线扫描（已有 `follow_tune.py`）
固定几组 kp/kd 各跑同一轨迹，排名选最优。安全、可解释，用于**在初值附近微调验证**。
```
.venv/bin/python follow_tune.py --port <PORT> --axis 4 --kps 30 45 60 75
```

### 档 B：继电自整定（新增 `autotune_relay.py`）——自动出初值
对单轴施加继电力矩使其自激振荡，测周期 Tu、振幅 a，Ziegler-Nichols 算 kp/kd。
一次运行自动出一组参数，不用猜。τ_relay 从小试。
```
.venv/bin/python autotune_relay.py --port <PORT> --axis 4 --tau 1.5
```
输出 `推荐 kp/kd`。注意：ZN 给的是力矩/角度物理增益，和 MIT 的 kp 有系数差，**作为初值**，
再用档 A 在其 ±30% 范围扫描确认。

### 档 C：在线自适应 —— 真机不推荐
运动中实时改 kp/kd，可能震荡发散。除非有充分硬件保护，否则跳过。

### 推荐流程（每个轴）
1. `autotune_relay.py --axis N` 得到初值 kp0/kd0
2. `follow_tune.py --axis N --kps <kp0附近4个值>` 扫描验证，选 RMS 小且不抖的
3. 记入下方"各轴最终 PID"表，填进 `follow.py` 的 KP/KD

**顺序**：先腕部轻轴 J5/6/7（快、安全），再中段 J3/J4，最后大臂 J1/J2。

## 二、加速（无需改代码，传参即可）

动作慢是默认值保守，全部可命令行调：
- `follow.py --period 3`：一个来回 3s（默认 6s，越小越快）
- `follow.py --approach-speed 15`：移动到起始位更快（默认 8°/s）
- `follow_tune.py --t-lift 1.5 --t-osc 4 --t-down 1.5`：扫描轨迹更快

**加速注意**：越快对跟踪要求越高，可能需要更高 kp 或加速度前馈。建议**先调好 PID 再加速**，
加速后若跟踪变差，回到档 A 在更快轨迹上重扫一遍。

## 三、各轴最终 PID（待填）

| 轴 | 继电初值 kp/kd | 扫描验证 kp/kd | 备注 |
|---|---|---|---|
| J5 | | | 腕 roll |
| J6 | | | 腕 pitch，hello 挥手轴 |
| J7 | | | 腕 |
| J3 | | | |
| J4 | | | 肘，扛前臂；曾扫描 kp40~70 |
| J1 | | | 肩回转 |
| J2 | | | 肩抬升，扛整臂，最吃重 |

（填好后更新 `follow.py` 顶部 KP/KD，并同步到 `docs/tuning_log.md`。）

## 四、连真机后的操作清单

1. `check_motors.py --list-ports` 确认端口（重插会变）
2. `check_motors.py --port <PORT>` 确认 8 台在线、失能
3. 摆安全姿态、手扶、急停在手
4. 逐轴跑 `autotune_relay.py` → `follow_tune.py`，填表
5. 更新 `follow.py` 增益，跑 `follow.py --mode wave/hello --period 3` 看加速后效果

## 五、安全不变量（所有脚本都遵守）

- 使能前确认在线+失能；approach 限速、幅度渐入；目标硬裁剪到关节限位
- 反馈超时/状态异常立即失能；回车或关窗安全失能
- 左臂限位是右臂镜像（J2 仅 -190°~+10° 等），目标按左臂范围
