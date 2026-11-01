"""MuJoCo 仿真总线：与 ir_openarm.bus.OpenArmBus 接口对齐的最小子集。

目的：让 joint_model / safety / 轨迹 / 重力补偿逻辑在仿真里验证，接口与实机一致，
便于在真实硬件就绪前先跑通上层控制。仅实现上层用到的方法：
    status(motor_id) -> {'angle_rad','angle_deg','state_code'} 或 None
    enable / disable / control_mit(motor_id, kp, kd, q_rad, dq=0, tau=0)
    gravity_torque(motor_id) -> 当前姿态该关节的重力补偿前馈力矩 (Nm)

控制模型复刻达妙 MIT：电机内部 tau = kp*(q_des-q) + kd*(dq_des-dq) + tau_ff。
motor_id 与 config 对齐：ID i -> jointi（i=1..7）；ID 8=夹爪，本模型不含臂外夹爪，返回 None。
坐标约定：仿真直接以关节角为电机角（direction=+1, offset=0），与未标定时的 joint_model 一致。
"""
import math
import os
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'disable')
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from .paths import mjcf_model as _mjcf_model

MODEL_PATH = _mjcf_model('right')
ARM_IDS = tuple(range(1, 8))  # joint1..7


class SimBus:
    def __init__(self, model_path=MODEL_PATH, timestep=None):
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        if timestep:
            self.model.opt.timestep = timestep
        self.data = mujoco.MjData(self.model)
        self.timeout = 0.3  # 供上层沿用 OpenArmBus 的字段习惯
        self._enabled = set()
        self._cmd = {}   # motor_id -> (kp,kd,q,dq,tau) 锁存的 MIT 指令
        # joint_i -> qpos/qvel/actuator 索引
        self._qadr = {}
        self._act = {}
        for i in ARM_IDS:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f'joint{i}')
            self._qadr[i] = self.model.jnt_qposadr[jid]
            aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f'joint{i}_mot')
            self._act[i] = aid
        self._inv_data = mujoco.MjData(self.model)  # 逆动力学专用，不扰动主状态
        mujoco.mj_forward(self.model, self.data)

    # --- 与 OpenArmBus 对齐的读写 ---
    def status(self, motor_id, timeout=None):
        if motor_id not in self._qadr:
            return None
        q = float(self.data.qpos[self._qadr[motor_id]])
        code = 1 if motor_id in self._enabled else 0
        return {'angle_rad': q, 'angle_deg': math.degrees(q), 'state_code': code}

    def enable(self, motor_id):
        self._enabled.add(motor_id)

    def disable(self, motor_id):
        self._enabled.discard(motor_id)
        self._cmd.pop(motor_id, None)
        self.data.ctrl[self._act[motor_id]] = 0.0

    def control_mit(self, motor_id, kp, kd, q_rad, dq=0.0, tau=0.0):
        """复刻达妙 MIT：锁存 (kp,kd,q,dq,tau)，由每个物理子步重算力矩。

        实机电机内部以 ~kHz 跑 PD，上位机只需低频发指令。这里把指令锁存，
        step() 的每个子步都用当前 q/dq 重算力矩，使低频 command 也稳定（否则
        高 kp 下指令间隔内不刷新 kd 阻尼项会发散）。失能关节不产生力矩。
        """
        if motor_id not in self._enabled:
            self._cmd.pop(motor_id, None)
            return
        self._cmd[motor_id] = (kp, kd, q_rad, dq, tau)

    def _apply_cmd(self):
        for mid, (kp, kd, q_rad, dq, tau) in self._cmd.items():
            adr = self._qadr[mid]
            q = float(self.data.qpos[adr])
            dq_cur = float(self.data.qvel[self._dof(mid)])
            self.data.ctrl[self._act[mid]] = kp * (q_rad - q) + kd * (dq - dq_cur) + tau

    # --- 仿真推进与重力补偿 ---
    def step(self, n=1):
        for _ in range(n):
            self._apply_cmd()   # 每个物理步重算 MIT 力矩（高频刷新）
            mujoco.mj_step(self.model, self.data)

    def gravity_torque(self, motor_id=None):
        """当前姿态下抵抗重力+科氏所需前馈力矩（Nm）。

        motor_id=None 返回全部关节的数组；否则返回该关节标量。
        这就是实机重力补偿要作为 tau_ff 下发的量。
        """
        mujoco.mj_forward(self.model, self.data)
        bias = self.data.qfrc_bias.copy()
        if motor_id is None:
            return {i: float(bias[self._dof(i)]) for i in ARM_IDS}
        return float(bias[self._dof(motor_id)])

    def inverse_dynamics(self, q_des, dq_des=None, ddq_des=None):
        """逆动力学前馈：tau = M(q)·ddq + (C(q,dq)+g(q))，跟踪期望轨迹所需力矩。

        在独立 data 上按期望状态算 qfrc_bias（重力+科氏）与惯性项 M·ddq（mj_mulM），
        不走 mj_inverse，避开夹爪 equality 约束力污染。比纯重力补偿多补了惯性项，
        运动越快增益越明显。省略导数则退化为重力补偿。不扰动主仿真状态。
        """
        inv = self._inv_data
        inv.qpos[:] = self.data.qpos
        inv.qvel[:] = 0.0
        for mid in ARM_IDS:
            if q_des and mid in q_des:
                inv.qpos[self._qadr[mid]] = q_des[mid]
            if dq_des and mid in dq_des:
                inv.qvel[self._dof(mid)] = dq_des[mid]
        # 在期望 q/dq 下算重力+科氏项
        mujoco.mj_forward(self.model, inv)
        bias = inv.qfrc_bias.copy()
        # 惯性项 M(q)·ddq_des
        ddq = np.zeros(self.model.nv)
        if ddq_des:
            for mid in ARM_IDS:
                if mid in ddq_des:
                    ddq[self._dof(mid)] = ddq_des[mid]
        Mddq = np.zeros(self.model.nv)
        mujoco.mj_mulM(self.model, inv, Mddq, ddq)
        tau = bias + Mddq
        return {i: float(tau[self._dof(i)]) for i in ARM_IDS}

    def _dof(self, motor_id):
        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f'joint{motor_id}')
        return self.model.jnt_dofadr[jid]

    def ee_position(self, q_des=None, body='link7'):
        """末端（或指定 body）世界坐标。

        q_des 为 None 时返回当前实际末端位置；给定 {motor_id: q_rad} 时，
        在独立 data 上做正运动学算该目标配置下的末端位置（不扰动主仿真）。
        用于可视化“目标点”在哪。
        """
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body)
        if q_des is None:
            return self.data.xpos[bid].copy()
        inv = self._inv_data
        inv.qpos[:] = self.data.qpos
        for mid in ARM_IDS:
            if mid in q_des:
                inv.qpos[self._qadr[mid]] = q_des[mid]
        mujoco.mj_kinematics(self.model, inv)
        return inv.xpos[bid].copy()

    def set_qpos(self, values):
        """values: {motor_id: q_rad}，设置初始姿态并清零速度/控制（仿真专用）。"""
        for mid, q in values.items():
            self.data.qpos[self._qadr[mid]] = q
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
