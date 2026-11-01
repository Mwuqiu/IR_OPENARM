"""重力补偿前馈：用官方动力学模型，按实测关节角算每轴抗重力力矩。

实机与仿真共用同一个 MuJoCo 模型（sim/openarm_v2_right.xml）：
把真实编码器读到的关节角喂进模型，取 qfrc_bias（重力+科氏）作为 MIT 的前馈 tau。
依赖 mujoco；未安装时 available=False，控制器据此退回纯位置控制。

坐标约定：模型关节角 = 关节坐标；传入前应已由 joint_model 把电机角转成关节角。
scale 是整体标度系数：真机有摩擦/线缆/减速器效率，静态重力矩常与理想值有偏差，
标定阶段（单轴重力补偿）实测后填入，默认 1.0。
"""
import math
from pathlib import Path

SIM_DIR = Path(__file__).resolve().parents[1] / 'sim'
MODEL_PATH = SIM_DIR / 'openarm_v2_right.xml'


class GravityModel:
    def __init__(self, model_path=None, scale=1.0, arm_ids=range(1, 8), side='right', joint_prefix=''):
        # side 决定用左/右臂模型；左右臂 joint1/joint6 轴相反，重力矩方向不同，务必匹配真机。
        if model_path is None:
            model_path = SIM_DIR / f'openarm_v2_{side}.xml'
        self.available = False
        self.scale = scale
        self.arm_ids = tuple(arm_ids)
        self.side = side
        self._mj = None
        try:
            import os
            os.environ.setdefault('MUJOCO_GL', 'disable')
            import mujoco
            self._mj = mujoco
            self.model = mujoco.MjModel.from_xml_path(str(model_path))
            self.data = mujoco.MjData(self.model)
            self._qadr = {}
            self._dof = {}
            for i in self.arm_ids:
                jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f'{joint_prefix}joint{i}')
                if jid < 0:
                    raise RuntimeError(f'模型缺少 joint{i}')
                self._qadr[i] = self.model.jnt_qposadr[jid]
                self._dof[i] = self.model.jnt_dofadr[jid]
            self.available = True
        except Exception as exc:  # mujoco 未装或模型缺失：降级
            self._reason = str(exc)

    def torque(self, joint_angles_rad):
        """joint_angles_rad: {motor_id: 关节角}。返回 {motor_id: 前馈力矩 Nm}。

        未就绪时返回全 0（控制器退回纯位置）。只覆盖臂关节（夹爪不在此模型动力学里）。
        """
        if not self.available:
            return {i: 0.0 for i in self.arm_ids}
        mj = self._mj
        # 只设臂关节角，其余保持 0（夹爪对臂重力矩影响很小，标定 scale 已吸收）
        for i in self.arm_ids:
            if i in joint_angles_rad:
                self.data.qpos[self._qadr[i]] = joint_angles_rad[i]
        self.data.qvel[:] = 0.0
        mj.mj_forward(self.model, self.data)
        bias = self.data.qfrc_bias
        return {i: self.scale * float(bias[self._dof[i]]) for i in self.arm_ids}
