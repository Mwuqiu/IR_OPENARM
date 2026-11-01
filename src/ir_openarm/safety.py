"""最小安全层：状态机、软限位、单步跳变限制、反馈超时与跟踪误差。

职责对标官方 openarm_driver 的安全链（限位裁剪 → 单命令跳变拒绝 → 限速），
但本层只做判定与换算，不直接操作串口，也不自行发失能命令——由调用方（控制器）
在收到 FAULT 判定后执行停止与失能。纯计算，便于单元测试。

使用约定
--------
- 每个关节命令前调用 validate_command(motor_id, q_joint_target)：
  检查软限位、检查相对上次命令的单步跳变不超过 max_step_rad，返回应下发的电机角。
  超限抛 SafetyError；调用方须据此停止，不得绕过。
- 每次收到反馈后调用 check_feedback(motor_id, state, q_joint_target)：
  state 为 bus.status 的返回（None 表示超时）。返回 FaultReason 或 None（正常）。
"""
import enum
import math

from .joint_model import JointLimitError, JointModel


class ArmState(enum.Enum):
    DISCONNECTED = 'disconnected'
    DISABLED = 'disabled'
    ENABLED = 'enabled'
    FAULT = 'fault'


class FaultReason(enum.Enum):
    FEEDBACK_TIMEOUT = 'feedback_timeout'      # 反馈超时
    UNEXPECTED_STATE = 'unexpected_state'      # 运行中状态码非使能
    TRACKING_ERROR = 'tracking_error'          # 跟踪误差超限
    LIMIT_VIOLATION = 'limit_violation'        # 反馈越过软限位


class SafetyError(RuntimeError):
    """命令被安全层拒绝（下发前）。"""
    def __init__(self, reason, message):
        super().__init__(message)
        self.reason = reason


class SafetyMonitor:
    """按关节做命令前校验与反馈后判定。

    max_step_rad: 单个控制周期内关节目标允许的最大跳变，防止阶跃甩动。
    max_tracking_error_rad: 反馈与目标的最大允许偏差，超过判 FAULT。
    max_missing: 连续反馈缺失（超时）达到此数判 FAULT。
    limit_margin_rad: 软限位内侧留的安全余量。
    """

    def __init__(self, joint_model: JointModel, max_step_rad=math.radians(5),
                 max_tracking_error_rad=math.radians(10),
                 max_missing=3, limit_margin_rad=0.0):
        self.model = joint_model
        self.max_step_rad = max_step_rad
        self.max_tracking_error_rad = max_tracking_error_rad
        self.max_missing = max_missing
        self.limit_margin_rad = limit_margin_rad
        self.state = ArmState.DISCONNECTED
        self._last_cmd_joint = {}       # motor_id -> 上次关节目标
        self._missing = {}              # motor_id -> 连续缺失计数

    # --- 状态机 ---
    def set_state(self, state: ArmState):
        self.state = state
        return state

    def to_fault(self, reason: FaultReason):
        self.state = ArmState.FAULT
        return reason

    def reset_tracking(self, motor_id=None):
        """重置跳变基准与缺失计数；使能后、或单轴开始运动前调用。"""
        if motor_id is None:
            self._last_cmd_joint.clear()
            self._missing.clear()
        else:
            self._last_cmd_joint.pop(motor_id, None)
            self._missing.pop(motor_id, None)

    # --- 命令前校验 ---
    def validate_command(self, motor_id, q_joint_target, seed=False):
        """校验关节目标并返回应下发的电机角。

        seed=True 时仅建立跳变基准（如使能后以当前实际位置作为起点），
        不检查单步跳变，但仍检查软限位。
        """
        if motor_id not in self.model:
            raise SafetyError(FaultReason.UNEXPECTED_STATE,
                              f'未知电机 ID {motor_id:#x}')
        spec = self.model[motor_id]
        try:
            spec.check(q_joint_target, self.limit_margin_rad)
        except JointLimitError as exc:
            raise SafetyError(FaultReason.LIMIT_VIOLATION, str(exc)) from exc

        if not seed:
            last = self._last_cmd_joint.get(motor_id)
            if last is not None and abs(q_joint_target - last) > self.max_step_rad:
                raise SafetyError(
                    FaultReason.TRACKING_ERROR,
                    f'{spec.name} 单步跳变 {math.degrees(abs(q_joint_target - last)):.2f}° '
                    f'超过上限 {math.degrees(self.max_step_rad):.2f}°')
        self._last_cmd_joint[motor_id] = q_joint_target
        return spec.joint_to_motor(q_joint_target)

    # --- 反馈后判定 ---
    def check_feedback(self, motor_id, state, q_joint_target=None):
        """返回 FaultReason（并置 FAULT）或 None（正常）。

        state: bus.status 返回的 dict（含 angle_rad, state_code）或 None（超时）。
        """
        spec = self.model[motor_id]
        if state is None:
            self._missing[motor_id] = self._missing.get(motor_id, 0) + 1
            if self._missing[motor_id] >= self.max_missing:
                return self.to_fault(FaultReason.FEEDBACK_TIMEOUT)
            return None
        self._missing[motor_id] = 0

        if state.get('state_code') != 1:
            return self.to_fault(FaultReason.UNEXPECTED_STATE)

        q_joint_actual = spec.motor_to_joint(state['angle_rad'])
        if not spec.within_limits(q_joint_actual):
            return self.to_fault(FaultReason.LIMIT_VIOLATION)

        if q_joint_target is not None:
            if abs(q_joint_actual - q_joint_target) > self.max_tracking_error_rad:
                return self.to_fault(FaultReason.TRACKING_ERROR)
        return None
