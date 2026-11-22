"""整臂生命周期与命令接口：实机/仿真共用同一套安全流程。

分层：controller 调用 bus（OpenArmBus 实机 / sim.SimBus 仿真）、joint_model（单位换算与限位）、
safety（状态机/限位/跳变/跟踪误差/反馈超时）、gravity（重力补偿前馈）。
任何整臂控制都应经此类，不绕过安全层直接调 bus。

状态机：DISCONNECTED → DISABLED → ENABLED → FAULT。连接不自动使能；
使能前确认通信与失能状态；运行中反馈超时或故障立即停止并尝试失能。

bus 需提供：status(id)->{'angle_rad','state_code'}|None、enable(id)、disable(id)、
control_mit(id,kp,kd,q_rad,dq,tau)。OpenArmBus 与 SimBus 均满足。
"""
import math
import time

from .config import load_config
from .joint_model import JointModel
from .safety import SafetyMonitor, SafetyError, ArmState, FaultReason
from .gravity import GravityModel


class Controller:
    def __init__(self, bus, arm_ids=range(1, 8), gravity_scale=1.0,
                 kp=None, kd=None, use_measured_limits=True):
        self.bus = bus
        self.arm_ids = tuple(arm_ids)
        _, self.inventory = load_config()
        self.model = JointModel.load(self.inventory, use_measured=use_measured_limits)
        self.safety = SafetyMonitor(self.model)
        self.gravity = GravityModel(scale=gravity_scale, arm_ids=self.arm_ids)
        # 每轴 MIT 增益；默认保守，真机按单轴整定结果覆盖
        self.kp = kp or {i: 8.0 for i in self.arm_ids}
        self.kd = kd or {i: 0.5 for i in self.arm_ids}
        self.passive_joints = frozenset()
        self.state = ArmState.DISCONNECTED

    @property
    def active_ids(self):
        return tuple(i for i in self.arm_ids if i not in self.passive_joints)

    # --- 状态读取 ---
    def read_state(self, ids=None):
        """一次读取指定关节的状态；缺失明确标记为 None，不用旧值。"""
        ids = ids or self.arm_ids
        out = {}
        for i in ids:
            st = self.bus.status(i)
            if st is None:
                out[i] = {'online': False, 'motor_rad': None, 'joint_rad': None,
                          'state_code': None}
            else:
                jr = self.model.motor_to_joint(i, st['angle_rad'])
                out[i] = {'online': True, 'motor_rad': st['angle_rad'],
                          'joint_rad': jr, 'joint_deg': math.degrees(jr),
                          'state_code': st['state_code']}
        return out

    # --- 使能/失能（带回读确认）---
    def enable(self, ids=None):
        """使能前确认在线且失能；逐台使能并回读确认 state_code==1。"""
        ids = tuple(i for i in (self.active_ids if ids is None else ids)
                    if i not in self.passive_joints)
        pre = self.read_state(ids)
        bad = [i for i in ids if not pre[i]['online'] or pre[i]['state_code'] != 0]
        if bad:
            raise SafetyError(FaultReason.UNEXPECTED_STATE,
                              f'使能前以下轴不在线或非失能：{bad}')
        enabled = []
        try:
            for i in ids:
                self.bus.enable(i)
                enabled.append(i)
        except BaseException:
            # 部分使能失败：回滚已使能的轴，不让任何轴挂着力矩逃逸（H4）
            for i in reversed(enabled):
                try:
                    self.bus.disable(i)
                except Exception:
                    pass
            self.safety.to_fault(FaultReason.UNEXPECTED_STATE)
            self.state = ArmState.FAULT
            raise
        time.sleep(0.05)
        post = self.read_state(ids)
        notok = [i for i in ids if post[i]['state_code'] != 1]
        if notok:
            for i in ids:
                self.bus.disable(i)
            raise SafetyError(FaultReason.UNEXPECTED_STATE,
                              f'使能后未确认 state_code=1：{notok}，已回退失能')
        self.safety.reset_tracking()
        self.initialize_command_tracking(post)
        self.state = self.safety.set_state(ArmState.ENABLED)
        return post

    def initialize_command_tracking(self, state):
        """Seed position-servo command checks from measured enabled pose."""
        for i, row in state.items():
            self.safety.validate_command(i, row['joint_rad'], seed=True)

    def disable(self, ids=None):
        ids = tuple(self.arm_ids if ids is None else ids)
        errors = []
        for i in ids:
            try:
                self.bus.disable(i)
            except Exception as exc:
                # 单轴失能失败不中止：其余轴必须照样尝试失能（H4）
                errors.append(f'J{i}: {exc}')
        self.state = self.safety.set_state(ArmState.DISABLED)
        if errors:
            raise RuntimeError(f'部分轴失能失败：{errors}；状态已置 DISABLED，请人工确认')

    # --- 单步命令（经限位/跳变/换算/重力补偿）---
    def command_joint(self, targets_rad, use_gravity=True):
        """targets_rad: {motor_id: 关节角}。校验后换算为电机角并下发（含重力前馈）。

        任一轴被安全层拒绝即抛 SafetyError，调用方应停止。返回下发的电机角。
        """
        if self.state != ArmState.ENABLED:
            raise SafetyError(FaultReason.UNEXPECTED_STATE,
                              f'命令时状态为 {self.state.value}，需 ENABLED')
        # 当前关节角（用于重力补偿）
        now = self.read_state(list(targets_rad))
        # 目标轴掉线时 fail-fast：否则重力前馈会用旧角度计算且命令照常下发（L1）
        offline = [i for i in targets_rad if not now[i]['online']]
        if offline:
            raise SafetyError(FaultReason.FEEDBACK_TIMEOUT,
                              f'命令目标轴反馈缺失：{offline}，未下发任何命令')
        joint_now = {i: now[i]['joint_rad'] for i in targets_rad}
        tau = self.gravity.torque(joint_now) if use_gravity else {i: 0.0 for i in targets_rad}
        # 先整帧校验，再统一下发：任一轴被拒绝时不得有部分轴收到新目标（L3）
        prepared = []
        for i, q_joint in targets_rad.items():
            if i in self.passive_joints:
                prepared.append((i, 0., 0., now[i]['motor_rad']))
                continue
            q_motor = self.safety.validate_command(i, q_joint)   # 限位+跳变
            prepared.append((i, self.kp[i], self.kd[i], q_motor))
        sent = {}
        for i, kp, kd, q_motor in prepared:
            self.bus.control_mit(i, kp, kd, q_motor, dq=0., tau=0. if i in self.passive_joints else tau.get(i, 0.0))
            sent[i] = q_motor
        return sent

    # --- 反馈检查：运行中每步调用，发现故障立即 estop ---
    def check(self, targets_rad=None):
        for i in self.arm_ids:
            st = self.bus.status(i)
            tgt = None
            if targets_rad and i in targets_rad:
                tgt = targets_rad[i]
            reason = self.safety.check_feedback(
                i, st if st is None else
                {'angle_rad': st['angle_rad'], 'state_code': st['state_code']},
                tgt)
            if reason is not None:
                self.estop(reason)
                return reason
        return None

    # --- 轨迹执行：逐点，带反馈检查与可预测停止 ---
    def execute_trajectory(self, waypoints, hz=50, use_gravity=True):
        """waypoints: 可迭代的 {motor_id: 关节角} 序列。逐点下发并检查反馈。

        发生 SafetyError 或反馈故障时停止并 estop，返回已执行点数与原因。
        """
        if self.state != ArmState.ENABLED:
            raise SafetyError(FaultReason.UNEXPECTED_STATE, '轨迹执行需先 enable')
        period = 1.0 / hz
        n = 0
        try:
            for wp in waypoints:
                try:
                    self.command_joint(wp, use_gravity=use_gravity)
                except SafetyError as exc:
                    self.estop(exc.reason)
                    return n, exc.reason
                # 推进仿真（SimBus 有 step；实机无，靠真实时间）
                step = getattr(self.bus, 'step', None)
                if step:
                    step(max(1, int(period / self.bus.model.opt.timestep)))
                reason = self.check(wp)
                if reason is not None:
                    return n, reason
                if step is None:
                    time.sleep(period)
                n += 1
            return n, None
        except BaseException:
            # 串口异常/键盘中断等任何逃逸：先 estop 卸力矩，再上报（H2）
            self.estop(FaultReason.UNEXPECTED_STATE)
            raise

    # --- 故障与急停 ---
    def estop(self, reason=None):
        """冻结命令、尝试失能、置 FAULT。复位需显式 recover()。"""
        for i in self.arm_ids:
            try:
                self.bus.disable(i)
            except Exception:
                pass
        self.safety.to_fault(reason or FaultReason.UNEXPECTED_STATE)  # 置 safety.state=FAULT
        self.state = ArmState.FAULT
        return self.state

    def recover(self):
        """从 FAULT 显式复位到 DISABLED（需人工确认安全后调用）。"""
        self.safety.reset_tracking()
        self.state = self.safety.set_state(ArmState.DISABLED)
        return self.state
