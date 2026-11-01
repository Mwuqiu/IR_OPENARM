"""Fresh-feedback adapter over the vendored official DaMiao driver.

All motor commands and decoding are delegated to DM_CAN.py. This layer tracks
which feedback is new, validates IDs, and manages the serial port lifecycle.
"""
import math
import time

import serial

from .config import load_config
from .vendor.damiao.DM_CAN import DM_Motor_Type, DM_variable, Motor, MotorControl


class TrackedMotor(Motor):
    def __init__(self, motor_type, slave_id, master_id):
        super().__init__(motor_type, slave_id, master_id)
        self.feedback_seq = 0
        self.feedback_monotonic = None

    def recv_data(self, q, dq, tau, err):
        super().recv_data(q, dq, tau, err)
        self.feedback_seq += 1
        self.feedback_monotonic = time.monotonic()


class OpenArmBus:
    def __init__(self, port, baud=None, timeout=0.3, retries=2, type_overrides=None,
                 serial_factory=None, status_poll_interval_s=.002):
        config, self.inventory = load_config()
        self.port = port
        self.baud = baud or config['serial_baud']
        self.timeout = timeout
        self.retries = retries
        self.type_overrides = type_overrides or {}
        self.serial_factory = serial_factory or serial.Serial
        self._custom_serial_factory = serial_factory is not None
        self.device = None
        self.controller = None
        self.motors = {}
        self.known = {}
        self.last_discovery = {}
        self._enabled_ids = set()
        self.status_poll_interval_s = status_poll_interval_s

    @property
    def status_poll_interval_s(self):
        return self._status_poll_interval_s

    @status_poll_interval_s.setter
    def status_poll_interval_s(self, value):
        if not isinstance(value,(int,float)) or not math.isfinite(value) or not .0002<=value<=.002:
            raise ValueError('status poll interval must be 0.2–2ms')
        self._status_poll_interval_s=float(value)

    def __enter__(self):
        if not self._custom_serial_factory and (self.port in (None, 'auto') or (not self.port.startswith('/') and not self.port.upper().startswith('COM'))):
            from .ports import resolve_port
            self.port = resolve_port(self.port)
        # Official MotorControl opens the provided serial object itself.
        self.device = self.serial_factory(port=None, baudrate=self.baud,
                                          timeout=0.01, write_timeout=1,
                                          exclusive=True)
        self.device.port = self.port
        self.controller = MotorControl(self.device)
        return self

    def __exit__(self, exc_type, exc, traceback):
        # 异常退出上下文时电机不能挂着使能：best-effort 失能残留轴（M2）
        for motor_id in list(self._enabled_ids):
            try:
                self.controller.disable(self.motors[motor_id])
            except Exception:
                pass
        if self.device is not None and self.device.is_open:
            self.device.close()

    def _motor(self, motor_id):
        if motor_id not in self.inventory:
            raise ValueError(f'未配置电机 ID {motor_id:#x}')
        if motor_id not in self.motors:
            name = self.type_overrides.get(motor_id) or self.inventory[motor_id]['type']
            motor_type = DM_Motor_Type[name]
            motor = TrackedMotor(motor_type, motor_id, 0)
            self.controller.addMotor(motor)
            self.motors[motor_id] = motor
        return self.motors[motor_id]

    def read_param(self, motor_id, register, attempts=None):
        if register not in (DM_variable.ESC_ID, DM_variable.MST_ID,
                            DM_variable.PMAX, DM_variable.VMAX,
                            DM_variable.TMAX, DM_variable.CTRL_MODE,
                            DM_variable.TIMEOUT):
            raise ValueError('此适配层只开放必要的只读参数')
        motor = self._motor(motor_id)
        for _ in range(attempts or self.retries):
            motor.temp_param_dict.pop(register, None)
            self.device.reset_input_buffer()
            self.controller.data_save = bytes()
            value = self.controller.read_motor_param(motor, register)
            if value is not None:
                return value
        return None

    def status(self, motor_id, timeout=None):
        motor = self._motor(motor_id)
        if motor.MasterID == 0:
            return None
        self.device.reset_input_buffer()
        self.controller.data_save = bytes()
        previous = motor.feedback_seq
        self.controller.refresh_motor_status(motor)
        deadline = time.monotonic() + (self.timeout if timeout is None else timeout)
        while time.monotonic() < deadline:
            if motor.feedback_seq > previous:
                return self._snapshot(motor)
            self.controller.recv()
            if motor.feedback_seq > previous:
                return self._snapshot(motor)
            time.sleep(self.status_poll_interval_s)
        # sleep() is not a scheduling guarantee: the host may resume after the
        # deadline even though the reply is already buffered. Drain once without
        # waiting or retransmitting before declaring loss. Still require a NEW
        # reply for this motor; callers retain frame-age/control-cycle guards.
        self.controller.recv()
        if motor.feedback_seq > previous:
            return self._snapshot(motor)
        return None

    @staticmethod
    def _snapshot(motor):
        angle_rad = float(motor.getPosition())
        return {'angle_rad': angle_rad, 'angle_deg': math.degrees(angle_rad),
                'state_code': int(motor.getError()),
                'velocity_rad_s': float(motor.getVelocity()),
                'torque_feedback_nm': float(motor.getTorque()),
                'feedback_monotonic_s': motor.feedback_monotonic,
                'feedback_seq': motor.feedback_seq,
                'temperature_c': None}

    def inspect(self, motor_id):
        result = {'id': motor_id, 'connected': False, 'angle_rad': None,
                  'angle_deg': None, 'status': '无响应'}
        motor = self._motor(motor_id)
        esc = self.read_param(motor_id, DM_variable.ESC_ID)
        if esc is None or int(esc) != motor_id:
            return result
        result['connected'] = True
        master = self.read_param(motor_id, DM_variable.MST_ID)
        if master is None or not 1 <= int(master) <= 0x7FE:
            result['status'] = '已连通，Master ID 回读失败'
            return result
        master = int(master)
        if master != self.inventory[motor_id]['master_id']:
            result['status'] = f'已连通，Master ID 为 {master:#x}，与配置不一致'
            return result
        motor.MasterID = master
        self.controller.addMotor(motor)
        result['master_id'] = master
        pmax = self.read_param(motor_id, DM_variable.PMAX)
        if pmax is None or not math.isfinite(float(pmax)) or float(pmax) <= 0:
            result['status'] = '已连通，PMAX 回读失败'
            return result
        pmax = float(pmax)
        result['pmax'] = pmax
        expected_pmax = self.controller.Limit_Param[motor.MotorType][0]
        if abs(pmax - expected_pmax) > 0.02:
            result['status'] = f'PMAX={pmax:g} 与驱动型号量程 {expected_pmax:g} 不一致'
            return result
        feedback = self.status(motor_id)
        if feedback is None:
            result['status'] = '已连通，状态读取超时'
        else:
            result.update(feedback)
            result['status'] = '角度读取成功'
            self.known[motor_id] = True
        return result

    def poll(self, motor_id, discovery_interval=3.0):
        now = time.monotonic()
        if motor_id not in self.known:
            if now - self.last_discovery.get(motor_id, -float('inf')) < discovery_interval:
                return {'id': motor_id, 'connected': False, 'angle_rad': None,
                        'angle_deg': None, 'status': '无响应，等待重新探测'}
            self.last_discovery[motor_id] = now
            return self.inspect(motor_id)
        feedback = self.status(motor_id, timeout=min(self.timeout, 0.08))
        row = {'id': motor_id, 'connected': feedback is not None,
               'master_id': self.motors[motor_id].MasterID,
               'angle_rad': None, 'angle_deg': None}
        if feedback is None:
            row['status'] = '状态读取超时'
            if now - self.last_discovery.get(motor_id, now) >= discovery_interval:
                self.known.pop(motor_id, None)
                self.last_discovery[motor_id] = now - discovery_interval
        else:
            row.update(feedback)
            row['status'] = '角度读取成功'
            self.last_discovery[motor_id] = now
        return row

    def require_model(self, motor_id):
        name = self.type_overrides.get(motor_id) or self.inventory[motor_id]['type']
        if not name:
            raise RuntimeError(f'ID {motor_id:#x} 电机型号未配置；运动前请指定 --motor-type')
        return name

    def verify_model_limits(self, motor_id):
        """Compare on-device limits with the selected official motor profile."""
        self.require_model(motor_id)
        motor = self._motor(motor_id)
        expected = self.controller.Limit_Param[motor.MotorType]
        actual = [self.read_param(motor_id, register) for register in
                  (DM_variable.PMAX, DM_variable.VMAX, DM_variable.TMAX)]
        if any(value is None for value in actual):
            raise RuntimeError(f'ID {motor_id:#x} 量程参数读取不完整；未使能')
        if any(abs(float(value) - limit) > 0.2 for value, limit in zip(actual, expected)):
            raise RuntimeError(f'ID {motor_id:#x} 实际量程 {actual} 与所选型号 '
                               f'{motor.MotorType.name} 的 {expected} 不一致；未使能')
        return actual

    def enable(self, motor_id):
        self.require_model(motor_id)
        self.controller.enable(self._motor(motor_id))
        self._enabled_ids.add(motor_id)

    def disable(self, motor_id):
        self.controller.disable(self._motor(motor_id))
        self._enabled_ids.discard(motor_id)

    def set_zero(self, motor_id):
        self.controller.set_zero_position(self._motor(motor_id))

    def control_mit(self, motor_id, kp, kd, angle_rad, dq=0.0, tau=0.0):
        # dq/tau 为可选前馈：dq 期望速度，tau 前馈力矩（重力补偿等）。
        # 默认 0.0 保持原有纯位置行为。接口与 sim.SimBus.control_mit 对齐。
        self.require_model(motor_id)
        self.controller.controlMIT(self._motor(motor_id), kp, kd, angle_rad, dq, tau)

    def read_watchdog(self, motor_id):
        """读取电机侧通信超时寄存器（DM TIMEOUT, RID 9）。"""
        return self.read_param(motor_id, DM_variable.TIMEOUT)

    def configure_watchdog(self, motor_id, value):
        """配置电机侧通信超时（主机停止发包后电机自动卸力矩）。

        这是主机死亡（kill -9/死锁）时唯一仍然生效的看门狗。寄存器单位/语义
        以达妙固件为准，首次使用必须在台架上验证断电行为后再部署。
        """
        if not isinstance(value, (int, float)) or value < 0:
            raise ValueError('watchdog 值必须为非负数')
        ok = self.controller.change_motor_param(self._motor(motor_id), DM_variable.TIMEOUT, value)
        if not ok:
            raise RuntimeError(f'ID {motor_id:#x} TIMEOUT 写入未确认')
        return self.read_watchdog(motor_id)
