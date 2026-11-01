"""电机量与关节量的换算：方向、零位偏移、关节软限位。

约定
----
- 电机角 q_motor：官方驱动回报的电机位置（rad），由各脚本经 bus 读取。
- 关节角 q_joint：机构关节坐标（rad），上层运动与运动学使用的量。
- 换算：q_joint = direction * q_motor - offset_rad
        q_motor = (q_joint + offset_rad) / direction      （direction ∈ {+1, -1}）
- 默认 direction=+1、offset=0，即未标定前关节角等于电机角（直通），安全且可预测。
- 软限位 lower/upper 以关节角表示；连接时优先用本机实测 joint_ranges.json，
  否则回退官方 openarm_v2_reference.json。两者都以“更靠内”为准，绝不放宽。

本模块纯计算，不触碰串口，便于单元测试。标定值由示教与单轴验证确定后写入配置。
"""
import json
import math
from pathlib import Path

from .paths import config_dir


def _config_dir():
    return config_dir()


class JointLimitError(ValueError):
    """关节角超出软限位。"""


class JointSpec:
    """单个关节的方向、偏移与软限位。所有角度单位为弧度。"""

    def __init__(self, motor_id, direction=1, offset_rad=0.0,
                 lower_rad=None, upper_rad=None, name=None):
        if direction not in (1, -1):
            raise ValueError(f'direction 必须为 +1 或 -1，收到 {direction}')
        if lower_rad is not None and upper_rad is not None and lower_rad > upper_rad:
            raise ValueError(f'lower {lower_rad} 大于 upper {upper_rad}')
        self.motor_id = motor_id
        self.direction = direction
        self.offset_rad = float(offset_rad)
        self.lower_rad = lower_rad
        self.upper_rad = upper_rad
        self.name = name or f'motor{motor_id}'

    def motor_to_joint(self, q_motor):
        return self.direction * q_motor - self.offset_rad

    def joint_to_motor(self, q_joint):
        return (q_joint + self.offset_rad) / self.direction

    def within_limits(self, q_joint, margin_rad=0.0):
        if self.lower_rad is None or self.upper_rad is None:
            return True
        return self.lower_rad + margin_rad <= q_joint <= self.upper_rad - margin_rad

    def clamp(self, q_joint):
        """把关节角裁剪到软限位内；无限位时原样返回。"""
        if self.lower_rad is None or self.upper_rad is None:
            return q_joint
        return min(max(q_joint, self.lower_rad), self.upper_rad)

    def check(self, q_joint, margin_rad=0.0):
        if not self.within_limits(q_joint, margin_rad):
            raise JointLimitError(
                f'{self.name} 关节角 {math.degrees(q_joint):.2f}° 超出允许运动范围 '
                f'[{math.degrees(self.lower_rad+margin_rad):.2f}, {math.degrees(self.upper_rad-margin_rad):.2f}]° '
                f'（软限位 [{math.degrees(self.lower_rad):.2f}, {math.degrees(self.upper_rad):.2f}]°，余量 {math.degrees(margin_rad):.2f}°）')
        return q_joint


def _load_json(path):
    try:
        with path.open(encoding='utf-8') as file:
            return json.load(file)
    except (OSError, ValueError):
        return None


def _tighten(base_lower, base_upper, meas_lower, meas_upper):
    """取两组限位的保守交集；任一侧缺失则用另一侧。绝不放宽。"""
    lo = max(v for v in (base_lower, meas_lower) if v is not None) \
        if (base_lower is not None or meas_lower is not None) else None
    hi = min(v for v in (base_upper, meas_upper) if v is not None) \
        if (base_upper is not None or meas_upper is not None) else None
    return lo, hi


class JointModel:
    """全臂关节集合；从官方参考 + 可选实测/标定构建。"""

    def __init__(self, specs):
        self.specs = {spec.motor_id: spec for spec in specs}

    def __getitem__(self, motor_id):
        return self.specs[motor_id]

    def __contains__(self, motor_id):
        return motor_id in self.specs

    def motor_to_joint(self, motor_id, q_motor):
        return self.specs[motor_id].motor_to_joint(q_motor)

    def joint_to_motor(self, motor_id, q_joint):
        return self.specs[motor_id].joint_to_motor(q_joint)

    @classmethod
    def load(cls, inventory, use_measured=True, config_path=None):
        """按配置构建。

        inventory: {motor_id: {'joint': 'joint1', ...}}，来自 config.load_config()。
        限位来源优先级（取保守交集）：官方参考 ∩ 实测 joint_ranges ∩ 标定文件。
        方向/偏移来源：标定文件 joint_calibration.json；缺省 direction=+1, offset=0。
        """
        config_dir = Path(config_path) if config_path else _config_dir()
        reference = _load_json(config_dir / 'openarm_v2_reference.json') or {}
        ref_joints = reference.get('joints', {})
        # joint 名 -> 官方限位
        ref_by_name = {name: (j.get('lower_rad'), j.get('upper_rad'))
                       for name, j in ref_joints.items()}

        measured = _load_json(config_dir / 'joint_ranges.json') if use_measured else None
        meas_joints = (measured or {}).get('joints', {})

        calib = _load_json(config_dir / 'joint_calibration.json') or {}
        calib_joints = calib.get('joints', {})

        specs = []
        for motor_id, row in inventory.items():
            joint_name = row.get('joint')
            base_lo, base_hi = ref_by_name.get(joint_name, (None, None))

            meas = meas_joints.get(str(motor_id))
            meas_lo = meas.get('min_rad') if meas else None
            meas_hi = meas.get('max_rad') if meas else None

            lo, hi = _tighten(base_lo, base_hi, meas_lo, meas_hi)

            c = calib_joints.get(str(motor_id), {})
            direction = c.get('direction', 1)
            offset = c.get('offset_rad', 0.0)
            # 标定文件可显式覆盖限位（取更保守）
            lo, hi = _tighten(lo, hi, c.get('lower_rad'), c.get('upper_rad'))

            specs.append(JointSpec(motor_id, direction, offset, lo, hi,
                                   name=joint_name or f'motor{motor_id}'))
        return cls(specs)
