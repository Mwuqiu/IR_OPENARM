"""运动规划小工具：平滑"移动到起始位"（approach）。

真机运动前，先从当前实际位置慢速、限幅地走到预定轨迹的起点，再无缝衔接主轨迹。
半余弦插值保证两端速度为 0（无冲击），时长按"最大角距离 ÷ 限定慢速"自动算，
再远也是慢速。纯计算，不碰串口，便于单元测试与复用。
"""
import math


class Approach:
    """从 start_pose 到 target_pose 的半余弦同步插值（所有轴同时到位）。

    start_pose / target_pose: {motor_id: 关节角 rad}。
    max_speed_deg_s: 任意轴的最大角速度上限（度/秒），据此定总时长。
    min_duration: 时长下限，避免距离很小时时间过短（秒）。
    """

    def __init__(self, start_pose, target_pose, max_speed_deg_s=8.0, min_duration=1.0):
        if set(start_pose) != set(target_pose):
            raise ValueError(
                f'Approach 的 start/target 轴集合不一致：'
                f'start={sorted(start_pose)} target={sorted(target_pose)}')
        self.start = dict(start_pose)
        self.target = dict(target_pose)
        self.ids = tuple(start_pose)
        max_dist = max((abs(target_pose[i] - start_pose[i]) for i in self.ids), default=0.0)
        # 半余弦峰值速度 = 距离 * pi / (2*T)；令峰值 = max_speed，解出 T
        v = math.radians(max_speed_deg_s)
        self.duration = max(min_duration, math.pi * max_dist / (2 * v)) if max_dist > 1e-6 \
            else min_duration

    def at(self, t):
        """返回 (pos, vel)：t 时刻各轴目标角与角速度（dict）。t>=duration 时到位、速度 0。"""
        T = self.duration
        if t >= T:
            return dict(self.target), {i: 0.0 for i in self.ids}
        blend = (1 - math.cos(math.pi * t / T)) / 2
        bdot = math.pi / (2 * T) * math.sin(math.pi * t / T)
        pos, vel = {}, {}
        for i in self.ids:
            delta = self.target[i] - self.start[i]
            pos[i] = self.start[i] + delta * blend
            vel[i] = delta * bdot
        return pos, vel

    def done(self, t):
        return t >= self.duration
