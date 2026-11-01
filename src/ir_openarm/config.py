"""Robot hardware inventory; type of motor 8 must be confirmed before motion."""
import json

from .paths import config_dir


def load_config(path=None):
    config_path = path or (config_dir() / 'robot.json')
    with open(config_path, encoding='utf-8') as file:
        data = json.load(file)
    motors = {row['id']: row for row in data['motors']}
    if set(motors) != set(range(1, 9)):
        raise ValueError('robot.json 必须定义 ID 1–8')
    master_ids = {row['master_id'] for row in motors.values()}
    if len(master_ids) != 8:
        raise ValueError('robot.json 中 Master ID 重复')
    # Master ID 必须与所有 ESC ID（Slave ID）不相交：冲突会让反馈帧错接到
    # 别的电机对象，同时该电机的控制命令被静默丢弃。
    overlap = master_ids & set(motors)
    if overlap:
        raise ValueError(f'robot.json 中 Master ID 与电机 ID 冲突：{sorted(overlap)}')
    return data, motors
