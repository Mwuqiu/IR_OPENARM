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
    if len({row['master_id'] for row in motors.values()}) != 8:
        raise ValueError('robot.json 中 Master ID 重复')
    return data, motors
