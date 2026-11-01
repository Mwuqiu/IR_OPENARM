"""Robot hardware inventory; type of motor 8 must be confirmed before motion."""
import json
from pathlib import Path

CONFIG_PATH = Path(__file__).resolve().parents[1] / 'config' / 'robot.json'


def load_config():
    with CONFIG_PATH.open(encoding='utf-8') as file:
        data = json.load(file)
    motors = {row['id']: row for row in data['motors']}
    if set(motors) != set(range(1, 9)):
        raise ValueError('robot.json 必须定义 ID 1–8')
    if len({row['master_id'] for row in motors.values()}) != 8:
        raise ValueError('robot.json 中 Master ID 重复')
    return data, motors
