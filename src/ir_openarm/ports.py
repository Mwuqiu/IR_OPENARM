"""Resolve a friendly device alias by USB identity without opening any port."""
import json
from pathlib import Path

from serial.tools import list_ports

from .paths import config_dir


def resolve_port(name=None, ports=None, config_path=None):
    if config_path is None:
        config_path = config_dir() / 'serial_aliases.json'
    if name and (name.startswith('/') or name.upper().startswith('COM')):
        return name  # Preserve explicit paths and integration-test serial ports.
    config = json.loads(Path(config_path).read_text())
    alias = config['default'] if name in (None, 'auto') else name
    identity = config['devices'].get(alias)
    if identity is None:
        raise ValueError(f'未知串口别名 {alias!r}，见 {config_path}')
    candidates = list(list_ports.comports()) if ports is None else list(ports)
    matches = [p.device for p in candidates
               if p.vid == identity['vid'] and p.pid == identity['pid']
               and p.serial_number == identity['serial_number']]
    if len(matches) != 1:
        raise ValueError(f'设备 {alias} 匹配到 {len(matches)} 个串口，拒绝猜测。请检查 USB-CAN 连接或显式指定 --port。')
    return matches[0]


def resolve_dual_ports(config, ports):
    """Validate both identities before opening either port; never guess by order."""
    result = {}
    for side in ('left', 'right'):
        identity = config['arms'][side]
        keys = ('vid', 'pid', 'serial_number', 'location')
        if any(identity.get(k) is None for k in keys):
            raise ValueError(f'{side}: USB标识不完整，需包含location')
        matches = [p for p in ports if all(getattr(p, k, None) == identity[k] for k in keys)]
        if len(matches) != 1:
            raise ValueError(f'{side}: USB身份匹配到{len(matches)}个设备，未打开串口；请重新核对接线与配置')
        p = matches[0]
        result[side] = {'device': p.device, **{k: getattr(p, k) for k in keys}}
    if result['left']['device'] == result['right']['device']:
        raise ValueError('左右臂指向同一串口，拒绝连接')
    return result


def resolve_identity_port(name, identity, ports, taken=()):
    """One adapter by USB identity (vid/pid/location, serial if given); refuse
    ambiguity and refuse a port already owned by another device (e.g. an arm)."""
    keys = [k for k in ('vid', 'pid', 'serial_number', 'location') if identity.get(k) is not None]
    if not {'vid', 'pid', 'location'} <= set(keys):
        raise ValueError(f'{name}: USB标识不完整，需包含 vid/pid/location')
    matches = [p for p in ports if all(getattr(p, k, None) == identity[k] for k in keys)]
    if len(matches) != 1:
        seen = '；'.join(f'{p.device} location={getattr(p, "location", None)}' for p in ports if getattr(p, 'vid', None))
        raise ValueError(f'{name}: USB身份匹配到{len(matches)}个设备，未打开串口。当前 USB 串口：{seen or "无"}')
    p = matches[0]
    if p.device in taken:
        raise ValueError(f'{name}: {p.device} 已被其他设备占用（例如机械臂），拒绝连接')
    return {'device': p.device, **{k: getattr(p, k, None) for k in ('vid', 'pid', 'serial_number', 'location')}}
