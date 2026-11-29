"""Which device sits on the shared USB-CAN adapter right now: right-arm J1/J2 or the lift?

Both hang on the same adapter (same USB serial, same port), so identity cannot tell them
apart; the answering motor IDs can. The right arm has J1 and J2 there (ID 1 and 2); the
lift is a single DM4310 at ID 1. Read-only: status-refresh frames only, nothing is enabled.
"""
import time

import serial

from .vendor.damiao.DM_CAN import MotorControl

BAUD = 921600


def probe_ids(port, ids=(1, 2), tries=3, baud=BAUD):
    """Motor IDs that answer on this adapter; OSError if the port cannot be opened."""
    found = set()
    with serial.Serial(port, baud, timeout=.03) as s:
        s.reset_input_buffer()
        for _ in range(tries):
            for mid in ids:
                frame = MotorControl.send_data_frame.copy()
                frame[13] = 0xff
                frame[14] = 0x07
                frame[21:29] = [mid, 0, 0xCC, 0, 0, 0, 0, 0]   # status refresh, changes nothing
                s.write(bytes(frame))
                time.sleep(.03)
                if s.read(200):
                    found.add(mid)
    return found


def classify_shared(found):
    """'right_split' (J1+J2), 'lift' (ID1 only), 'empty'; anything else is refused."""
    found = set(found)
    if found >= {1, 2}:
        return 'right_split'
    if found == {1}:
        return 'lift'
    if not found:
        return 'empty'
    raise ValueError(f'共用适配器上只有 ID {sorted(found)} 应答，无法判断是右臂 J1/J2 还是升降，请检查接线')


def detect_shared_role(port, **kw):
    return classify_shared(probe_ids(port, **kw))


def resolve_lift_port(lift_identity, ports_config, comports, detect=None):
    """Port of the lift. The lift may hang on the adapter the right arm's J1/J2 normally use,
    so the registered lift location is tried first, then each right-arm 'extra' adapter,
    and that adapter only counts as the lift when ONLY ID 1 answers. Never guesses."""
    from .ports import resolve_identity_port
    detect = detect or detect_shared_role
    try:
        return resolve_identity_port('升降', lift_identity, comports)
    except ValueError as first:
        error = first
    for extra in (ports_config.get('arms', {}).get('right', {}).get('extra') or []):
        try:
            port = resolve_identity_port('升降(共用适配器)', {**extra, 'serial_number': extra.get('serial_number')}, comports)
        except ValueError:
            continue
        role = detect(port['device'])
        if role == 'lift':
            return port
        if role == 'right_split':
            raise ValueError('共用适配器 %s 上 ID1、ID2 都应答：现在接的是右臂 J1/J2，不是升降' % port['location'])
    raise ValueError(f'{error}；共用适配器上也没有只应答 ID1 的升降，请检查接线')
