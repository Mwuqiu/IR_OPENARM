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
