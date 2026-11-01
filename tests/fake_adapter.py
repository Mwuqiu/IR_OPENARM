"""Simulated DaMiao serial adapter for integration tests of the vendored driver."""
import struct


class FakeSerial:
    instances = []
    offline = set()
    enabled = set()

    def __init__(self, port=None, baudrate=921600, timeout=.01, write_timeout=1, exclusive=True):
        self.port = port
        self.is_open = False
        self.pending = b''
        self.sent = []
        self.positions = {i: 40000 for i in range(1, 9)}
        self.enabled = set(self.__class__.enabled)
        self.offline = set(self.__class__.offline)
        self.__class__.instances.append(self)

    def open(self):
        self.is_open = True

    def close(self):
        self.is_open = False

    def reset_input_buffer(self):
        self.pending = b''

    def read_all(self):
        result, self.pending = self.pending, b''
        return result

    def _reply(self, master_id, data):
        self.pending += b'\xaa\x11\x08' + struct.pack('<I', master_id) + data + b'\x55'

    def write(self, wire):
        self.sent.append(wire)
        can_id = int.from_bytes(wire[13:15], 'little')
        data = wire[21:29]
        if can_id == 0x7FF:
            motor_id = int.from_bytes(data[:2], 'little')
            if motor_id in self.offline:
                return len(wire)
            if data[2] == 0x33:
                register = data[3]
                value = {7: motor_id + 0x10, 8: motor_id, 10: 1}.get(register)
                limits = {21: 12.5, 22: 30.0, 23: 10.0}
                packed = (struct.pack('<f', limits[register]) if register in limits else
                          struct.pack('<I', value))
                self._reply(motor_id + 0x10, struct.pack('<HBB', motor_id, 0x33, register) + packed)
            elif data[2] == 0xCC:
                self._status(motor_id)
        elif can_id in range(1, 9) and can_id not in self.offline:
            if data == bytes([255] * 7 + [0xFC]):
                self.enabled.add(can_id)
            elif data == bytes([255] * 7 + [0xFD]):
                self.enabled.discard(can_id)
            elif data == bytes([255] * 7 + [0xFE]):
                self.positions[can_id] = 32768
            else:
                self.positions[can_id] = int.from_bytes(data[:2], 'big')
            self._status(can_id)
        return len(wire)

    def _status(self, motor_id):
        state = 1 if motor_id in self.enabled else 0
        data = bytes([state << 4 | motor_id]) + self.positions[motor_id].to_bytes(2, 'big') + bytes(5)
        self._reply(motor_id + 0x10, data)
