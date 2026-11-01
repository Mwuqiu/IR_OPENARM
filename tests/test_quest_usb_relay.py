import importlib.util
import json
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('quest_usb_relay', Path(__file__).resolve().parents[1]/'sim/quest_usb_relay.py')
relay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(relay)


class UsbStreamTests(unittest.TestCase):
    def test_every_split_preserves_packets_and_invalid_tracking(self):
        values = [{'t': 1, 'v': 0, 'vl': 1, 'vr': 2, 'lg': .8},
                  {'t': 2, 'v': 2, 'lc': {'x': 1}, 'note': 'brace } in string'}]
        raw = b'\n'.join(json.dumps(p).encode() for p in values)
        for cut in range(len(raw)+1):
            stream = relay.JsonStream()
            out = stream.feed(raw[:cut]) + stream.feed(raw[cut:])
            self.assertEqual([json.loads(p) for p in out], values)

    def test_garbage_and_unbounded_partial_frame_rejected(self):
        for raw in [b'adb: device offline', b'{'+b' '*65536, b'{"action":"vr"}']:
            with self.assertRaises(ValueError):
                relay.JsonStream().feed(raw)


if __name__ == '__main__':
    unittest.main()
