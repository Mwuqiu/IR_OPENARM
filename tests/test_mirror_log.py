import unittest
from sim.dual_readonly_mirror import parse_snapshot


def frame(state=0):
    return '更新时间：2026-10-24 00:22:00.123\n'+''.join(f'0x{i:04x} {i+16} {i*1.2:.3f} 0.000 {state}  角度读取成功\n' for i in range(1,9))

class MirrorLogTests(unittest.TestCase):
    def test_partial_tail_never_mixes_frames(self):
        snapshot=parse_snapshot(frame()+'更新时间：2026-10-24 00:22:01.123\n0x0001 17 99.0 0.0 0  角度读取成功\n')
        self.assertAlmostEqual(snapshot['degrees'][1],1.2)
        self.assertTrue(snapshot['disabled'])
    def test_enabled_and_no_complete_sample(self):
        self.assertFalse(parse_snapshot(frame(1))['disabled'])
        self.assertIsNone(parse_snapshot('更新时间：2026-10-24 00:22:00.123\n'))

if __name__=='__main__':unittest.main()
