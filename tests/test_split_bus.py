import unittest
from types import SimpleNamespace

from ir_openarm.ports import resolve_dual_ports
from ir_openarm.split_bus import SplitBus


class FakeBus:
    def __init__(self, name, log, fail_exit=False):
        self.name, self.log, self.fail_exit = name, log, fail_exit
        self.known = {}
        self.controller = f'controller-{name}'
        self.status_poll_interval_s = .002

    def __enter__(self):
        self.log.append((self.name, 'open'));return self

    def __exit__(self, *exc):
        self.log.append((self.name, 'close'))
        if self.fail_exit:raise OSError('close failed')

    def __getattr__(self, method):
        def call(motor_id, *args, **kwargs):
            self.log.append((self.name, method, motor_id, *args))
            return (self.name, method, motor_id)
        return call


def port(location, device):
    return SimpleNamespace(device=device, vid=1, pid=2, serial_number='S', location=location)


class SplitBusTests(unittest.TestCase):
    def setUp(self):
        self.log = []
        self.a, self.b = FakeBus('a', self.log), FakeBus('b', self.log)
        self.bus = SplitBus([(self.a, {3, 4, 5, 6, 7, 8}), (self.b, [1, 2])])

    def test_every_call_goes_to_the_adapter_owning_that_motor(self):
        for method in ('status', 'inspect', 'enable', 'disable', 'read_param', 'verify_model_limits', '_motor'):
            self.assertEqual(getattr(self.bus, method)(2)[0], 'b', method)
            self.assertEqual(getattr(self.bus, method)(8)[0], 'a', method)
        self.bus.control_mit(1, 10., 1., .5, dq=0., tau=.2)
        self.assertEqual(self.log[-1], ('b', 'control_mit', 1, 10., 1., .5))

    def test_unassigned_or_doubly_assigned_motor_is_refused(self):
        with self.assertRaises(ValueError):
            SplitBus([(self.a, {1, 2}), (self.b, {2, 3})])
        with self.assertRaises(ValueError):
            SplitBus([(self.a, {1}), (self.b, set())])
        with self.assertRaises(ValueError):
            SplitBus([(self.a, {1}), (self.b, {2})]).disable(3)

    def test_known_merges_only_owned_ids(self):
        self.a.known = {3: 'x', 1: 'stray'}
        self.b.known = {1: 'y'}
        self.assertEqual(self.bus.known, {3: 'x', 1: 'y'})

    def test_all_adapters_close_even_if_one_close_fails(self):
        self.b.fail_exit = True
        with self.assertRaises(OSError):
            with self.bus:
                pass
        self.assertIn(('a', 'close'), self.log)
        self.assertIn(('b', 'close'), self.log)

    def test_poll_interval_applies_to_all(self):
        self.bus.status_poll_interval_s = .001
        self.assertEqual((self.a.status_poll_interval_s, self.b.status_poll_interval_s), (.001, .001))


class SplitPortTests(unittest.TestCase):
    ident = lambda self, loc, **more: {'vid': 1, 'pid': 2, 'serial_number': 'S', 'location': loc, **more}
    ports = [port('L', '/dev/l'), port('R', '/dev/r'), port('X', '/dev/x')]

    def config(self, extra):
        return {'arms': {'left': self.ident('L'), 'right': self.ident('R', extra=extra)}}

    def test_extra_adapter_resolved_by_identity(self):
        got = resolve_dual_ports(self.config([self.ident('X', ids=[2, 1])]), self.ports)
        self.assertEqual(got['right']['device'], '/dev/r')
        self.assertEqual([(e['device'], e['ids']) for e in got['right']['extra']], [('/dev/x', [1, 2])])
        self.assertNotIn('extra', got['left'])

    def test_extra_must_not_reuse_an_arm_adapter_or_be_missing(self):
        for location in ('L', 'R', 'missing'):
            with self.assertRaises(ValueError):
                resolve_dual_ports(self.config([self.ident(location, ids=[1, 2])]), self.ports)

    def test_bad_id_lists_refused(self):
        for ids in ([], [0], [9], [1, 1], 'x', list(range(1, 9))):
            with self.assertRaises(ValueError):
                resolve_dual_ports(self.config([self.ident('X', ids=ids)]), self.ports)


if __name__ == '__main__':
    unittest.main()
