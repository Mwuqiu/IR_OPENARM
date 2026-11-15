import contextlib
import io
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from ir_openarm.autotune import AutoTuneProgram, metrics, trajectory
from ir_openarm.identification import IdentificationSession, collect, settings
from tests.test_identification import SyntheticBus


def offline_plant():
    """Synthetic inertial joint with damping and an unmodelled gravity residual."""
    config = settings()
    program = AutoTuneProgram(config)
    session = IdentificationSession(SyntheticBus(), config)
    start = {1: 0., 2: -.5, 3: 0., 4: .6, 5: 0., 6: 0., 7: .15}
    program.prepare(session, start)
    q, dq = start[4], 0.
    with contextlib.redirect_stdout(io.StringIO()):
        for t in np.arange(0, program.duration_s+1/30, 1/30):
            targets, speeds = program.step(session, {}, start, float(t))
            if program.finished:
                break
            program.observe(float(t), 'record', {'4': {
                'q_rad': q, 'dq_rad_s': dq, 'target_rad': targets[4],
                'target_velocity_rad_s': speeds[4], 'command_estimate_nm': 0.4}})
            for _ in range(10):
                torque = session.kp[4]*(targets[4]-q)+session.kd[4]*(speeds[4]-dq)
                acceleration = (torque-.4-.4*dq)/.5
                dq += acceleration/300
                q += dq/300
    return program, session, start


class AutoTuneTests(unittest.TestCase):
    def test_trajectory_both_directions_starts_and_ends_at_rest(self):
        for t in (0, 6, 12):
            q, dq = trajectory(t, math.radians(3), 12)
            self.assertAlmostEqual(q, 0.)
            self.assertAlmostEqual(dq, 0.)
        self.assertAlmostEqual(math.degrees(trajectory(3, math.radians(3), 12)[0]), 3)
        self.assertAlmostEqual(math.degrees(trajectory(9, math.radians(3), 12)[0]), -3)

    def test_search_on_inertial_plant_and_held_out_retest(self):
        program, session, start = offline_plant()
        result = program.report()
        self.assertEqual(len(result['results']), 7)
        self.assertEqual(result['status'], 'local_candidate')
        self.assertFalse(result['auto_applied'])
        self.assertLess(result['results'][6]['metrics']['rms_deg'], result['results'][5]['metrics']['rms_deg'])
        self.assertEqual((session.kp[4], session.kd[4]), program.base)
        for i in (1, 2, 3, 5, 6, 7):
            self.assertEqual(session.kp[i], program.config['kp'][i-1])
        self.assertEqual(program.config, settings())

    def test_incomplete_search_never_recommends(self):
        with self.assertRaises(ValueError):
            AutoTuneProgram(settings()).report()

    def test_bad_retest_keeps_baseline(self):
        program, _, _ = offline_plant()
        program.results[6]['metrics']['rms_deg'] = 100.
        result = program.report()
        self.assertEqual(result['status'], 'keep_baseline')
        self.assertEqual(result['candidate_config'], settings())

    def test_prepare_checks_negative_excursion_before_enable(self):
        bus = SyntheticBus()
        config = settings()
        session = IdentificationSession(bus, config)
        start = dict(bus.positions)
        start[4] = math.radians(-20)   # below the re-taught J4 lower stop
        with self.assertRaises(ValueError):
            AutoTuneProgram(config).prepare(session, start)
        self.assertFalse(bus.enabled)
        self.assertFalse(bus.commands)

    def test_timing_gap_disqualifies_data(self):
        samples = [{'t': float(t), 'q': 0., 'target': 0., 'dq': 0., 'target_dq': 0., 'torque': 0.}
                   for t in np.arange(0, 14, 1/30) if not 5 < t < 5.5]
        with self.assertRaisesRegex(ValueError, '采样不完整'):
            metrics(samples, 12, 30)

    def test_program_failure_disables_all_axes_and_marks_incomplete(self):
        bus = SyntheticBus()
        config = settings()
        config.update(ramp_s=.001, settle_s=.001)
        session = IdentificationSession(bus, config)
        program = SimpleNamespace(duration_s=.05, prepare=lambda *a: None,
                                  description=lambda: {'name': 'fault injection'}, observe=lambda *a: None)
        def fail(*args):
            raise RuntimeError('injected program failure')
        program.step = fail
        # Keep input waiter blocked until the collector has faulted and cleaned up.
        import threading
        done = threading.Event()
        count = []
        def confirm():
            if not count:
                count.append(True)
                return ''
            done.wait(2)
            raise EOFError()
        real_sleep = __import__('time').sleep
        def fast_countdown(seconds):
            if seconds < 1:
                real_sleep(seconds)
        with tempfile.TemporaryDirectory() as tmp, patch('builtins.input', side_effect=confirm), \
                patch('ir_openarm.identification.time.sleep', side_effect=fast_countdown), \
                contextlib.redirect_stdout(io.StringIO()):
            path = Path(tmp)/'fault.jsonl'
            try:
                with self.assertRaisesRegex(RuntimeError, 'injected program failure'):
                    collect(session, path, 'autotune', 'test', 'validation', 'none', program=program)
            finally:
                done.set()
            end = json.loads(path.read_text().splitlines()[-1])
            self.assertFalse(end['complete'])
            self.assertTrue(end['disabled_confirmed'])
            self.assertEqual(set(bus.disables), set(range(1, 8)))
            self.assertFalse(bus.enabled)


if __name__ == '__main__':
    unittest.main()
