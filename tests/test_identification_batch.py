import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ir_openarm.cli.identify_arm import collect_batch
from ir_openarm.identification import PosePreparationError
from types import SimpleNamespace


class BatchTests(unittest.TestCase):
    def test_seven_runs_have_isolated_paths_and_correct_splits(self):
        with tempfile.TemporaryDirectory() as tmp, patch('builtins.input', return_value=''), patch('ir_openarm.cli.identify_arm.collect') as collect, contextlib.redirect_stdout(io.StringIO()):
            directory = Path(tmp)/'batch'
            collect_batch(object(), directory, 'fixed load')
            self.assertEqual(collect.call_count, 7)
            calls = [c.args for c in collect.call_args_list]
            self.assertEqual([c[4] for c in calls], ['train']*5 + ['validation']*2)
            self.assertEqual(len({c[1] for c in calls}), 7)
            self.assertTrue(all(c[5] == 'fixed load' for c in calls))
            self.assertTrue(json.loads((directory/'batch.json').read_text())['complete'])

    def test_failure_aborts_without_starting_next_pose(self):
        with tempfile.TemporaryDirectory() as tmp, patch('builtins.input', return_value=''), patch('ir_openarm.cli.identify_arm.collect', side_effect=[None, RuntimeError('disable unconfirmed')]) as collect, contextlib.redirect_stdout(io.StringIO()):
            directory = Path(tmp)/'batch'
            with self.assertRaises(RuntimeError):
                collect_batch(object(), directory, 'fixed load')
            self.assertEqual(collect.call_count, 2)
            state = json.loads((directory/'batch.json').read_text())
            self.assertFalse(state['complete'])
            self.assertEqual(state['completed'], ['pose01'])

    def test_pose_rejection_retries_same_label(self):
        with tempfile.TemporaryDirectory() as tmp, patch('builtins.input', return_value=''), patch('ir_openarm.cli.identify_arm.collect', side_effect=[PosePreparationError('J5 outside limits')] + [None]*7) as collect, contextlib.redirect_stdout(io.StringIO()):
            collect_batch(object(), Path(tmp)/'batch', 'fixed load')
            labels = [c.args[3] for c in collect.call_args_list]
            self.assertEqual(labels, ['pose01', 'pose01', 'pose02', 'pose03', 'pose04', 'pose05', 'check01', 'check02'])

    def test_resume_skips_completed_poses(self):
        with tempfile.TemporaryDirectory() as tmp, patch('builtins.input', return_value=''), patch('ir_openarm.cli.identify_arm.collect') as collect, contextlib.redirect_stdout(io.StringIO()):
            directory=Path(tmp)
            (directory/'batch.json').write_text(json.dumps({'load_note':'fixed load', 'complete':False, 'completed':['pose01','pose02']}))
            config={'side':'left'}
            run={'meta':{'files':{},'side':'left','config':config}}
            with patch('ir_openarm.identification_fit.load_runs', return_value=[run,run]):
                collect_batch(SimpleNamespace(config=config),directory,'fixed load',resume=True)
            self.assertEqual(collect.call_count,5)
            self.assertEqual(collect.call_args_list[0].args[3],'pose03')
