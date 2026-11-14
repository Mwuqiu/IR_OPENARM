"""Run the browser-side Node tests (tests/*.cjs) inside the standard unittest run.

They cover sim/vr.js and sim/vr_panel.js. Before this hook they only ran via
scripts/lab_offline_check.py and silently went stale when vr.js changed.
"""
from pathlib import Path
import shutil
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[1]
NODE = shutil.which('node')


@unittest.skipIf(NODE is None, 'node not installed')
class BrowserScriptTests(unittest.TestCase):
    def test_all_cjs_scripts_pass(self):
        scripts = sorted((ROOT / 'tests').glob('*.cjs'))
        self.assertTrue(scripts)
        for script in scripts:
            with self.subTest(script=script.name):
                run = subprocess.run([NODE, str(script)], cwd=ROOT, capture_output=True, text=True, timeout=120)
                self.assertEqual(run.returncode, 0, f'{script.name}\n{run.stdout[-2000:]}\n{run.stderr[-2000:]}')

    def test_vr_js_syntax(self):
        run = subprocess.run([NODE, '--check', str(ROOT / 'sim/vr.js')], capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == '__main__':
    unittest.main()
