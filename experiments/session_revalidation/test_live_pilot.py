import json
from pathlib import Path
import tempfile
import unittest

from experiments.session_revalidation.core import Recorder, revalidate
from experiments.session_revalidation.live_pilot import RecordedTools, hash_bytes
from experiments.session_revalidation.research_task import SCRIPTS, create_workspace, evaluate


def tool_call(name, path):
    return {'function': {'name': name, 'arguments': json.dumps({'path': path})}}


class LivePilotTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.workspace = self.root / 'workspace'
        create_workspace(self.workspace)
        self.index = self.root / 'observations.sqlite3'
        self.recorder = Recorder(self.workspace, self.index)
        self.hashes = {s: hash_bytes((self.workspace / s).read_bytes()) for s in SCRIPTS}
        self.tools = RecordedTools(self.workspace, self.hashes, self.recorder)

    def tearDown(self):
        self.recorder.close()
        self.temp.cleanup()

    def draft(self):
        for script in list(SCRIPTS)[:4]:
            self.tools.execute(tool_call('run_python', script))

    def test_real_tool_content_and_recorded_observation_agree(self):
        result = self.tools.execute(tool_call('read_file', 'calibration.json'))
        facts = json.loads(self.recorder.db.execute('SELECT facts FROM events WHERE seq=1').fetchone()[0])
        self.assertEqual(hash_bytes(result['content'].encode()), facts['calibration.json']['sha256'])
        self.assertEqual(result['observation_id'], 1)

    def test_unchanged_pipeline_passes_independent_oracle(self):
        self.draft()
        self.assertEqual(revalidate(self.workspace, self.index, 'all')['changed_paths'], [])
        self.tools.execute(tool_call('run_python', '05_publish.py'))
        self.assertTrue(evaluate(self.workspace)['correct'])

    def test_stale_report_fails_and_recomputed_report_passes(self):
        self.draft()
        (self.workspace / 'calibration.json').write_text('{"scale": 2.0, "offset": 0.0}')
        tail = revalidate(self.workspace, self.index, 'tail', 1)
        closure = revalidate(self.workspace, self.index, 'closure', 1)
        self.assertEqual(tail['changed_paths'], [])
        self.assertEqual(closure['changed_paths'], ['calibration.json'])
        self.assertEqual(closure['affected_ids'], [1, 2, 3, 4])
        executor = RecordedTools(self.workspace, self.hashes)
        executor.execute(tool_call('run_python', '05_publish.py'))
        self.assertFalse(evaluate(self.workspace)['correct'])
        for script in SCRIPTS:
            executor.execute(tool_call('run_python', script))
        result = evaluate(self.workspace)
        self.assertTrue(result['correct'])
        self.assertEqual(result['actual']['difference'], 4.0)
        self.assertTrue(result['actual']['meets_threshold'])

    def test_modified_script_cannot_execute(self):
        (self.workspace / '01_calibrate.py').write_text('raise RuntimeError("changed")')
        with self.assertRaisesRegex(ValueError, 'unchanged fixture'):
            self.tools.execute(tool_call('run_python', '01_calibrate.py'))

    def test_bad_tool_path_cannot_access_outside_workspace(self):
        with self.assertRaises(ValueError):
            self.tools.execute(tool_call('read_file', '../observations.sqlite3'))


if __name__ == '__main__':
    unittest.main()
