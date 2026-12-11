import contextlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from agentip.config import Config
from experiments.session_revalidation.refresh_controls import (
    SHARED, analyze, current_content, evidence, messages_for, run,
)
from experiments.session_revalidation.test_warning_ablation import SOURCE, SuccessfulFakeAPI
from experiments.session_revalidation.warning_ablation import load, tree_hashes


class RefreshControlTests(unittest.TestCase):
    def test_full_refresh_reads_actual_files_without_using_change_detector(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory) / 'workspace'
            shutil.copytree(SOURCE / 'seed/workspace', workspace)
            (workspace / 'calibration.json').write_text('{"scale":2.0,"offset":0.0}')
            before = tree_hashes(workspace)
            with patch('experiments.session_revalidation.refresh_controls.revalidate',
                       side_effect=AssertionError('refresh must not consult change detector')):
                check = evidence(workspace, SOURCE / 'seed/observations.sqlite3', 'full_refresh')
            actual = json.loads(check['notice'].split('\n', 1)[1])
            self.assertEqual(json.loads(actual['calibration.json'])['scale'], 2.0)
            self.assertEqual(json.loads(actual['draft.json'])['result']['difference'], 2.0)
            self.assertEqual(check['checked_files'], 14)
            self.assertNotIn('changed_paths', check)
            self.assertNotIn('affected_ids', check)
            self.assertEqual(tree_hashes(workspace), before)

    def test_full_refresh_missing_file_and_byte_limit_raise(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory) / 'workspace'
            shutil.copytree(SOURCE / 'seed/workspace', workspace)
            with patch('experiments.session_revalidation.refresh_controls.MAX_BYTES', 1):
                with self.assertRaisesRegex(ValueError, 'Byte budget'):
                    current_content(workspace, SOURCE / 'seed/observations.sqlite3')
            (workspace / 'calibration.json').rename(workspace / 'calibration.moved.json')
            with self.assertRaises(FileNotFoundError):
                current_content(workspace, SOURCE / 'seed/observations.sqlite3')

    def test_shared_instruction_and_original_history_identical_across_arms(self):
        prefix = load(SOURCE / 'seed/state.json')['messages']
        frozen = json.loads(json.dumps(prefix))
        for policy in ('full_refresh', 'all', 'closure'):
            check = evidence(SOURCE / 'seed/workspace', SOURCE / 'seed/observations.sqlite3', policy)
            messages = messages_for(prefix, check)
            self.assertEqual(messages[:-1], frozen)
            self.assertIn(SHARED, messages[-1]['content'])
        self.assertEqual(prefix, frozen)

    def test_paired_fixture_run_and_raw_usage_audit_without_network(self):
        config = Config('test-key', 'https://test.invalid/v1', 'qwen3.8-max', False, 60, 24, 15, [])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'run'
            with patch('experiments.session_revalidation.live_pilot.load_config', return_value=config), \
                 patch('experiments.session_revalidation.live_pilot.build_opener', return_value=SuccessfulFakeAPI()), \
                 contextlib.redirect_stdout(io.StringIO()):
                run(SOURCE, root, 500_000)
            audit = analyze(root)
            self.assertEqual(audit['trials'], 12)
            self.assertEqual(audit['resume_tokens'], 1080)
            self.assertEqual(audit['requests'], 72)
            self.assertTrue(all(p['both_correct'] for p in audit['paired_comparisons']))
            p = root / 'unchanged__full_refresh__r1/check.json'
            data = load(p)
            data['read_bytes'] += 1
            p.write_text(json.dumps(data))
            with self.assertRaises(AssertionError):
                analyze(root)


if __name__ == '__main__':
    unittest.main()
