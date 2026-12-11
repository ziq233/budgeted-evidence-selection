import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from experiments.session_revalidation import core
from experiments.session_revalidation.budget_selection import (
    check_plan, plan, revalidate_budget,
)


class BudgetSelectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.workspace = self.root / 'workspace'
        self.workspace.mkdir()
        self.index = self.root / 'index.sqlite3'
        self.recorder = core.Recorder(self.workspace, self.index)
        (self.workspace / 'input.txt').write_text('old')
        (self.workspace / 'producer.py').write_text(
            "from pathlib import Path\nPath('out.txt').write_text(Path('input.txt').read_text())\n")

    def tearDown(self):
        self.recorder.close()
        self.temp.cleanup()

    def produce(self):
        prepared = self.recorder.prepare_python('producer.py')
        subprocess.run([sys.executable, '-I', '-B', 'producer.py'], cwd=self.workspace, check=True)
        return self.recorder.finish_python(prepared)

    def interleaved(self):
        self.produce()
        for number in range(10):
            name = f'note{number}.txt'
            (self.workspace / name).write_text('unrelated')
            self.recorder.read(name)
        self.recorder.read('out.txt')

    def test_equal_file_cap_never_expands_or_silently_truncates_closure(self):
        self.interleaved()
        (self.workspace / 'input.txt').write_text('new')
        for policy in ('closure', 'tail_budget', 'recent_files'):
            result = revalidate_budget(self.workspace, self.index, policy, 3, window=1)
            self.assertLessEqual(result['checked_files'], 3)
            self.assertEqual(result['budget']['limit'], 3)
            self.assertEqual(result['budget']['used'], result['checked_files'])
            self.assertEqual(result['changed_paths'], ['input.txt'] if policy == 'closure' else [])
        for policy in ('all', 'closure'):
            with self.assertRaisesRegex(ValueError, 'File budget exceeded'):
                plan(self.index, policy, 2, window=1)

    def test_closure_and_all_exactly_match_original_detector(self):
        self.interleaved()
        (self.workspace / 'input.txt').write_text('new')
        for policy in ('closure', 'all'):
            original = core.revalidate(self.workspace, self.index, policy, window=1)
            actual = revalidate_budget(self.workspace, self.index, policy, 128, window=1)
            for key in original:
                if key != 'elapsed_ms':
                    self.assertEqual(actual[key], original[key], key)

    def test_recent_files_uses_last_observation_then_path_ties(self):
        self.produce()
        selected = plan(self.index, 'recent_files', 1)
        self.assertEqual(selected['selected_paths'], ['input.txt'])
        self.assertEqual(selected['partial_event_ids'], [1])
        self.recorder.read('producer.py')
        selected = plan(self.index, 'recent_files', 2)
        self.assertEqual(selected['selected_paths'], ['input.txt', 'producer.py'])
        self.assertEqual(selected['selected_ids'], [1, 2])
        self.assertEqual(selected['seed_ids'], [1, 2])
        (self.workspace / 'out.txt').write_text('unselected change')
        actual = check_plan(self.workspace, self.index, selected)
        self.assertEqual(actual['changed_paths'], [])
        self.assertTrue(actual['selection_metadata']['includes_partial_events'])
        self.assertNotIn('out.txt', actual['selected_paths'])
        self.assertIn('Objects outside this scope remain unchecked.', actual['notice'])

    def test_tail_keeps_whole_suffix_and_stops_at_first_nonfitting_event(self):
        self.recorder.read('input.txt')
        self.produce()
        self.recorder.read('out.txt')
        actual = plan(self.index, 'tail_budget', 2)
        self.assertEqual(actual['selected_ids'], [3])
        self.assertEqual(actual['selected_paths'], ['out.txt'])
        self.assertEqual(actual['partial_event_ids'], [])
        self.assertEqual(actual['selection_metadata']['event_rows_read'], 2)
        # The newest complete event can be infeasible; this means zero coverage.
        self.produce()
        empty = revalidate_budget(self.workspace, self.index, 'tail_budget', 2)
        self.assertEqual(empty['selected_ids'], [])
        self.assertEqual(empty['checked_files'], 0)
        self.assertIn('Checked 0 files from 0/4 observations', empty['notice'])

    def test_plan_never_reads_current_files_and_roundtrips_json(self):
        self.interleaved()
        with patch.object(core, 'snapshots', side_effect=AssertionError('current file read')), \
             patch.object(Path, 'read_bytes', side_effect=AssertionError('current file read')), \
             patch.object(Path, 'read_text', side_effect=AssertionError('current file read')):
            selections = [plan(self.index, policy, 128, window=1)
                          for policy in ('all', 'closure', 'tail_budget', 'recent_files')]
        for selection in selections:
            serialized = json.loads(json.dumps(selection))
            self.assertEqual(serialized, selection)
            self.assertGreater(selection['selection_metadata']['sql_queries'], 0)
            self.assertGreater(selection['selection_metadata']['fact_entries_read'], 0)
            with patch.object(core, 'snapshots', wraps=core.snapshots) as snapshot:
                check_plan(self.workspace, self.index, serialized)
                snapshot.assert_called_once_with(self.workspace, selection['selected_paths'])

    def test_indexes_are_readonly_closed_on_success_and_error_and_unchanged(self):
        self.interleaved()
        before = hashlib.sha256(self.index.read_bytes()).hexdigest()
        connections = []
        connect = sqlite3.connect

        def observed_connect(*args, **kwargs):
            self.assertTrue(args[0].endswith('?mode=ro'))
            self.assertTrue(kwargs.get('uri'))
            connection = connect(*args, **kwargs)
            connections.append(connection)
            return connection

        with patch('experiments.session_revalidation.budget_selection.sqlite3.connect', observed_connect):
            revalidate_budget(self.workspace, self.index, 'closure', 3, window=1)
            with self.assertRaisesRegex(ValueError, 'File budget'):
                plan(self.index, 'closure', 2, window=1)
        self.assertEqual(len(connections), 3)
        for connection in connections:
            with self.assertRaises(sqlite3.ProgrammingError):
                connection.execute('SELECT 1')
        self.assertEqual(hashlib.sha256(self.index.read_bytes()).hexdigest(), before)
        with self.assertRaises(sqlite3.OperationalError):
            plan(self.root / 'absent.sqlite3', 'all', 128)
        self.assertFalse((self.root / 'absent.sqlite3').exists())

    def test_hard_event_limit_is_not_silently_clipped(self):
        for _ in range(core.MAX_EVENTS + 1):
            self.recorder.read('input.txt')
        for policy in ('all', 'recent_files', 'tail_budget', 'closure'):
            with self.assertRaisesRegex(ValueError, 'Event budget exceeded'):
                plan(self.index, policy, 128, window=core.MAX_EVENTS + 1)
        self.assertEqual(plan(self.index, 'closure', 1, window=1)['selected_ids'], [257])

    def test_invalid_caps_and_hard_byte_limit_raise(self):
        self.recorder.read('input.txt')
        for cap in (0, -1, 129, True, 1.0):
            with self.assertRaises(ValueError):
                plan(self.index, 'recent_files', cap)
        with patch.object(core, 'MAX_BYTES', 2):
            with self.assertRaisesRegex(ValueError, 'Byte budget exceeded'):
                revalidate_budget(self.workspace, self.index, 'recent_files', 1)

    def test_plan_tampering_and_stale_index_are_rejected_before_snapshot(self):
        self.produce()
        selection = plan(self.index, 'all', 3)
        tampered = json.loads(json.dumps(selection))
        tampered['records']['1']['input.txt']['sha256'] = 'incorrect'
        with patch.object(core, 'snapshots', side_effect=AssertionError('must verify first')):
            with self.assertRaisesRegex(ValueError, 'facts do not match'):
                check_plan(self.workspace, self.index, tampered)
        self.recorder.read('out.txt')
        with patch.object(core, 'snapshots', side_effect=AssertionError('must verify first')):
            with self.assertRaisesRegex(ValueError, 'Index changed'):
                check_plan(self.workspace, self.index, selection)

    def test_omitted_whole_event_is_rejected_for_every_policy(self):
        self.produce()
        self.recorder.read('out.txt')
        for policy in ('all', 'closure', 'tail_budget', 'recent_files'):
            selection = plan(self.index, policy, 3, window=1)
            # Keep internally consistent keys and facts while omitting the old
            # producer. A fact-only check would accept this incomplete scope.
            selection['selected_ids'].remove(1)
            selection['seed_ids'] = [seq for seq in selection['seed_ids'] if seq != 1]
            del selection['records']['1']
            del selection['edges']['1']
            selection['selected_paths'] = sorted({
                path for facts in selection['records'].values() for path in facts})
            selection['partial_event_ids'] = [
                seq for seq in selection['partial_event_ids'] if seq != 1]
            with patch.object(core, 'snapshots', side_effect=AssertionError('must verify first')):
                with self.assertRaisesRegex(ValueError, 'scope does not match policy'):
                    check_plan(self.workspace, self.index, selection)

    def test_verification_accounts_for_canonical_metadata_reselection(self):
        self.interleaved()
        for policy in ('all', 'closure', 'tail_budget', 'recent_files'):
            selected = plan(self.index, policy, 128, window=1)
            result = check_plan(self.workspace, self.index, selected)
            self.assertEqual(result['selection_metadata']['verification'],
                             selected['selection_metadata'])


if __name__ == '__main__':
    unittest.main()
