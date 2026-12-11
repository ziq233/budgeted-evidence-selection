"""Counterexamples for bounded goal selection and a genuine pause baseline.

The fixtures execute ordinary pathlib scripts through Recorder. Fingerprint
spies delegate to the real reader; no business results or model calls are mocked.
"""
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from experiments.session_revalidation import core, pause_checkpoint
from experiments.session_revalidation.core import Recorder, revalidate
from experiments.session_revalidation.pause_checkpoint import (
    capture_pause, check_pause, plan_goals,
)


class PauseCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()
        self.workspace = self.root / 'workspace'
        self.workspace.mkdir()
        self.index = self.root / 'evidence.sqlite3'
        self.recorder = Recorder(self.workspace, self.index)
        self.write('input.txt', 'A')
        self.write('producer.py',
                   "from pathlib import Path\n"
                   "Path('mid.txt').write_text(Path('input.txt').read_text())\n")
        self.write('consumer.py',
                   "from pathlib import Path\n"
                   "Path('out.txt').write_text(Path('mid.txt').read_text())\n")

    def tearDown(self):
        self.recorder.close()
        self.temp.cleanup()

    def write(self, name, content):
        (self.workspace / name).write_text(content, encoding='utf-8')

    def run_script(self, name):
        prepared = self.recorder.prepare_python(name)
        subprocess.run([sys.executable, '-I', '-B', name],
                       cwd=self.workspace, check=True, capture_output=True)
        return self.recorder.finish_python(prepared)

    def produce(self):
        return self.run_script('producer.py'), self.run_script('consumer.py')

    def archive(self, count):
        ids = []
        for i in range(count):
            name = f'archive{i}.txt'
            self.write(name, f'Unrelated note {i}')
            ids.append(self.recorder.read(name))
        return ids

    def capture(self, **kwargs):
        return capture_pause(self.workspace, self.index, ['out.txt'],
                             file_budget=kwargs.pop('file_budget', 128), **kwargs)

    def disk_state(self):
        """Include the index, file names, bytes and modification times."""
        return {
            str(path.relative_to(self.root)): (
                path.stat().st_mtime_ns,
                hashlib.sha256(path.read_bytes()).hexdigest(),
            )
            for path in self.root.rglob('*') if path.is_file()
        }

    def test_goal_reaches_old_upstream_after_unrelated_tail(self):
        producer, goal = self.produce()
        self.archive(10)
        checkpoint = self.capture(window=8)
        selected = checkpoint['selection']
        self.assertEqual(selected['goal_seed_ids'], [goal])
        self.assertEqual(selected['tail_seed_ids'], [])
        self.assertEqual(selected['seed_ids'], [goal])
        self.assertEqual(selected['selected_ids'], [producer, goal])
        self.assertEqual(selected['selected_paths'],
                         ['consumer.py', 'input.txt', 'mid.txt', 'out.txt', 'producer.py'])
        self.write('input.txt', 'B')
        self.assertEqual(revalidate(self.workspace, self.index, 'closure', 8)
                         ['changed_paths'], [])
        result = check_pause(self.workspace, self.index, checkpoint)
        self.assertEqual(result['changed_since_pause'], ['input.txt'])
        self.assertEqual(result['affected_ids'], [producer, goal])
        self.assertEqual(result['goal_affected_ids'], [goal])

    def test_goal_and_recent_union_never_discards_required_files_to_fit(self):
        producer, goal = self.produce()
        archives = self.archive(3)
        selected = plan_goals(self.index, ['out.txt'], 7, window=2, include_recent=True)
        self.assertEqual(selected['goal_seed_ids'], [goal])
        self.assertEqual(selected['tail_seed_ids'], archives[-2:])
        self.assertEqual(selected['selected_ids'], [producer, goal, *archives[-2:]])
        self.assertEqual(len(selected['selected_paths']), 7)
        with self.assertRaisesRegex(ValueError, '[Bb]udget'):
            plan_goals(self.index, ['out.txt'], 6, window=2, include_recent=True)
        with self.assertRaisesRegex(ValueError, '[Bb]udget'):
            self.capture(file_budget=4)

    def test_pre_pause_recomputation_is_not_a_new_environment_change(self):
        old = self.produce()
        self.write('input.txt', 'B')
        current = self.produce()
        checkpoint = self.capture(window=4, include_recent=True)
        result = check_pause(self.workspace, self.index, checkpoint)
        self.assertEqual(result['changed_since_pause'], [])
        self.assertEqual(result['historical_changed_paths'], ['input.txt', 'mid.txt', 'out.txt'])
        self.assertEqual(result['stale_at_pause_ids'], list(old))
        self.assertEqual(result['affected_at_pause_ids'], list(old))
        self.assertEqual(result['affected_ids'], list(old))
        self.assertEqual(result['newly_affected_ids'], [])
        self.assertEqual(result['goal_affected_ids'], [])
        self.assertEqual(checkpoint['selection']['goal_seed_ids'], [current[-1]])

    def test_unchanged_output_bytes_do_not_prove_current_applicability(self):
        producer, goal = self.produce()
        checkpoint = self.capture()
        before = (self.workspace / 'out.txt').read_bytes()
        self.write('input.txt', 'B')
        result = check_pause(self.workspace, self.index, checkpoint)
        self.assertEqual((self.workspace / 'out.txt').read_bytes(), before)
        self.assertEqual(result['direct_changed_ids'], [producer])
        self.assertEqual(result['affected_ids'], [producer, goal])
        self.assertEqual(result['affected_at_pause_ids'], [])
        self.assertEqual(result['newly_affected_ids'], [producer, goal])
        self.assertEqual(result['goal_affected_ids'], [goal])

    def test_aba_pause_change_is_separate_from_historical_invalidity(self):
        producer, goal = self.produce()
        self.write('input.txt', 'B')
        checkpoint = self.capture()
        self.write('input.txt', 'A')
        result = check_pause(self.workspace, self.index, checkpoint)
        self.assertEqual(result['changed_since_pause'], ['input.txt'])
        self.assertEqual(result['historical_changed_paths'], [])
        self.assertEqual(result['direct_changed_ids'], [])
        self.assertEqual(result['affected_ids'], [])
        self.assertEqual(result['stale_at_pause_ids'], [producer])
        self.assertEqual(result['affected_at_pause_ids'], [producer, goal])
        self.assertEqual(result['newly_affected_ids'], [])
        self.assertEqual(result['goal_affected_ids'], [])
        self.assertEqual(result['changed_since_pause_direct_ids'], [producer])
        self.assertEqual(result['changed_since_pause_affected_ids'], [producer, goal])

    def test_missing_selected_file_is_reported_without_substitute_baseline(self):
        producer, goal = self.produce()
        checkpoint = self.capture()
        (self.workspace / 'input.txt').rename(self.workspace / 'moved.txt')
        result = check_pause(self.workspace, self.index, checkpoint)
        self.assertEqual(result['changed_since_pause'], ['input.txt'])
        self.assertEqual(result['direct_changed_ids'], [producer])
        self.assertEqual(result['goal_affected_ids'], [goal])

    def test_empty_bad_and_unproduced_goals_are_rejected(self):
        self.produce()
        self.write('unproduced.txt', 'This exists but has no recorded producer.')
        invalid = [[], [''], ['.'], ['../out.txt'], [str(self.workspace / 'out.txt')],
                   ['unproduced.txt'], ['absent.txt'], [3], 'out.txt']
        for goals in invalid:
            with self.subTest(goals=goals), self.assertRaises(ValueError):
                plan_goals(self.index, goals, 128)

    def test_invalid_budgets_and_windows_fail_explicitly(self):
        self.produce()
        for budget in (0, -1, True, 129, 5.5):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                plan_goals(self.index, ['out.txt'], budget)
        for window in (0, -1, True, 1.5):
            with self.subTest(window=window), self.assertRaises(ValueError):
                plan_goals(self.index, ['out.txt'], 5, window=window)

    def test_selection_tampering_is_rejected_before_current_file_reads(self):
        producer, goal = self.produce()
        checkpoint = self.capture()
        changes = {
            'omit_selected_event': lambda s: s['selected_ids'].remove(producer),
            'omit_selected_path': lambda s: s['selected_paths'].remove('input.txt'),
            'omit_dependency': lambda s: s['edges'][str(goal)].clear(),
            'change_historical_fact': lambda s: s['records'][str(producer)]
                ['input.txt'].update(sha256='0' * 64),
            'omit_goal_seed': lambda s: s['goal_seed_ids'].clear(),
        }
        for label, change in changes.items():
            damaged = copy.deepcopy(checkpoint)
            change(damaged['selection'])
            with self.subTest(case=label), patch.object(
                    core, 'fingerprint', wraps=core.fingerprint) as reader:
                with self.assertRaises(ValueError):
                    check_pause(self.workspace, self.index, damaged)
                self.assertEqual(reader.call_count, 0)

    def test_omitting_a_whole_event_cannot_turn_closure_into_a_valid_partial_scope(self):
        producer, goal = self.produce()
        damaged = self.capture()
        selected = damaged['selection']
        selected['selected_ids'].remove(producer)
        del selected['records'][str(producer)]
        del selected['edges'][str(producer)]
        selected['edges'][str(goal)] = []
        remaining = sorted(selected['records'][str(goal)])
        selected['selected_paths'] = remaining
        damaged['pause_facts'] = {path: fact for path, fact in damaged['pause_facts'].items()
                                  if path in remaining}
        with self.assertRaises(ValueError):
            check_pause(self.workspace, self.index, damaged)

    def test_pause_facts_require_exact_scope_and_well_formed_fingerprints(self):
        self.produce()
        checkpoint = self.capture()
        invalid_facts = [
            {'exists': True},
            {'exists': True, 'bytes': -1, 'sha256': '0' * 64},
            {'exists': True, 'bytes': True, 'sha256': '0' * 64},
            {'exists': True, 'bytes': 1, 'sha256': 'not-a-sha256'},
            {'exists': 'yes', 'bytes': 1, 'sha256': '0' * 64},
            {'exists': False, 'bytes': 0},
        ]
        for fact in invalid_facts:
            damaged = copy.deepcopy(checkpoint)
            damaged['pause_facts']['input.txt'] = fact
            with self.subTest(fact=fact), self.assertRaises(ValueError):
                check_pause(self.workspace, self.index, damaged)
        missing = copy.deepcopy(checkpoint)
        del missing['pause_facts']['input.txt']
        extra = copy.deepcopy(checkpoint)
        extra['pause_facts']['unselected.txt'] = {'exists': False}
        for damaged in (missing, extra):
            with self.assertRaises(ValueError):
                check_pause(self.workspace, self.index, damaged)

    def test_appended_index_event_invalidates_the_frozen_checkpoint(self):
        self.produce()
        checkpoint = self.capture()
        self.archive(1)
        with patch.object(core, 'fingerprint', wraps=core.fingerprint) as reader:
            with self.assertRaises(ValueError):
                check_pause(self.workspace, self.index, checkpoint)
            self.assertEqual(reader.call_count, 0)

    def test_index_metadata_changes_do_not_invalidate_identical_content(self):
        self.produce()
        checkpoint = self.capture()
        before = self.index.stat()
        digest = hashlib.sha256(self.index.read_bytes()).hexdigest()
        # chmod changes ctime; utime independently changes mtime. Neither
        # changes the evidence content used to reconstruct the selected scope.
        self.index.chmod(before.st_mode ^ 0o100)
        os.utime(self.index, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000_000))
        self.assertNotEqual(self.index.stat().st_mtime_ns, before.st_mtime_ns)
        self.assertEqual(hashlib.sha256(self.index.read_bytes()).hexdigest(), digest)
        result = check_pause(self.workspace, self.index, checkpoint)
        self.assertEqual(result['changed_since_pause'], [])

    def test_unselected_index_row_change_is_rejected_even_with_same_size_and_mtime(self):
        self.produce()
        archived = self.archive(1)[0]
        checkpoint = self.capture()
        self.assertNotIn(archived, checkpoint['selection']['selected_ids'])
        before = self.index.stat()
        digest = hashlib.sha256(self.index.read_bytes()).hexdigest()
        with self.recorder.db:
            self.recorder.db.execute('UPDATE events SET kind=? WHERE seq=?',
                                     ('seen_file', archived))
        os.utime(self.index, ns=(before.st_atime_ns, before.st_mtime_ns))
        self.assertEqual(self.index.stat().st_size, before.st_size)
        self.assertEqual(self.index.stat().st_mtime_ns, before.st_mtime_ns)
        self.assertNotEqual(hashlib.sha256(self.index.read_bytes()).hexdigest(), digest)
        count = self.recorder.db.execute(
            "SELECT value FROM metadata WHERE key='event_count'").fetchone()[0]
        self.assertEqual(count, checkpoint['selection']['total_events'])
        with patch.object(core, 'fingerprint', wraps=core.fingerprint) as reader:
            with self.assertRaises(ValueError):
                check_pause(self.workspace, self.index, checkpoint)
            self.assertEqual(reader.call_count, 0)

    def test_oversized_index_is_rejected_before_sqlite_or_workspace_reads(self):
        oversized = self.root / 'oversized.sqlite3'
        with oversized.open('wb') as handle:
            handle.truncate(pause_checkpoint.MAX_INDEX_BYTES + 1)
        with patch.object(core, 'fingerprint', wraps=core.fingerprint) as reader:
            with self.assertRaisesRegex(ValueError, '[Ii]ndex.*(budget|bound|limit)'):
                plan_goals(oversized, ['out.txt'], 5)
            self.assertEqual(reader.call_count, 0)

    def test_current_file_reads_are_exactly_the_selected_scope(self):
        self.produce()
        self.archive(9)
        fingerprint = core.fingerprint
        with patch.object(core, 'fingerprint', wraps=fingerprint) as reader:
            checkpoint = self.capture()
            selected = checkpoint['selection']['selected_paths']
            captured = [str(call.args[0].relative_to(self.workspace))
                        for call in reader.call_args_list]
            self.assertEqual(sorted(captured), selected)
        with patch.object(core, 'fingerprint', wraps=fingerprint) as reader:
            check_pause(self.workspace, self.index, checkpoint)
            checked = [str(call.args[0].relative_to(self.workspace))
                       for call in reader.call_args_list]
            self.assertEqual(sorted(checked), selected)
        self.assertEqual(set(checkpoint['pause_facts']), set(selected))

    def test_plan_capture_check_and_json_roundtrip_do_not_modify_workspace_or_index(self):
        self.produce()
        self.archive(3)
        before = self.disk_state()
        index_bytes = self.index.stat().st_size
        selected = plan_goals(self.index, ['out.txt'], 5)
        self.assertEqual(selected['selection_metadata']['index_validation_bytes'], 2 * index_bytes)
        self.assertEqual(selected['selection_metadata']['index_validation_passes'], 2)
        checkpoint = self.capture()
        self.assertEqual(checkpoint['capture_metadata']['index_validation_bytes'], 3 * index_bytes)
        self.assertEqual(checkpoint['capture_metadata']['index_validation_passes'], 3)
        restored = json.loads(json.dumps(checkpoint))
        result = check_pause(self.workspace, self.index, restored)
        self.assertEqual(result['changed_since_pause'], [])
        self.assertEqual(result['index_validation_bytes'], 4 * index_bytes)
        self.assertEqual(result['index_validation_passes'], 4)
        self.assertEqual(result['verification_metadata']['index_validation_bytes'], 3 * index_bytes)
        self.assertEqual(self.disk_state(), before)

    def test_current_scope_cannot_exceed_byte_limit_after_pause(self):
        self.produce()
        checkpoint = self.capture()
        with (self.workspace / 'input.txt').open('wb') as handle:
            handle.truncate(core.MAX_BYTES + 1)
        with self.assertRaisesRegex(ValueError, '[Bb]yte budget'):
            check_pause(self.workspace, self.index, checkpoint)


if __name__ == '__main__':
    unittest.main()
