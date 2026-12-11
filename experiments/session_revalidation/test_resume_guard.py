"""Adversarial resumption checks using real recorded files and subprocesses."""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from experiments.session_revalidation import core, resume_guard as guard
from experiments.session_revalidation.core import Recorder
from experiments.session_revalidation.live_pilot import RecordedTools


class ResumeGuardTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.workspace = self.root / 'workspace'
        self.workspace.mkdir()
        self.index = self.root / 'evidence.sqlite3'
        self.recorder = Recorder(self.workspace, self.index)
        self.messages = [{'role': 'system', 'content': 'Use recorded tools.'},
                         {'role': 'user', 'content': 'Produce out.txt.'}]
        self.write('input.txt', 'A')
        self.write('producer.py', "from pathlib import Path\n"
                   "Path('mid.txt').write_text(Path('input.txt').read_text())\n")
        self.write('consumer.py', "from pathlib import Path\n"
                   "Path('out.txt').write_text(Path('mid.txt').read_text())\n")
        hashes = {name: hashlib.sha256((self.workspace / name).read_bytes()).hexdigest()
                  for name in ('producer.py', 'consumer.py')}
        self.executor = RecordedTools(self.workspace, hashes, self.recorder)

    def tearDown(self):
        self.recorder.close()
        self.temp.cleanup()

    def write(self, path, body):
        (self.workspace / path).write_text(body, encoding='utf-8')

    def tool(self, name, path):
        call = {'id': 'call-' + str(len(self.messages)), 'type': 'function',
                'function': {'name': name, 'arguments': json.dumps({'path': path})}}
        result = self.executor.execute(call)
        self.messages.extend([{'role': 'assistant', 'content': None, 'tool_calls': [call]},
                              {'role': 'tool', 'tool_call_id': call['id'],
                               'content': json.dumps(result, ensure_ascii=False)}])
        return result['observation_id']

    def produce(self):
        self.tool('read_file', 'input.txt')
        self.tool('run_python', 'producer.py')
        self.tool('run_python', 'consumer.py')
        return self.tool('read_file', 'out.txt')

    def capture(self, **kwargs):
        return guard.capture(self.workspace, self.index, self.messages, ['out.txt'], **kwargs)

    def check(self, checkpoint, **kwargs):
        return guard.check(self.workspace, self.index, self.messages, checkpoint, **kwargs)

    def state(self):
        return {str(path.relative_to(self.root)): (path.stat().st_mtime_ns,
                    hashlib.sha256(path.read_bytes()).hexdigest())
                for path in self.root.rglob('*') if path.is_file()}

    def test_unchanged_refs_bind_actual_history_and_all_three_views_share_evidence(self):
        out_id = self.produce()
        checkpoint = self.capture()
        bundle = self.check(checkpoint)
        self.assertEqual(bundle['changed_since_pause'], [])
        refs = bundle['reusable_observations']
        self.assertEqual([r['observation_id'] for r in refs], [1, out_id])
        for ref in refs:
            message = self.messages[ref['message_index']]
            self.assertEqual(message['tool_call_id'], ref['tool_call_id'])
            body = json.loads(message['content'])['content'].encode()
            self.assertEqual(hashlib.sha256(body).hexdigest(), ref['body_sha256'])
        self.assertEqual(guard.render(bundle, 'notice'), guard.render(bundle, 'current'))
        self.assertTrue(guard.render(bundle, 'reuse').startswith(guard.render(bundle, 'notice')))
        audited = copy.deepcopy(bundle)
        rendered = guard.render(bundle, 'reuse')
        self.assertEqual(bundle, audited)
        self.assertNotIn('"content"', rendered)
        self.assertNotIn('body_sha256', rendered)
        self.assertNotIn('tool_call_id', rendered)
        self.assertNotIn('"bytes"', rendered)
        for ref in refs:
            self.assertNotIn(ref['body_sha256'], rendered)
        self.assertEqual(bundle['model_calls'], 0)

    def test_unchanged_derived_output_ref_is_rejected_when_upstream_changes(self):
        out_id = self.produce()
        checkpoint = self.capture()
        self.write('input.txt', 'B')
        bundle = self.check(checkpoint)
        self.assertEqual((self.workspace / 'out.txt').read_text(), 'A')
        self.assertIn(out_id, bundle['affected_ids'])
        self.assertNotIn(out_id, bundle['direct_changed_ids'])
        self.assertEqual(bundle['reusable_observations'], [])
        self.assertEqual(bundle['changed_file_contents'][0]['content'], 'B')
        audited = copy.deepcopy(bundle)
        rendered = guard.render(bundle, 'current')
        self.assertEqual(bundle, audited)
        self.assertIn('"content": "B"', rendered)
        self.assertNotIn('"sha256"', rendered)
        self.assertNotIn('"bytes"', rendered)
        self.assertEqual(len(bundle['changed_file_contents'][0]['sha256']), 64)

    def test_full_history_change_rejected_before_any_current_file_read(self):
        self.produce()
        checkpoint = self.capture()
        self.messages[1]['content'] += ' Changed user instruction.'
        with patch.object(core, 'fingerprint', wraps=core.fingerprint) as reader:
            with self.assertRaisesRegex(ValueError, 'historical messages'):
                self.check(checkpoint)
            self.assertEqual(reader.call_count, 0)

    def test_capture_rejects_forged_body_id_path_and_unpaired_call(self):
        self.produce()
        original = copy.deepcopy(self.messages)
        mutations = [
            lambda m: m[3].update(content=json.dumps({'ok': True, 'content': 'fake', 'observation_id': 1})),
            lambda m: m[3].update(tool_call_id='absent'),
            lambda m: m[2]['tool_calls'][0]['function'].update(arguments='{"path":"out.txt"}'),
            lambda m: m[3].update(content=json.dumps({'ok': True, 'content': 'A', 'observation_id': 4})),
            lambda m: m.pop(),
            lambda m: m.__delitem__(slice(2, 4)),
            lambda m: m.clear(),
        ]
        for change in mutations:
            self.messages = copy.deepcopy(original)
            change(self.messages)
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.capture()
        self.messages = original

    def test_deleted_file_is_explicit_tombstone(self):
        self.produce()
        checkpoint = self.capture()
        (self.workspace / 'input.txt').unlink()
        bundle = self.check(checkpoint, content_limit=0)
        self.assertEqual(bundle['changed_file_contents'], [{'path': 'input.txt', 'exists': False}])
        self.assertIn('input.txt', bundle['historical_changed_paths'])
        self.assertEqual(bundle['absent_changed_paths'], ['input.txt'])
        self.assertIn('"absent_changed_paths": ["input.txt"]', guard.render(bundle, 'notice'))
        self.assertIn('"exists": false', guard.render(bundle, 'current'))
        self.assertEqual(bundle['metadata']['workspace_body_file_reads'], 0)
        self.assertEqual(bundle['workspace_file_reads'], 8)
        self.assertEqual(bundle['metadata']['workspace_snapshot_path_checks'], 10)

    def test_unrecorded_watch_has_independent_drift_without_invented_affected_ids(self):
        self.produce()
        self.write('future.txt', 'old')
        checkpoint = self.capture(watch_paths=['future.txt'])
        self.write('future.txt', 'new')
        bundle = self.check(checkpoint)
        self.assertEqual(bundle['watch_changed_paths'], ['future.txt'])
        self.assertEqual(bundle['changed_since_pause'], ['future.txt'])
        self.assertEqual(bundle['historical_changed_paths'], [])
        self.assertEqual(bundle['affected_ids'], [])
        self.assertEqual(bundle['changed_since_pause_affected_ids'], [])
        self.assertEqual(bundle['changed_file_contents'][0]['content'], 'new')

    def test_absent_watch_at_pause_can_be_created_later(self):
        self.produce()
        checkpoint = self.capture(watch_paths=['future.txt'])
        self.assertEqual(checkpoint['pause_facts']['future.txt'], {'exists': False})
        self.write('future.txt', 'present')
        bundle = self.check(checkpoint)
        self.assertEqual(bundle['watch_changed_paths'], ['future.txt'])
        self.assertTrue(bundle['changed_file_contents'][0]['exists'])

    def test_combined_scope_budget_deduplicates_watch_and_never_truncates(self):
        self.produce()
        checkpoint = self.capture(watch_paths=['input.txt', 'input.txt'], file_budget=5)
        self.assertEqual(len(checkpoint['pause_facts']), 5)
        with self.assertRaisesRegex(ValueError, '[Bb]udget'):
            self.capture(watch_paths=['future.txt'], file_budget=5)
        with self.assertRaisesRegex(ValueError, '[Bb]udget'):
            self.capture(file_budget=4)

    def test_aggregate_current_body_budget_counts_utf8_bytes(self):
        self.produce()
        checkpoint = self.capture(watch_paths=['future.txt'])
        self.write('input.txt', '中')
        self.write('future.txt', 'ab')
        with self.assertRaisesRegex(ValueError, 'content byte budget'):
            self.check(checkpoint, content_limit=4)
        bundle = self.check(checkpoint, content_limit=5)
        self.assertEqual(bundle['metadata']['workspace_body_bytes'], 5)
        self.assertEqual(len(bundle['changed_file_contents']), 2)

    def test_non_utf8_body_is_an_error_not_a_silent_omission(self):
        self.produce()
        checkpoint = self.capture()
        (self.workspace / 'input.txt').write_bytes(b'\xff')
        with self.assertRaises(UnicodeDecodeError):
            self.check(checkpoint)

    def test_illegal_watch_paths_and_symlinks_rejected(self):
        self.produce()
        for paths in (['../input.txt'], ['/tmp/file'], ['x//y'], ['.'], [''], [1], 'input.txt'):
            with self.subTest(paths=paths), self.assertRaises(ValueError):
                self.capture(watch_paths=paths)
        (self.workspace / 'link.txt').symlink_to(self.workspace / 'input.txt')
        with self.assertRaisesRegex(ValueError, 'Symbolic link'):
            self.capture(watch_paths=['link.txt'])

    def test_stale_before_pause_and_rollback_are_not_conflated(self):
        self.produce()
        self.write('input.txt', 'B')
        checkpoint = self.capture()
        stale = self.check(checkpoint)
        self.assertEqual(stale['changed_since_pause'], [])
        self.assertEqual(stale['historical_changed_paths'], ['input.txt'])
        self.assertEqual(stale['affected_ids'], stale['affected_at_pause_ids'])
        self.assertEqual(stale['newly_affected_ids'], [])
        self.assertEqual(stale['changed_file_contents'][0]['content'], 'B')
        self.assertEqual(stale['reusable_observations'], [])
        self.write('input.txt', 'A')
        restored = self.check(checkpoint)
        self.assertEqual(restored['changed_since_pause'], ['input.txt'])
        self.assertEqual(restored['historical_changed_paths'], [])
        self.assertEqual(restored['affected_ids'], [])
        self.assertEqual(restored['newly_affected_ids'], [])
        self.assertEqual(restored['changed_file_contents'][0]['content'], 'A')
        self.assertEqual(len(restored['reusable_observations']), 2)

    def test_only_selected_observations_can_be_referenced(self):
        out_id = self.produce()
        excluded = self.capture(include_recent=False)
        self.assertNotIn(out_id, excluded['selection']['selected_ids'])
        self.assertEqual(self.check(excluded)['reusable_observations'], [])
        included = self.capture(window=1)
        self.assertEqual([ref['observation_id'] for ref in self.check(included)
                          ['reusable_observations']], [out_id])

    def test_index_and_checkpoint_changes_rejected(self):
        self.produce()
        checkpoint = self.capture()
        damaged = copy.deepcopy(checkpoint)
        damaged['pause_facts']['input.txt']['sha256'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'checksum'):
            self.check(damaged)
        self.write('other.txt', 'x')
        self.recorder.read('other.txt')
        with patch.object(core, 'fingerprint', wraps=core.fingerprint) as reader:
            with self.assertRaisesRegex(ValueError, 'Index changed'):
                self.check(checkpoint)
            self.assertEqual(reader.call_count, 0)

    def test_exact_measured_scope_cost_read_only_and_cli_no_overwrite(self):
        self.produce()
        before = self.state()
        with patch.object(core, 'fingerprint', wraps=core.fingerprint) as reader:
            checkpoint = self.capture()
            self.assertEqual(reader.call_count, 10)
        self.assertEqual(self.state(), before)
        checkpoint = json.loads(json.dumps(checkpoint))
        bundle = self.check(checkpoint)
        self.assertEqual(self.state(), before)
        self.assertEqual(bundle['workspace_file_reads'], 10)
        size = sum((self.workspace / name).stat().st_size for name in bundle['selected_paths'])
        self.assertEqual(bundle['workspace_read_bytes'], 2 * size)
        self.assertEqual(bundle['index_validation_bytes'], 4 * self.index.stat().st_size)
        self.assertEqual(checkpoint['capture_metadata']['index_validation_bytes'],
                         3 * self.index.stat().st_size)
        messages_path = self.root / 'messages.json'
        messages_path.write_text(json.dumps(self.messages), encoding='utf-8')
        output = self.root / 'checkpoint.json'
        command = [sys.executable, '-B', '-m', 'experiments.session_revalidation.resume_guard',
                   'capture', '--workspace', str(self.workspace), '--index', str(self.index),
                   '--messages', str(messages_path), '--goal', 'out.txt', '--output', str(output)]
        first = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(first.returncode, 0, first.stderr)
        digest = hashlib.sha256(output.read_bytes()).hexdigest()
        second = subprocess.run(command, capture_output=True, text=True)
        self.assertNotEqual(second.returncode, 0)
        self.assertIn('FileExistsError', second.stderr)
        self.assertEqual(hashlib.sha256(output.read_bytes()).hexdigest(), digest)


if __name__ == '__main__':
    unittest.main()
