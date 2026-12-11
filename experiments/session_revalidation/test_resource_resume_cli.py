"""CLI subprocess integration and key/privacy boundaries with synthetic inputs."""
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest

from experiments.session_revalidation import resource_resume_cli as cli


class ResourceResumeCliTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.workspace = self.root / 'workspace'
        self.workspace.mkdir()
        self.input = self.workspace / 'input.txt'
        self.input.write_text('A')
        self.messages = self.write('messages.json', [{'role': 'user', 'content': 'Continue synthetic task.'}])
        self.manifest = self.write('manifest.json', {
            'schema': 'resource-resume/1', 'provenance': 'caller_declared',
            'resources': [{'id': 'input', 'kind': 'file', 'path': 'input.txt'},
                          {'id': 'mode', 'kind': 'env', 'name': 'MODE'}],
            'results': [{'id': 'result', 'inputs': ['input', 'mode'], 'parents': []}],
            'goals': ['result'], 'requirements': []})
        self.secret_value = 'synthetic-env-content-never-printed-817263'
        self.env_file = self.write('env.json', {'MODE': self.secret_value})
        self.key = self.root / 'key.bin'
        self.key.write_bytes(b'synthetic-fixed-key-not-for-use-00000000')
        self.key.chmod(0o600)
        self.checkpoint = self.root / 'checkpoint.json'

    def tearDown(self):
        self.temp.cleanup()

    def write(self, name, value):
        path = self.root / name
        path.write_text(json.dumps(value), encoding='utf-8')
        return path

    def run_cli(self, *args, environment=None):
        return subprocess.run([sys.executable, '-B', '-m',
            'experiments.session_revalidation.resource_resume_cli', *map(str, args)],
            capture_output=True, text=True, check=False,
            env={} if environment is None else environment)

    def common(self):
        return ['--workspace', self.workspace, '--messages', self.messages,
                '--key-file', self.key, '--env-json', self.env_file,
                '--python', '/explicitly-unused/interpreter']

    def capture(self):
        return self.run_cli('capture', *self.common(), '--manifest', self.manifest,
                            '--output', self.checkpoint)

    def assert_private(self, result):
        text = result.stdout + result.stderr
        self.assertNotIn(self.secret_value, text)
        self.assertNotIn(self.key.read_bytes().decode(), text)

    def test_end_to_end_current_env_change_is_private_without_python_probe(self):
        capture = self.capture()
        self.assertEqual(capture.returncode, 0, capture.stderr)
        self.assert_private(capture)
        self.input.write_text('B')
        self.env_file.write_text(json.dumps({'MODE': 'synthetic-updated-value'}))
        output, notice = self.root / 'check.json', self.root / 'notice.txt'
        checked = self.run_cli('check', *self.common(), '--checkpoint', self.checkpoint,
                               '--output', output, '--notice-output', notice)
        self.assertEqual(checked.returncode, 0, checked.stderr)
        self.assert_private(checked)
        bundle = json.loads(output.read_text())
        self.assertEqual(bundle['changed_resources'], ['input', 'mode'])
        self.assertEqual(bundle['results_require_review'], ['result'])
        self.assertEqual(bundle['cost']['probe_calls'], 0)
        for path in (self.checkpoint, output, notice):
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            self.assertNotIn(self.secret_value, path.read_text())
            self.assertNotIn('synthetic-updated-value', path.read_text())
            self.assertNotIn(self.key.read_bytes().decode(), path.read_text())
        self.assertNotIn('hmac_sha256', notice.read_text())

    def test_default_environment_only_declared_names_and_json_duplicates_reject(self):
        result = self.run_cli('capture', '--workspace', self.workspace,
            '--messages', self.messages, '--key-file', self.key, '--manifest', self.manifest,
            '--output', self.checkpoint,
            environment={'MODE': self.secret_value, 'UNDECLARED': 'must-remain-unqueried'})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assert_private(result)
        checkpoint = json.loads(self.checkpoint.read_text())
        self.assertEqual(checkpoint['capture_cost']['env_queries'], 2)
        self.assertNotIn('UNDECLARED', self.checkpoint.read_text())
        self.assertNotIn('must-remain-unqueried', self.checkpoint.read_text())
        duplicate = self.root / 'duplicate.json'
        duplicate.write_text('{"MODE":"first","MODE":"second"}')
        with self.assertRaisesRegex(ValueError, 'duplicate JSON'):
            cli._read_json(duplicate, 1024)

    def test_wrong_key_and_changed_history_are_rejected_without_output(self):
        self.assertEqual(self.capture().returncode, 0)
        self.key.write_bytes(b'other-synthetic-fixed-key-000000000000')
        wrong = self.run_cli('check', *self.common(), '--checkpoint', self.checkpoint,
                             '--output', self.root / 'wrong.json')
        self.assertNotEqual(wrong.returncode, 0)
        self.assertIn('authentication failed', wrong.stderr)
        self.assertFalse((self.root / 'wrong.json').exists())
        self.assert_private(wrong)
        self.key.write_bytes(b'synthetic-fixed-key-not-for-use-00000000')
        self.messages.write_text('[{"role":"user","content":"different"}]')
        changed = self.run_cli('check', *self.common(), '--checkpoint', self.checkpoint,
                               '--output', self.root / 'changed.json')
        self.assertNotEqual(changed.returncode, 0)
        self.assertIn('historical messages changed', changed.stderr)
        self.assertFalse((self.root / 'changed.json').exists())
        self.assert_private(changed)

    def test_existing_output_and_notice_are_never_overwritten(self):
        self.checkpoint.write_text('keep me')
        result = self.capture()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.checkpoint.read_text(), 'keep me')
        self.assertIn('already exists', result.stderr)
        fresh = self.root / 'fresh.json'
        result = self.run_cli('check', *self.common(), '--checkpoint', self.checkpoint,
                             '--output', fresh, '--notice-output', self.checkpoint)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.checkpoint.read_text(), 'keep me')
        self.assertFalse(fresh.exists())

    def test_key_permissions_symlink_size_and_type_fail_explicitly(self):
        self.key.chmod(0o644)
        permissions = self.capture()
        self.assertNotEqual(permissions.returncode, 0)
        self.assertIn('group/other permissions', permissions.stderr)
        self.assert_private(permissions)
        self.key.chmod(0o600)
        alias = self.root / 'key-alias'
        alias.symlink_to(self.key)
        with self.assertRaisesRegex(ValueError, 'symbolic link'):
            cli._read_key(alias)
        with self.assertRaisesRegex(ValueError, 'regular'):
            cli._read_key(self.workspace)
        short = self.root / 'short-key'
        short.write_bytes(b'short')
        short.chmod(0o600)
        with self.assertRaisesRegex(ValueError, 'length'):
            cli._read_key(short)
        long = self.root / 'long-key'
        long.write_bytes(b'x' * 4097)
        long.chmod(0o600)
        with self.assertRaisesRegex(ValueError, 'length'):
            cli._read_key(long)
        self.assertFalse(self.checkpoint.exists())

    def test_new_key_is_exclusive_private_and_help_states_scope(self):
        created = self.root / 'new-key'
        first = self.run_cli('new-key', '--output', created)
        self.assertEqual(first.returncode, 0, first.stderr)
        data = created.read_bytes()
        self.assertEqual(len(data), 32)
        self.assertEqual(stat.S_IMODE(created.stat().st_mode), 0o600)
        self.assertNotIn(data.hex(), first.stdout + first.stderr)
        second = self.run_cli('new-key', '--output', created)
        self.assertNotEqual(second.returncode, 0)
        self.assertEqual(created.read_bytes(), data)
        help_result = self.run_cli('--help')
        self.assertEqual(help_result.returncode, 0)
        self.assertIn('manual scope', help_result.stdout)
        self.assertIn('historical results', help_result.stdout)

    def test_invalid_env_mapping_fails_without_including_values(self):
        self.env_file.write_text(json.dumps({'MODE': [self.secret_value]}))
        result = self.capture()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('string-to-string mapping', result.stderr)
        self.assert_private(result)
        self.assertFalse(self.checkpoint.exists())


if __name__ == '__main__':
    unittest.main()
