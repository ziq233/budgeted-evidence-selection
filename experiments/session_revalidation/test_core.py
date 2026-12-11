import sqlite3
import subprocess
import sys
from pathlib import Path
import tempfile
import unittest

from experiments.session_revalidation.core import Recorder, revalidate


class RevalidationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.workspace = self.root / 'workspace'
        self.workspace.mkdir()
        self.index = self.root / 'evidence.sqlite3'
        self.recorder = Recorder(self.workspace, self.index)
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

    def test_upstream_change_with_unchanged_output_and_persistent_index(self):
        self.produce()
        for i in range(10):
            (self.workspace / f'note{i}.txt').write_text('unrelated')
            self.recorder.read(f'note{i}.txt')
        last = self.recorder.read('out.txt')
        (self.workspace / 'input.txt').write_text('new')
        tail = revalidate(self.workspace, self.index, 'tail', 1)
        closure = revalidate(self.workspace, self.index, 'closure', 1)
        self.assertEqual(tail['changed_paths'], [])
        self.assertEqual(closure['changed_paths'], ['input.txt'])
        self.assertIn(last, closure['affected_ids'])
        self.assertEqual(closure['selected_ids'], [1, last])
        self.assertEqual((self.workspace / 'out.txt').read_text(), 'old')

    def test_replaced_output_does_not_inherit_obsolete_producer(self):
        self.produce()
        (self.workspace / 'out.txt').write_text('externally replaced')
        last = self.recorder.read('out.txt')
        (self.workspace / 'input.txt').write_text('new')
        result = revalidate(self.workspace, self.index, 'closure', 1)
        self.assertEqual(result['selected_ids'], [last])
        self.assertEqual(result['changed_paths'], [])

    def test_missing_input_is_detected(self):
        self.produce()
        self.recorder.read('out.txt')
        (self.workspace / 'input.txt').rename(self.workspace / 'moved.txt')
        self.assertEqual(revalidate(self.workspace, self.index, 'closure', 1)['changed_paths'], ['input.txt'])

    def test_dynamic_path_fails_explicitly(self):
        (self.workspace / 'dynamic.py').write_text("from pathlib import Path\nPath(input()).read_text()\n")
        with self.assertRaisesRegex(ValueError, 'Unsupported'):
            self.recorder.prepare_python('dynamic.py')

    def test_input_changed_during_execution_is_not_recorded(self):
        prepared = self.recorder.prepare_python('producer.py')
        (self.workspace / 'input.txt').write_text('changed')
        (self.workspace / 'out.txt').write_text('changed')
        with self.assertRaisesRegex(RuntimeError, 'during execution'):
            self.recorder.finish_python(prepared)

    def test_event_budget_never_expands_to_all(self):
        self.produce()
        self.recorder.read('out.txt')
        with self.assertRaisesRegex(ValueError, 'budget'):
            revalidate(self.workspace, self.index, 'closure', 1, max_events=1)

    def test_symlink_and_escape_are_rejected(self):
        (self.workspace / 'link').symlink_to(self.workspace / 'input.txt')
        for path in ('link', '../evidence.sqlite3'):
            with self.assertRaises(ValueError):
                self.recorder.read(path)

    def test_missing_index_does_not_create_fresh_baseline(self):
        with self.assertRaises(sqlite3.OperationalError):
            revalidate(self.workspace, self.root / 'absent.sqlite3', 'closure')


if __name__ == '__main__':
    unittest.main()
