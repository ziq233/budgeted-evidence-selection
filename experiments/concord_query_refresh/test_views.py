import json
from pathlib import Path
import tempfile
import unittest

from .views import HotpotViews, ViewRegistry, prior
from qa_agent.tools.hotpot import build_hotpot_registry
from qa_agent.adapters.hotpot import HotpotAdapter
from block_context import BlockContextRuntime


def fixture(root, documents):
    (root/'corpus/original').mkdir(parents=True)
    (root/'task.json').write_text(json.dumps({'opaque_doc_ids': True}))
    for name, lines in documents.items():
        put(root, name, lines)
    adapter = HotpotAdapter(root)
    runtime = BlockContextRuntime(root)
    return adapter, runtime, build_hotpot_registry(adapter, runtime)


def put(root, name, lines, runtime=None):
    rel = f'corpus/original/{name}.json'
    text = json.dumps({'title': name, 'lines': lines}, ensure_ascii=False) + '\n'
    if runtime:
        runtime.write_file(rel, text, create=not (root/rel).exists())
    else:
        (root/rel).write_text(text)


class ViewsTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.adapter, self.runtime, self.registry = fixture(self.root,
            {'a': ['1. Alder carries amber.', '2. Capacity is 12.'],
             'b': ['1. Birch carries cobalt.']})
        self.backend = HotpotViews(self.adapter)
        self.manager = ViewRegistry(self.registry, self.runtime, self.backend)

    def tearDown(self):
        self.temp.cleanup()

    def execute(self, name, args):
        result = self.manager.execute(name, args)
        return result.block

    def test_initial_exact_native_projection(self):
        for name, args in [('grep', {'pattern': 'carries'}), ('glob', {'pattern': '*.json'}),
                           ('read_file', {'path': 'corpus/original/a.json'}),
                           ('grep', {'pattern': 'never-here'})]:
            raw = self.registry.execute(name, args)
            expected = ''.join(b.content for b in raw.all_blocks()) if raw.all_blocks() else raw.text
            self.assertEqual(self.execute(name, args).content, expected)

    def test_negative_result_dependency(self):
        block = self.execute('grep', {'pattern': 'violet'})
        self.assertEqual(block.content, 'No matches.')
        put(self.root, 'b', ['1. Birch now carries violet.'], self.runtime)
        self.manager.refresh()
        self.assertIn('violet', block.content)

    def test_nonhit_source_enters_result(self):
        block = self.execute('grep', {'pattern': 'amber'})
        put(self.root, 'b', ['1. Birch now carries amber.'], self.runtime)
        row = self.manager.refresh()
        self.assertEqual(block.content, self.backend.evaluate('grep', {'pattern': 'amber'}))
        self.assertEqual(row['replayed'], 1)
        self.assertIn('b.json', block.content)

    def test_hit_removed_to_negative(self):
        block = self.execute('grep', {'pattern': 'amber'})
        put(self.root, 'a', ['1. Alder carries jade.'], self.runtime)
        self.manager.refresh()
        self.assertEqual(block.content, 'No matches.')

    def test_scoped_query_ignores_other_file(self):
        block = self.execute('grep', {'pattern': 'amber', 'path': 'corpus/original/a.json'})
        old = block.content
        put(self.root, 'b', ['1. Birch carries amber.'], self.runtime)
        self.assertEqual(self.manager.refresh()['replayed'], 0)
        self.assertEqual(block.content, old)

    def test_glob_membership_and_content(self):
        block = self.execute('glob', {'pattern': '*.json'})
        put(self.root, 'b', ['1. New content.'], self.runtime)
        self.assertEqual(self.manager.refresh()['replayed'], 0)
        put(self.root, 'c', ['1. New document.'], self.runtime)
        self.assertEqual(self.manager.refresh()['replayed'], 1)
        self.assertIn('c.json', block.content)

    def test_empty_glob_new_member(self):
        block = self.execute('glob', {'pattern': 'new*.json'})
        put(self.root, 'new1', ['1. Created.'], self.runtime)
        self.manager.refresh()
        self.assertIn('new1.json', block.content)

    def test_line_bounds_are_reexecuted_not_relocated(self):
        args = {'path': 'corpus/original/a.json', 'start_line': 2, 'end_line': 2}
        block = self.execute('read_file', args)
        put(self.root, 'a', ['1. Inserted.', '2. Alder carries amber.', '3. Capacity is 12.'], self.runtime)
        self.manager.refresh()
        self.assertEqual(block.content, '2. Alder carries amber.')

    def test_duplicate_view_evaluated_once(self):
        args = {'pattern': 'amber'}
        a = self.execute('grep', args)
        b = self.execute('grep', args)
        put(self.root, 'b', ['1. Birch carries amber.'], self.runtime)
        self.assertEqual(self.manager.refresh()['replayed'], 1)
        self.assertEqual(a.content, b.content)

    def test_full_replay_same_output(self):
        block = self.execute('grep', {'pattern': 'carries'})
        for i in range(5):
            put(self.root, 'b', [f'1. Birch carries cargo {i}.'], self.runtime)
            self.manager.refresh()
            self.assertEqual(block.content, self.backend.evaluate('grep', {'pattern': 'carries'}))

    def test_unmonitored_write_detected(self):
        block = self.execute('read_file', {'path': 'corpus/original/a.json'})
        put(self.root, 'a', ['1. Changed outside runtime.'])
        self.manager.refresh()
        self.assertEqual(block.content, '1. Changed outside runtime.')

    def test_missing_source_errors_no_stale_reuse(self):
        self.execute('read_file', {'path': 'corpus/original/a.json'})
        (self.root/'corpus/original/a.json').unlink()  # only this test's temporary fixture
        with self.assertRaises(FileNotFoundError):
            self.manager.refresh()

    def test_invalid_regex_errors(self):
        with self.assertRaises(Exception):
            self.execute('grep', {'pattern': '['})
        with self.assertRaises(RuntimeError):
            self.manager.refresh()

    def test_answer_not_replayed(self):
        self.manager.execute('answer', {'text': 'example'})
        self.assertEqual(self.manager.views, [])


if __name__ == '__main__':
    unittest.main()
