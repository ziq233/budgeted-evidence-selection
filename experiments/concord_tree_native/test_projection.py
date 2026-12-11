import copy
import unittest

from .projection import GUIDE, Node, project, decode_texts, shared_plans


class ProjectionTests(unittest.TestCase):
    def fixture(self, source='mcp://catalog/item', version='v1'):
        scope = {'transform': 'verbatim', 'sources': [(source, version)]}
        text = ('The source explicitly states a concrete requirement: '+('记录保持原样；' * 32)+'\r\n')
        messages = [{'role': 'system', 'content': 'System instructions.'},
                    {'role': 'user', 'content': 'A question.'},
                    {'role': 'tool', 'tool_call_id': 'a', 'content': text},
                    {'role': 'assistant', 'content': 'Some existing reasoning.'},
                    {'role': 'tool', 'tool_call_id': 'b', 'content': text}]
        parts = {2: [{'text': text, 'scope': copy.deepcopy(scope), 'block_id': 'b1'}],
                 4: [{'text': text, 'scope': copy.deepcopy(scope), 'block_id': 'b2'}]}
        return messages, parts

    def test_exact_reconstruction_and_originals_unchanged(self):
        messages, parts = self.fixture()
        old = copy.deepcopy((messages, parts))
        result, stats = project(messages, parts)
        self.assertTrue(stats['active'])
        result[0]['content'] = result[0]['content'].removesuffix(GUIDE)
        self.assertEqual(decode_texts([m['content'] for m in result]), [m['content'] for m in messages])
        self.assertEqual(result[1], messages[1]); self.assertEqual(result[3], messages[3])
        self.assertEqual((messages, parts), old)

    def test_versions_never_share(self):
        messages, parts = self.fixture()
        parts[4][0]['scope']['sources'] = [('mcp://catalog/item', 'v2')]
        result, stats = project(messages, parts)
        self.assertFalse(stats['active']); self.assertEqual(result, messages)

    def test_sources_never_share(self):
        messages, parts = self.fixture()
        parts[4][0]['scope']['sources'] = [('db://catalog/other', 'v1')]
        self.assertFalse(project(messages, parts)[1]['active'])

    def test_multisource_identity_requires_every_version(self):
        messages, parts = self.fixture()
        parts[2][0]['scope']['sources'].append(('db://table', 'v1'))
        parts[4][0]['scope']['sources'].append(('db://table', 'v2'))
        self.assertFalse(project(messages, parts)[1]['active'])

    def test_unmanaged_results_do_not_share(self):
        messages, parts = self.fixture()
        parts[4][0]['scope'] = None
        self.assertEqual(project(messages, parts)[0], messages)

    def test_tree_and_flat_equal_for_overlapping_subtrees(self):
        messages, parts = self.fixture()
        text = parts[2][0]['text']
        a, b = 'Header A\n'+text*4+'Tail A\n', 'Header B\n'+text*4+'Tail B\n'
        for idx, content in [(2,a),(4,b)]:
            messages[idx]['content'] = content; parts[idx][0]['text'] = content
        tree, _ = project(messages, parts, 'tree')
        flat, _ = project(messages, parts, 'flat')
        self.assertEqual(tree, flat)

    def test_small_payload_is_not_expanded(self):
        messages, parts = self.fixture()
        for i in (2,4):
            messages[i]['content'] = 'Small fact.\n'; parts[i][0]['text'] = messages[i]['content']
        self.assertEqual(project(messages, parts)[0], messages)

    def test_reserved_markers_and_mismatched_blocks_raise(self):
        messages, parts = self.fixture()
        messages[1]['content'] = '[[R:aaaaaaaaaaaa]]'
        with self.assertRaises(ValueError): project(messages, parts)
        messages, parts = self.fixture(); parts[2][0]['text'] += 'corruption'
        with self.assertRaises(ValueError): project(messages, parts)

    def test_missing_reference_and_colliding_identifiers_raise(self):
        with self.assertRaises(ValueError): decode_texts(['[[R:aaaaaaaaaaaa]]'])
        with self.assertRaises(ValueError):
            shared_plans([Node('a'*12, 'x'*200, identity='source A'),
                          Node('a'*12, 'x'*200, identity='source B')], 'tree')


if __name__ == '__main__':
    unittest.main()
