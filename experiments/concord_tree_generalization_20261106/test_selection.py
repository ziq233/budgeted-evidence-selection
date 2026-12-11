import copy
from pathlib import Path
import tempfile
import unittest

from .selection import MODES, project, render_nodes, validate_public
from .offline import refreshed_public


def fixture():
    return {'question': 'What timeout_seconds applies to the relay in Larch?', 'nodes': [
        {'id': 'x', 'parent': None, 'source': 'a.txt', 'text': 'All children inherit these settings. timeout_seconds = 37.', 'refs': []},
        {'id': 'y', 'parent': 'x', 'source': 'a.txt', 'text': 'Region Larch.', 'refs': []},
        {'id': 'z', 'parent': 'y', 'source': 'a.txt', 'text': 'Relay service.', 'refs': []},
        {'id': 'w', 'parent': None, 'source': 'b.txt', 'text': 'Unrelated archive.', 'refs': []}]}


class SelectionTests(unittest.TestCase):
    def test_budget_raw_evidence_metadata_and_pure_input(self):
        data = fixture()
        original = copy.deepcopy(data)
        for mode in MODES:
            for budget in (0, 100, 300, 1000):
                result = project(data, mode, budget)
                self.assertEqual(result['charged_bytes'], len(result['rendered'].encode()))
                if mode != 'full':
                    self.assertLessEqual(result['charged_bytes'], budget)
                self.assertEqual(data, original)

    def test_parent_closure_and_flat_join_equivalence(self):
        data = fixture()
        for budget in (100, 200, 350, 800):
            tree = project(data, 'tree_path_closure', budget)
            flat = project(data, 'flat_path_closure', budget)
            self.assertEqual(tree['rendered'], flat['rendered'])
            self.assertEqual(tree['trace'], flat['trace'])
            selected = set(tree['selected_ids'])
            for node in data['nodes']:
                if node['id'] in selected and node['parent']:
                    self.assertIn(node['parent'], selected)

    def test_gold_and_malformed_inputs_fail(self):
        data = fixture()
        data['evaluator'] = {'answer': 37}
        with self.assertRaises(ValueError):
            project(data, 'full', 1000)
        data = fixture()
        data['nodes'][0]['parent'] = 'z'
        with self.assertRaisesRegex(ValueError, 'Cyclic'):
            validate_public(data)
        data = fixture()
        data['nodes'][2]['refs'] = ['w']
        with self.assertRaisesRegex(ValueError, 'explicit'):
            validate_public(data)

    def test_actual_official_refresh_uses_new_parent(self):
        before = fixture()
        after = copy.deepcopy(before)
        after['nodes'][0]['text'] = after['nodes'][0]['text'].replace('37', '48')
        with tempfile.TemporaryDirectory() as folder:
            current, trace = refreshed_public(before, after, Path(folder) / 'sources')
        self.assertEqual(current, after)
        self.assertEqual(sum(t['changed'] for t in trace), 1)
        changed = next(t for t in trace if t['changed'])
        self.assertNotEqual(changed['version'], changed['before']['version'])
        self.assertIn('48', render_nodes(current, ['x']))


if __name__ == '__main__':
    unittest.main()
