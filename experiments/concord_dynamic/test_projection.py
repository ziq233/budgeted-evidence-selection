import copy
import json
import unittest

from experiments.concord_demand.projection import project as old_project
from experiments.concord_demand.test_projection import part
from .projection import GUIDE, project, retrieval_state


def action(name, args, identity):
    return {'role': 'assistant', 'content': '', 'tool_calls': [
        {'id': identity, 'type': 'function', 'function': {'name': name, 'arguments': json.dumps(args)}}]}


def fixture():
    blocks = [part('alpha alpha alpha fact', 'doc-a', block='a'),
              part('beta beta related fact', 'doc-b', block='b')]
    stock = [{'role': 'system', 'content': 'Rules'}, {'role': 'user', 'content': 'alpha'},
             action('grep', {'pattern': 'alpha'}, 'old'),
             {'role': 'tool', 'tool_call_id': 'old', 'content': ''.join(b['text'] for b in blocks)},
             action('grep', {'pattern': 'beta'}, 'new'),
             {'role': 'tool', 'tool_call_id': 'new', 'content': 'latest result'}]
    return stock, {3: blocks, 5: [part('latest result', 'doc-c', block='c')]}


class DynamicTests(unittest.TestCase):
    def test_baselines_unchanged_and_input_immutable(self):
        stock, parts = fixture(); previous = copy.deepcopy((stock, parts))
        for mode in ('stock', 'flat'):
            self.assertEqual(project(stock, parts, mode, 30), old_project(stock, parts, mode, 30))
        project(stock, parts, 'dynamic', 30)
        self.assertEqual((stock, parts), previous)

    def test_new_retrieval_intent_can_change_selection(self):
        stock, parts = fixture()
        before, _ = project(stock, parts, 'dynamic', 30)
        stock[4] = action('grep', {'pattern': 'beta related fact'}, 'new')
        after, stats = project(stock, parts, 'dynamic', 30)
        self.assertNotEqual(before, after)
        self.assertIn(parts[3][1]['text'], after[3]['content'])
        self.assertLessEqual(stats['old_kept_bytes'], 30)

    def test_actual_read_scope_prioritized_and_latest_preserved(self):
        stock, parts = fixture()
        stock[4] = action('read_file', {'path': 'doc-b'}, 'new')
        parts[5][0]['scope']['sources'] = [('doc-b', 'v1')]
        output, stats = project(stock, parts, 'dynamic', 30)
        self.assertIn(parts[3][1]['text'], output[3]['content'])
        self.assertNotIn(parts[3][0]['text'], output[3]['content'])
        self.assertEqual(output[5], stock[5])
        self.assertEqual(output[4], stock[4])
        self.assertEqual(output[0]['content'], stock[0]['content'] + GUIDE)
        self.assertEqual(stats['access_ranks'], [2, 0])

    def test_source_versions_do_not_cross(self):
        stock, parts = fixture(); stock[4] = action('read_file', {'path': 'doc-b'}, 'new')
        parts[5][0]['scope']['sources'] = [('doc-b', 'v2')]
        _, stats = project(stock, parts, 'dynamic', 30)
        self.assertEqual(stats['access_ranks'], [2, 2])

    def test_answer_and_prose_not_selection_signals(self):
        stock, parts = fixture(); original = project(stock, parts, 'dynamic', 30)[1]
        stock.append(action('answer', {'text': 'CANARY beta beta'}, 'ans'))
        stock[-1]['content'] = 'CANARY beta beta beta'
        updated = project(stock, parts, 'dynamic', 30)[1]
        for key in ('kept_positions', 'scores', 'access_ranks', 'recent_retrieval_events'):
            self.assertEqual(original[key], updated[key])
        self.assertNotIn('CANARY', str(updated['recent_retrieval_events']))

    def test_unexecuted_call_not_a_signal_and_window_expires(self):
        stock, parts = fixture(); stock.append(action('read_file', {'path': 'doc-b'}, 'pending'))
        self.assertEqual(retrieval_state(stock, parts)[2], {})
        stock.pop()
        for identity in ('third', 'fourth'):
            stock.extend([action('grep', {'pattern': identity}, identity),
                          {'role': 'tool', 'tool_call_id': identity, 'content': ''}])
        recent, pattern, _ = retrieval_state(stock, parts)
        self.assertEqual(len(recent), 2)
        self.assertEqual(pattern, 'fourth')

    def test_no_omission_means_no_new_guide_or_prompt_difference(self):
        stock, parts = fixture()
        self.assertEqual(project(stock, parts, 'dynamic', 10000)[0], stock)

    def test_unmanaged_refresh_notices_preserved(self):
        stock, parts = fixture(); parts[3][0]['scope'] = None
        stock.append({'role': 'system', 'content': 'Refresh required'})
        output, _ = project(stock, parts, 'dynamic', 0)
        self.assertIn(parts[3][0]['text'], output[3]['content'])
        self.assertEqual(output[-1], stock[-1])

    def test_errors_are_explicit(self):
        stock, parts = fixture(); stock[4]['tool_calls'][0]['function']['arguments'] = 'broken'
        with self.assertRaises(json.JSONDecodeError): project(stock, parts, 'dynamic')
        stock, parts = fixture(); parts[3][0]['text'] += 'mismatch'
        with self.assertRaises(ValueError): project(stock, parts, 'dynamic')
        with self.assertRaises(ValueError): project(*fixture(), 'unknown')


if __name__ == '__main__':
    unittest.main()
