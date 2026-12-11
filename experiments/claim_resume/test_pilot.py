import copy
import unittest

from experiments.claim_resume import pilot


class PilotTests(unittest.TestCase):
    def history(self):
        return [{'role': 'system', 'content': 'Preserve constraints'},
                {'role': 'user', 'content': 'Older requirement'},
                {'role': 'assistant', 'content': None, 'tool_calls': [{'id': 'read_previous'}]},
                {'role': 'tool', 'tool_call_id': 'read_previous', 'content': '[old raw rows]'},
                {'role': 'assistant', 'content': 'Earlier statement stays intact'}]

    def test_only_bound_tool_payload_is_projected_archive_immutable(self):
        history = self.history()
        before = copy.deepcopy(history)
        full = pilot.messages_for(history, {'ready': False}, pilot.ARMS[0])
        small = pilot.messages_for(history, {'ready': False}, pilot.ARMS[1])
        self.assertEqual(history, before)
        self.assertEqual(full[-1], small[-1])
        for i in [0, 1, 2, 4]:
            self.assertEqual(full[i], small[i])
        self.assertEqual(full[3]['tool_call_id'], small[3]['tool_call_id'])
        self.assertNotEqual(full[3]['content'], small[3]['content'])

    def test_missing_or_duplicate_binding_errors(self):
        for history in [self.history()[:3], self.history() + [self.history()[3]]]:
            with self.subTest(history=history), self.assertRaises(ValueError):
                pilot.messages_for(history, {}, pilot.ARMS[1])

    def test_wrong_answer_is_scored_but_invalid_schema_errors(self):
        expected = {'gates': {'ready': True}, 'action': 'advance'}
        _, ok = pilot.score('{"gates":{"ready":false},"action":"collect_more"}', expected)
        self.assertFalse(ok)
        for content in ['bad', '{"gates":{"ready":1},"action":"advance"}',
                        '{"gates":{"ready":true},"action":"advance","extra":0}']:
            with self.subTest(content=content), self.assertRaises(ValueError):
                pilot.score(content, expected)


if __name__ == '__main__':
    unittest.main()
