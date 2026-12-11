import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

from experiments.context_recovery_choice.fixtures import build
from experiments.context_recovery_choice.index import EvidenceIndex
from experiments.context_recovery_choice.pilot import (
    ARMS, SYSTEM, TOOLS, dispatch, intake, patches, project, refresh_with_stock, trial,
)


class ProjectionTests(unittest.TestCase):
    def test_stock_runtime_refreshes_all_current_sources(self):
        with tempfile.TemporaryDirectory() as root:
            for case in build():
                self.assertEqual(refresh_with_stock(case, Path(root) / case['id']), case['after'])

    def test_tail_patch_preserves_exact_intake_prefix(self):
        for case in build():
            before = intake(case['before'])
            projected = project(case, 'tail_patch')
            self.assertEqual(projected[:len(before)], before)
            updates = json.loads(projected[-1]['content'])['version_updates']
            self.assertEqual({u['source'] for u in updates},
                             {p for p in case['before'] if case['before'][p] != case['after'][p]})

    def test_mask_preserves_every_pair_and_uses_current_versions(self):
        for case in build():
            expected_ids = {m['tool_call_id'] for m in intake(case['before']) if m['role'] == 'tool'}
            versions = EvidenceIndex(case['after']).versions
            for arm in ARMS:
                messages = project(case, arm)
                self.assertEqual(messages[0]['content'], SYSTEM)
                self.assertEqual({m['tool_call_id'] for m in messages if m['role'] == 'tool'}, expected_ids)
                resume = json.loads(messages[-1]['content'])
                self.assertNotIn('expected', resume)
                self.assertEqual(resume['question'], case['question'])
                for m in messages:
                    if m['role'] == 'tool' and arm != 'tail_patch':
                        for observation in json.loads(m['content']):
                            self.assertEqual(observation['version'], versions[observation['source']])
                            if 'text' in observation:
                                self.assertEqual(observation['text'], case['after'][observation['source']])

    def test_insert_delete_and_no_newline_patch_reconstruction(self):
        for old, new in [('a\nb\n', 'prefix\na\nc\n'), ('a\nb', 'b'), ('a', '')]:
            edits = patches({'file': old}, {'file': new})[0]['edits']
            lines = old.splitlines(keepends=True)
            for e in reversed(edits):
                i, j = e['old_lines']
                lines[i:j] = e['after'].splitlines(keepends=True)
            self.assertEqual(''.join(lines), new)

    def test_tools_error_without_substitution(self):
        index = EvidenceIndex({'f': 'value 2\n'})
        for name, args in [('read_sources', {'paths': ['absent']}),
                           ('read_lines', {'ranges': [{'source': 'f', 'start': 0, 'end': 1}]}),
                           ('read_lines', {'ranges': [{'source': 'f', 'start': 1, 'end': 2}]}),
                           ('search_evidence', {'query': 'value', 'k': True}),
                           ('read_sources', {'paths': ['f'], 'extra': 1})]:
            with self.assertRaises((ValueError, KeyError)):
                dispatch(index, SimpleNamespace(name=name, arguments=args), [])
        audit = []
        result = dispatch(index, SimpleNamespace(name='search_evidence', arguments={'query': 'value', 'k': 1}), audit)
        self.assertEqual(result[0]['text'], 'value 2\n')
        self.assertTrue(audit[0]['exact_equality'])
        region = dispatch(index, SimpleNamespace(name='read_lines', arguments={
            'ranges': [{'source': 'f', 'start': 1, 'end': 1}]}), [])
        self.assertEqual(region[0]['text'], 'value 2\n')

    def test_structured_finish_scores_values_without_prose_parser(self):
        case = build()[0]
        for answer, expected_correct in [(case['expected'], True),
                                         ({'python_min': '3.11', 'b200_count': 8}, False)]:
            with tempfile.TemporaryDirectory() as folder:
                provider = SimpleNamespace(trial_dir=Path(folder), attempts=1,
                    prompt_tokens=100, completion_tokens=20, total_tokens=120, cached_tokens=0,
                    chat=lambda messages, tools: SimpleNamespace(content='', tool_calls=[
                        SimpleNamespace(name='submit_answer', arguments={'answer': answer})]))
                result = trial(case, 'on_demand', '{"ready":true}', provider, 5)
                self.assertEqual(result['correct'], expected_correct)

    def test_free_text_final_explicitly_stops(self):
        provider = SimpleNamespace(chat=lambda messages, tools: SimpleNamespace(content='correct answer in prose', tool_calls=[]))
        with self.assertRaisesRegex(ValueError, 'omitted required submit_answer'):
            trial(build()[0], 'on_demand', '{"ready":true}', provider, 5)


if __name__ == '__main__':
    unittest.main()
