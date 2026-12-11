import unittest

from experiments.tree_projection import build, seed_context, evidence_cut, step_operation, source_scope


class ProjectionTests(unittest.TestCase):
    def test_no_stale_or_duplicate_evidence_after_multiple_changes(self):
        for case in build():
            state = seed_context(case)
            for step in case['steps']:
                for snapshot in step['updates']:
                    state.update(snapshot, dict(state.versions))
                cut = evidence_cut(case, state, step['target'], step['contract_query'])
                ids = {x['id'] for x in cut}
                self.assertFalse(ids & state.stale_by_versions())
                self.assertEqual(set().union(*(source_scope(case, k) for k in ids)),
                                 source_scope(case, step['target']))

    def test_direct_repairs_only_root_and_records_actual_dependencies(self):
        case = build()[0]; state = seed_context(case)
        calls = []
        def generated(spec, inputs):
            calls.append([x['id'] for x in inputs]); return 'Current assessment.'
        out = step_operation(case, case['steps'][0], 'direct_project', state, generated)
        self.assertEqual(out['repaired'], ['decision_target'])
        self.assertEqual(len(calls), 1)
        self.assertEqual(set(calls[0]), set(state.records['decision_target']['dependencies']))
        self.assertIn('note_0', state.stale_by_versions())
        self.assertNotIn('decision_target', state.stale_by_versions())
        # Second edit must invalidate the rewired root via its actual reads.
        for step in case['steps'][1:4]:
            step_operation(case, step, 'direct_project', state, generated)
        self.assertEqual(len(calls), 2)

    def test_detail_does_not_reuse_decision_or_trigger_hidden_calls(self):
        for case in build():
            state = seed_context(case)
            fail = lambda *_: self.fail('Detail question triggered hidden repair')
            out = step_operation(case, case['steps'][1], 'direct_project', state, fail)
            self.assertNotIn('decision_target', out['evidence_ids'])
            self.assertFalse(out['repaired'])

    def test_unrelated_updates_do_not_force_target_repairs(self):
        case = build()[0]; state = seed_context(case)
        generate = lambda *_: 'Assessment.'
        step_operation(case, case['steps'][0], 'direct_project', state, generate)
        step_operation(case, case['steps'][1], 'direct_project', state, generate)
        fail = lambda *_: self.fail('Unrelated edit repaired current root')
        step_operation(case, case['steps'][2], 'direct_project', state, fail)

    def test_reverted_content_does_not_bypass_explicit_stale_flag(self):
        case = build()[2]; state = seed_context(case)
        state.update(case['after'], dict(state.versions))
        reverted = dict(case['after'])
        reverted['doc_06.txt'] = case['before']['doc_06.txt']
        state.update(reverted, dict(state.versions))
        self.assertTrue(state.records['note_0']['stale'])
        cut = evidence_cut(case, state, 'decision_target', False)
        self.assertNotIn('note_0', [x['id'] for x in cut])


if __name__ == '__main__':
    unittest.main()
