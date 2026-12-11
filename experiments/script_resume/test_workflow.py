import copy
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

from experiments.script_resume import task, workflow, pilot


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'workspace'
        self.recorder, self.checkpoint = task.capture(self.root)

    def repair(self, checkpoint=None):
        return workflow.repair(self.root, checkpoint or self.checkpoint, self.recorder.history)

    def test_existing_scripts_and_observed_edges_without_rewriting(self):
        for name in task.SCRIPTS:
            self.assertEqual((self.root / name).read_bytes(), (task.ROOT / 'examples/continuation' / name).read_bytes())
        first, second = self.checkpoint['body']['steps']
        self.assertEqual(set(first['reads']), {'clean_sales.py', 'sales.csv'})
        self.assertEqual(set(first['writes']), {'cleaned.csv'})
        self.assertEqual(set(second['reads']), {'summarize_sales.py', 'cleaned.csv'})
        self.assertEqual(set(second['writes']), {'summary.json', 'report.html'})
        indices, resources = workflow.closure([first, second], task.GOALS)
        self.assertEqual(indices, [0, 1])
        self.assertEqual(len(resources), 6)

    def test_unchanged_requires_no_script_execution(self):
        result = self.repair()
        self.assertEqual(result['cost']['script_runs'], 0)
        self.assertEqual([a['action'] for a in result['actions']], ['reuse', 'reuse'])
        task.verify_artifacts(self.root, task.oracle(self.root))

    def test_new_valid_row_repairs_both_steps_and_actual_html(self):
        task.mutate(self.root, 'valid_row_added')
        result = self.repair()
        self.assertEqual(result['cost']['script_runs'], 2)
        expected = task.oracle(self.root)
        self.assertEqual(expected['total'], '173.50')
        self.assertEqual(expected['valid_rows'], 7)
        task.verify_artifacts(self.root, expected)

    def test_filtered_row_runs_cleaner_only_with_output_equality(self):
        original = (self.root / 'summary.json').read_bytes()
        task.mutate(self.root, 'invalid_row_added')
        result = self.repair()
        self.assertEqual(result['cost']['script_runs'], 1)
        self.assertEqual([a['action'] for a in result['actions']], ['execute', 'reuse'])
        self.assertEqual((self.root / 'summary.json').read_bytes(), original)
        task.verify_artifacts(self.root, task.oracle(self.root))

    def test_output_tampering_is_not_mistaken_for_current_result(self):
        (self.root / 'summary.json').write_text('{}')
        result = self.repair()
        self.assertEqual([a['action'] for a in result['actions']], ['reuse', 'execute'])
        task.verify_artifacts(self.root, task.oracle(self.root))

    def test_cleaned_output_tampering_is_repaired_before_downstream_reuse(self):
        (self.root / 'cleaned.csv').write_text('wrong')
        result = self.repair()
        self.assertEqual([a['action'] for a in result['actions']], ['execute', 'reuse'])
        task.verify_artifacts(self.root, task.oracle(self.root))

    def test_new_unread_file_does_not_invalidate_task(self):
        (self.root / 'note.txt').write_text('unrelated')
        self.assertEqual(self.repair()['cost']['script_runs'], 0)

    def test_source_change_rejected_before_reexecution(self):
        original = (self.root / 'summary.json').read_bytes()
        path = self.root / 'clean_sales.py'
        path.write_text(path.read_text() + '\n# edited\n')
        with self.assertRaisesRegex(ValueError, 'source changed'):
            self.repair()
        self.assertEqual((self.root / 'summary.json').read_bytes(), original)

    def test_missing_input_errors_without_using_old_summary(self):
        (self.root / 'sales.csv').rename(self.root / 'sales.backup.csv')
        with self.assertRaisesRegex(RuntimeError, 'failed; no retry'):
            self.repair()

    def test_checkpoint_history_and_evidence_tampering_fail(self):
        bad = copy.deepcopy(self.checkpoint)
        bad['body']['goals'] = ['cleaned.csv']
        with self.assertRaisesRegex(ValueError, 'authentication'):
            self.repair(bad)
        evidence = self.repair()
        evidence['verified_resources'].append('not-verified.txt')
        with self.assertRaisesRegex(ValueError, 'evidence authentication'):
            workflow.project(self.recorder.history, self.checkpoint, evidence, 'evidence_clear')
        self.recorder.history[1]['content'] += ' edited'
        with self.assertRaisesRegex(ValueError, 'history changed'):
            self.repair()

    def test_three_arm_projection_keeps_user_constraints_and_matches_when_covered(self):
        evidence = self.repair()
        before = copy.deepcopy(self.recorder.history)
        ordinary, a = workflow.project(before, self.checkpoint, evidence, 'ordinary_clear')
        selected, b = workflow.project(before, self.checkpoint, evidence, 'evidence_clear')
        self.assertEqual(ordinary, selected)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 8)
        for old, new in zip(before, selected):
            if old['role'] != 'tool':
                self.assertEqual(old, new)
            else:
                self.assertEqual({k: v for k, v in old.items() if k != 'content'},
                                 {k: v for k, v in new.items() if k != 'content'})
        self.assertEqual(self.recorder.history, before)

    def test_uncovered_tool_payload_is_preserved_by_evidence_policy(self):
        (self.root / 'note.txt').write_text('not covered by report outputs')
        self.recorder.read('note.txt')
        self.checkpoint = self.recorder.seal(task.GOALS)
        evidence = self.repair()
        ordinary, _ = workflow.project(self.recorder.history, self.checkpoint, evidence, 'ordinary_clear')
        selected, _ = workflow.project(self.recorder.history, self.checkpoint, evidence, 'evidence_clear')
        self.assertNotEqual(ordinary[-1]['content'], selected[-1]['content'])
        self.assertEqual(selected[-1]['content'], 'not covered by report outputs')

    def test_changed_runtime_dependency_rejected(self):
        bad = copy.deepcopy(self.checkpoint)
        step = bad['body']['steps'][0]
        name = next(iter(step['runtime']['stdlib_files']))
        step['runtime']['stdlib_files'][name] = {'exists': False}
        bad['hmac_sha256'] = workflow.seal(bad['body'])
        with self.assertRaisesRegex(ValueError, 'standard library dependency changed'):
            self.repair(bad)

    def test_caught_observation_failure_does_not_make_execution_successful(self):
        source = self.root / 'caught.py'
        source.write_text('try:\n    open("../must-not-write.txt", "w")\nexcept ValueError:\n    pass\nprint("pretend success")\n')
        with self.assertRaisesRegex(RuntimeError, 'caught an observation failure'):
            workflow.run_script(self.root, source.name, workflow.fingerprint(source)['sha256'], sys.executable)
        self.assertFalse((self.root.parent / 'must-not-write.txt').exists())

    def test_bad_schema_errors_but_wrong_answer_is_scored(self):
        expected = task.oracle(self.root)
        wrong = {**expected, 'total': '1.00'}
        self.assertFalse(pilot.score(json.dumps(wrong), expected)[1])
        with self.assertRaisesRegex(ValueError, 'schema'):
            pilot.score(json.dumps({**expected, 'valid_rows': True}), expected)

    def test_actual_scenarios_have_equal_projection_inputs_before_api(self):
        cases = []
        for condition in task.CONDITIONS:
            cases.append(task.prepare_case(Path(self.temp.name) / condition, condition))
        self.assertEqual([case['script_runs'] for case in cases], [0, 2, 1])
        self.assertTrue(all(case['ordinary_equals_evidence'] for case in cases))


if __name__ == '__main__':
    unittest.main()
