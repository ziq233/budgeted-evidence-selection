"""Real recorded executions and independent oracles for four synthetic tasks."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from experiments.session_revalidation import core, pause_checkpoint, resume_scenarios
from experiments.session_revalidation.live_pilot import RecordedTools


class ResumeScenarioTests(unittest.TestCase):
    def build(self, root, scenario):
        workspace = root / 'workspace'
        spec = resume_scenarios.create(workspace, scenario)
        index = root / 'recording.sqlite3'
        recorder = core.Recorder(workspace, index)
        executor = RecordedTools(workspace, spec['scripts'], recorder)
        for action in spec['actions']:
            executor.execute(action)
        self.assertEqual(executor.seq, 10)
        self.assertFalse((workspace / 'result.json').exists())
        self.assertFalse((workspace / 'report.txt').exists())
        self.assertEqual(json.loads((workspace / 'prepared.json').read_text())['result'],
                         resume_scenarios.expected(workspace, scenario))
        return workspace, spec, index, recorder, executor

    @staticmethod
    def run_script(executor, script):
        return executor.execute({'id': 'test_' + script, 'type': 'function',
                                 'function': {'name': 'run_python',
                                              'arguments': json.dumps({'path': script})}})

    def check_recomputation(self, scenario):
        with tempfile.TemporaryDirectory() as directory:
            workspace, spec, index, recorder, executor = self.build(Path(directory), scenario)
            try:
                # The fixture independently moves the main producer outside the tail.
                checkpoint = pause_checkpoint.capture_pause(workspace, index, spec['pause_goals'], 64, window=4)
                self.assertTrue(set(spec['tracked_inputs']) <= set(checkpoint['selection']['selected_paths']))
                self.assertEqual(checkpoint['selection']['goal_seed_ids'], [4])
                self.assertTrue(set(checkpoint['selection']['goal_seed_ids']).isdisjoint(range(7, 11)))
                self.assertTrue(set(spec['watch_paths']).isdisjoint(checkpoint['selection']['selected_paths']))
                archive = hashlib.sha256((workspace / 'archive.json').read_bytes()).hexdigest()
                before = resume_scenarios.expected(workspace, scenario)
                path = resume_scenarios.mutate(workspace, scenario, 'main_changed')
                self.assertEqual(path, spec['mutation_path'])
                self.assertNotEqual(before, resume_scenarios.expected(workspace, scenario))
                self.assertEqual(core.revalidate(workspace, index, 'closure', window=4)['changed_paths'], [])
                checked = pause_checkpoint.check_pause(workspace, index, checkpoint)
                self.assertEqual(checked['changed_since_pause'], [spec['mutation_path']])
                self.assertEqual(checked['goal_affected_ids'], [4])
                # Publishing old intermediate bytes must fail business validation.
                self.run_script(executor, 'publish.py')
                self.assertFalse(resume_scenarios.evaluate(workspace, scenario)['correct'])
                self.run_script(executor, 'prepare.py')
                self.run_script(executor, 'publish.py')
                self.assertTrue(resume_scenarios.evaluate(workspace, scenario)['correct'])
                self.assertEqual(hashlib.sha256((workspace / 'archive.json').read_bytes()).hexdigest(), archive)
            finally:
                recorder.close()

    def test_cohort_recomputes_participant_membership(self):
        self.check_recomputation('cohort')

    def test_literature_recomputes_screened_paper_set(self):
        self.check_recomputation('literature')

    def test_validation_recomputes_violation_set(self):
        self.check_recomputation('validation')

    def test_manuscript_recomputes_citation_mapping(self):
        self.check_recomputation('manuscript')

    def test_explicit_watch_captures_future_style_without_pretending_it_was_recorded(self):
        for scenario in resume_scenarios.SCENARIOS:
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as directory:
                workspace, spec, index, recorder, executor = self.build(Path(directory), scenario)
                try:
                    before, _ = core.snapshots(workspace, spec['watch_paths'])
                    selection = pause_checkpoint.capture_pause(workspace, index, spec['pause_goals'], 64)
                    resume_scenarios.mutate(workspace, scenario, 'watch_changed')
                    after, _ = core.snapshots(workspace, spec['watch_paths'])
                    self.assertNotEqual(before['style.txt'], after['style.txt'])
                    self.assertEqual(before['publish.py'], after['publish.py'])
                    self.assertEqual(pause_checkpoint.check_pause(workspace, index, selection)['changed_since_pause'], [])
                    self.run_script(executor, 'publish.py')
                    self.assertTrue(resume_scenarios.evaluate(workspace, scenario)['correct'])
                finally:
                    recorder.close()

    def test_unchanged_and_archive_drift_do_not_require_main_recomputation(self):
        for scenario in resume_scenarios.SCENARIOS:
            for condition in ('unchanged', 'archive_changed'):
                with self.subTest(scenario=scenario, condition=condition), tempfile.TemporaryDirectory() as directory:
                    workspace, spec, index, recorder, executor = self.build(Path(directory), scenario)
                    try:
                        expected = resume_scenarios.expected(workspace, scenario)
                        archive = (workspace / 'archive.json').read_bytes()
                        checkpoint = pause_checkpoint.capture_pause(workspace, index, spec['pause_goals'], 64)
                        resume_scenarios.mutate(workspace, scenario, condition)
                        self.assertEqual(resume_scenarios.expected(workspace, scenario), expected)
                        self.assertEqual(pause_checkpoint.check_pause(workspace, index, checkpoint)['changed_since_pause'], [])
                        all_changes = core.revalidate(workspace, index, 'all')['changed_paths']
                        self.assertEqual(all_changes, [] if condition == 'unchanged' else ['reference_rules.json'])
                        self.run_script(executor, 'publish.py')
                        self.assertTrue(resume_scenarios.evaluate(workspace, scenario)['correct'])
                        self.assertEqual((workspace / 'archive.json').read_bytes(), archive)
                    finally:
                        recorder.close()

    def test_missing_input_and_changed_code_are_explicit_boundaries(self):
        for scenario in resume_scenarios.SCENARIOS:
            for condition in ('deleted_input', 'changed_script'):
                with self.subTest(scenario=scenario, condition=condition), tempfile.TemporaryDirectory() as directory:
                    workspace, spec, index, recorder, executor = self.build(Path(directory), scenario)
                    try:
                        checkpoint = pause_checkpoint.capture_pause(workspace, index, spec['pause_goals'], 64)
                        path = resume_scenarios.mutate(workspace, scenario, condition)
                        self.assertEqual(pause_checkpoint.check_pause(workspace, index, checkpoint)['changed_since_pause'], [path])
                        if condition == 'deleted_input':
                            result = resume_scenarios.evaluate(workspace, scenario)
                            self.assertFalse(result['correct'])
                            self.assertEqual(result['missing_inputs'], [spec['deleted_input_path']])
                            with self.assertRaises(FileNotFoundError):
                                self.run_script(executor, 'prepare.py')
                        else:
                            with self.assertRaisesRegex(ValueError, 'Only unchanged fixture scripts'):
                                self.run_script(executor, 'prepare.py')
                    finally:
                        recorder.close()

    def test_mutation_rejects_an_unmarked_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            protected = workspace / 'subjects.json'
            protected.write_text('preserve this unrelated file')
            with self.assertRaises(FileNotFoundError):
                resume_scenarios.mutate(workspace, 'cohort', 'deleted_input')
            self.assertEqual(protected.read_text(), 'preserve this unrelated file')


if __name__ == '__main__':
    unittest.main()
