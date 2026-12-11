"""Production-time and provenance tests for mediated local reads."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.session_revalidation import observed_resume as observed


class ObservedResumeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.key = b'public-unit-test-receipt-key-never-production'
        self.environment = {}
        self.write('value.json', '{"n":2}')
        self.write('compute.py', "def produce(ctx):\n    return {'n': ctx.read_json('value.json')['n'] * 3}\n")
        self.write('report.py', "def produce(ctx):\n    return {'report': str(ctx.result('compute')['n'])}\n")

    def tearDown(self):
        self.temp.cleanup()

    def write(self, path, text):
        (self.root / path).write_text(text)

    def recorder(self, **kwargs):
        return observed.Recorder(self.root, environment=self.environment,
            hmac_key=self.key, messages=[{'role': 'user', 'content': 'Make a report.'}], **kwargs)

    def produce(self):
        recorder = self.recorder()
        recorder.run('compute', 'compute.py')
        recorder.run('report', 'report.py')
        return recorder

    def check(self, cp, messages, **kwargs):
        return observed.check(self.root, cp, messages, environment=self.environment,
                              hmac_key=self.key, **kwargs)

    def test_automatic_read_and_parent_edges_bind_actual_messages(self):
        recorder = self.produce()
        cp = recorder.pause(['report'])
        self.assertEqual(cp['steps'][0]['observations'], ['o1', 'o2'])
        self.assertEqual(cp['steps'][1]['parents'], ['compute'])
        self.assertEqual(cp['observations'][0]['selector'], {'kind': 'file', 'path': 'compute.py'})
        self.assertEqual(cp['observations'][1]['selector'], {'kind': 'file', 'path': 'value.json'})
        payload = json.loads(recorder.messages[cp['steps'][0]['message_index']]['content'])
        self.assertEqual(payload['value'], {'n': 6})
        self.assertEqual(payload['output_sha256'], cp['steps'][0]['output_sha256'])
        bundle = self.check(cp, recorder.messages)
        self.assertEqual(bundle['reusable_result_ids'], ['compute', 'report'])
        self.assertEqual(bundle['model_calls'], 0)

    def test_drift_before_pause_is_not_disguised_by_current_pause_state(self):
        recorder = self.produce()
        self.write('value.json', '{"n":4}')
        cp = recorder.pause(['report'])
        self.assertEqual(cp['pause_drift']['affected_results'], ['compute', 'report'])
        bundle = self.check(cp, recorder.messages)
        self.assertEqual(bundle['changed_since_pause'], [])
        self.assertEqual(bundle['changed_since_production'], ['o2'])
        self.assertEqual(bundle['affected_results'], ['compute', 'report'])
        self.assertEqual(bundle['reusable_result_ids'], [])

    def test_production_a_pause_b_current_a_keeps_original_scoped_candidate(self):
        recorder = self.produce()
        old = (self.root / 'value.json').read_text()
        self.write('value.json', '{"n":4}')
        cp = recorder.pause(['report'])
        self.write('value.json', old)
        bundle = self.check(cp, recorder.messages)
        self.assertEqual(bundle['changed_since_production'], [])
        self.assertEqual(bundle['changed_since_pause'], ['o2'])
        self.assertEqual(bundle['reusable_result_ids'], ['compute', 'report'])

    def test_selected_goal_ignores_unrelated_recent_result(self):
        recorder = self.produce()
        self.write('side.json', '{"x":1}')
        self.write('side.py', "def produce(ctx):\n    return ctx.read_json('side.json')\n")
        recorder.run('side', 'side.py')
        cp = recorder.pause(['report'])
        self.write('side.json', '{"x":2}')
        bundle = self.check(cp, recorder.messages)
        self.assertEqual(bundle['scope']['unselected_results'], ['side'])
        self.assertEqual(bundle['scope']['selected_observations'], ['o1', 'o2', 'o3'])
        self.assertEqual(bundle['affected_results'], [])

    def test_parent_return_and_run_return_are_deep_copies(self):
        recorder = self.recorder()
        value = recorder.run('compute', 'compute.py')
        value['n'] = 999
        self.write('mutator.py', "def produce(ctx):\n    data = ctx.result('compute')\n    data['n'] = 100\n    return data\n")
        recorder.run('mutator', 'mutator.py')
        cp = recorder.pause(['mutator'])
        self.assertEqual(cp['steps'][0]['value'], {'n': 6})
        self.assertEqual(cp['steps'][1]['value'], {'n': 100})
        messages = recorder.messages
        messages.clear()
        self.assertEqual(len(recorder.messages), 5)

    def test_repeated_selector_changes_fail_and_poison_recorder(self):
        self.write('unstable.py', "from pathlib import Path\ndef produce(ctx):\n"
            "    before = ctx.read_text('value.json')\n"
            "    (Path(__file__).parent / 'value.json').write_text('changed')\n"
            "    return ctx.read_text('value.json')\n")
        recorder = self.recorder()
        with self.assertRaisesRegex(ValueError, 'same selector changed'):
            recorder.run('bad', 'unstable.py')
        self.assertEqual(len(recorder.messages), 1)
        with self.assertRaisesRegex(ValueError, 'recorder failed'):
            recorder.pause(['bad'])
        with self.assertRaises(ValueError):
            recorder.run('bad', 'compute.py')

    def test_changed_at_end_of_step_is_detected_without_second_consumer_read(self):
        self.write('unstable.py', "from pathlib import Path\ndef produce(ctx):\n"
            "    data = ctx.read_text('value.json')\n"
            "    (Path(__file__).parent / 'value.json').write_text('changed')\n"
            "    return data\n")
        recorder = self.recorder()
        with self.assertRaisesRegex(ValueError, 'inputs changed during production'):
            recorder.run('bad', 'unstable.py')
        with self.assertRaises(ValueError):
            recorder.pause(['bad'])

    def test_duplicate_reads_count_physical_cost_without_duplicate_observation(self):
        self.write('repeat.py', "def produce(ctx):\n    ctx.read_text('value.json')\n    return ctx.read_text('value.json')\n")
        recorder = self.recorder()
        recorder.run('repeat', 'repeat.py')
        cp = recorder.pause(['repeat'])
        self.assertEqual(len(cp['observations']), 2)
        self.assertEqual(cp['record_cost']['observe_calls'], 5)
        self.assertEqual(cp['record_cost']['file_reads'], 5)

    def test_producer_change_marks_result_and_check_does_not_execute_it(self):
        recorder = self.produce()
        cp = recorder.pause(['report'])
        self.write('compute.py', "raise RuntimeError('must not run during check')\n")
        bundle = self.check(cp, recorder.messages)
        self.assertEqual(bundle['changed_since_production'], ['o1'])
        self.assertEqual(bundle['affected_results'], ['compute', 'report'])

    def test_same_selector_across_steps_keeps_distinct_production_facts(self):
        recorder = self.recorder()
        recorder.run('first', 'compute.py')
        self.write('value.json', '{"n":5}')
        recorder.run('second', 'compute.py')
        cp = recorder.pause(['first', 'second'])
        bundle = self.check(cp, recorder.messages)
        self.assertEqual(bundle['affected_results'], ['first'])
        self.assertEqual(bundle['reusable_result_ids'], ['second'])
        self.assertEqual(bundle['cost']['observe_calls'], 4)

    def test_key_receipt_output_and_history_tampering_fail_before_current_read(self):
        recorder = self.produce()
        cp = recorder.pause(['report'])
        variants = []
        bad = copy.deepcopy(cp)
        bad['observations'][1]['fact']['sha256'] = '0' * 64
        variants.append((bad, recorder.messages, self.key))
        variants.append((cp, recorder.messages + [{'role': 'user', 'content': 'Changed.'}], self.key))
        variants.append((cp, recorder.messages, b'x' * 32))
        bad = copy.deepcopy(cp)
        bad['steps'][0]['value'] = {'n': 100}
        unsigned = {k: v for k, v in bad.items() if k != 'authentication'}
        bad['authentication'] = observed._seal(unsigned, self.key)
        variants.append((bad, recorder.messages, self.key))
        for checkpoint, messages, key in variants:
            with patch.object(observed.receipt_tools, 'observe') as probe:
                with self.assertRaises(ValueError):
                    observed.check(self.root, checkpoint, messages, environment={}, hmac_key=key)
                probe.assert_not_called()

    def test_cumulative_budget_includes_producer_and_stability_reads(self):
        size = len((self.root / 'compute.py').read_bytes()) + len((self.root / 'value.json').read_bytes())
        recorder = self.recorder(limits={'file_bytes': 2 * size - 1})
        with self.assertRaisesRegex(ValueError, 'budget'):
            recorder.run('compute', 'compute.py')
        with self.assertRaises(ValueError):
            recorder.pause(['compute'])

    def test_environment_values_are_not_in_receipts_or_rendered_notice(self):
        private = 'synthetic-env-private-value'
        self.environment['MODE'] = private
        self.write('env.py', "def produce(ctx):\n    return {'configured': ctx.env('MODE') is not None}\n")
        recorder = self.recorder()
        recorder.run('env', 'env.py')
        cp = recorder.pause(['env'])
        self.assertNotIn(private, json.dumps(cp))
        self.assertNotIn(private, json.dumps(recorder.messages))
        self.environment['MODE'] = ''
        bundle = self.check(cp, recorder.messages)
        self.assertEqual(bundle['affected_results'], ['env'])
        self.assertNotIn(private, observed.render(bundle))

    def test_direct_python_io_is_explicitly_outside_receipt_coverage(self):
        self.write('bypass.py', "import json\nfrom pathlib import Path\ndef produce(ctx):\n"
            "    return json.loads((Path(__file__).parent / 'value.json').read_text())\n")
        recorder = self.recorder()
        recorder.run('bypass', 'bypass.py')
        cp = recorder.pause(['bypass'])
        self.write('value.json', '{"n":100}')
        bundle = self.check(cp, recorder.messages)
        self.assertEqual(len(cp['observations']), 1)  # Producer source only.
        self.assertEqual(bundle['affected_results'], [])
        self.assertEqual(bundle['scope']['coverage'], 'mediated_calls_only')
        self.assertIn('not correctness', bundle['assurance'])

    def test_invalid_goals_unknown_parent_and_failed_program_are_explicit(self):
        recorder = self.produce()
        with self.assertRaises(ValueError):
            recorder.pause(['unknown'])
        self.write('bad.py', "def produce(ctx):\n    return ctx.result('missing')\n")
        with self.assertRaises(ValueError):
            recorder.run('bad', 'bad.py')
        with self.assertRaises(ValueError):
            recorder.pause(['report'])

    def test_caught_read_decode_json_and_parent_errors_still_poison_step(self):
        (self.root / 'invalid.txt').write_bytes(b'\xff')
        self.write('invalid.json', '{not-json}')
        operations = ["ctx.read_text('invalid.txt')", "ctx.read_json('invalid.json')",
                      "ctx.result('missing')"]
        for operation in operations:
            self.write('caught.py', "def produce(ctx):\n    try:\n        " + operation +
                "\n    except Exception:\n        return {'claimed': 'success'}\n")
            recorder = self.recorder()
            with self.subTest(operation=operation), self.assertRaisesRegex(ValueError, 'caught a failed'):
                recorder.run('caught', 'caught.py')
            self.assertEqual(len(recorder.messages), 1)
            with self.assertRaises(ValueError):
                recorder.pause(['caught'])

    def test_caught_budget_error_cannot_publish_or_continue_reading(self):
        self.write('caught.py', "def produce(ctx):\n"
            "    try:\n        ctx.read_text('value.json')\n"
            "    except Exception:\n        pass\n"
            "    try:\n        ctx.read_text('value.json')\n"
            "    except Exception:\n        return 'claimed-success'\n")
        source_size = (self.root / 'caught.py').stat().st_size
        recorder = self.recorder(limits={'file_bytes': source_size})
        with patch.object(observed.receipt_tools, 'observe', wraps=observed.receipt_tools.observe) as tool:
            with self.assertRaisesRegex(ValueError, 'caught a failed'):
                recorder.run('caught', 'caught.py')
            self.assertEqual(tool.call_count, 2)  # Source and failed data read; never retry.
        self.assertEqual(len(recorder.messages), 1)

    def test_existing_history_tool_id_collision_rejected_before_source_read(self):
        prefix = [{'role': 'assistant', 'tool_calls': [{'id': 'observed:compute'}]},
                  {'role': 'tool', 'tool_call_id': 'observed:compute', 'content': 'prior result'}]
        recorder = observed.Recorder(self.root, environment={}, hmac_key=self.key, messages=prefix)
        with patch.object(observed.receipt_tools, 'observe') as tool:
            with self.assertRaisesRegex(ValueError, 'collides'):
                recorder.run('compute', 'compute.py')
            tool.assert_not_called()


if __name__ == '__main__':
    unittest.main()
