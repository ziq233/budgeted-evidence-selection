"""Offline tests: real fixture execution plus explicitly fake model responses."""
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.session_revalidation import observed_live_pilot as old
from experiments.session_revalidation import resume_execution_pilot as pilot
from experiments.session_revalidation import resume_execution_plan as recovery
from experiments.session_revalidation.test_observed_live_pilot import config, response, Opener


class ScriptedClient(pilot.Client):
    """Test-only oracle-aware script; never selected by the live CLI."""
    def complete(self, messages, folder):
        row = next(e for e in self.protocol['order'] if e['trial'] == folder.name)
        expected = pilot.load(self.output / 'seeds' / row['case'] / 'metadata.json')['expected_report']
        affected = pilot.load(folder / 'check.json')['affected_results']
        calls = []
        if affected and row['policy'] == 'sequential':
            calls += [('run_observed_program', {'result_id': name, 'path': 'programs/' + name + '.py'}) for name in ('aggregate', 'report')]
        elif affected and row['policy'] == 'batch':
            calls.append(('run_resume_plan', {'goal_id': 'report'}))
        calls.append(('publish_report', {'content': json.dumps(expected)}))
        initial_len = len(pilot.load(folder / 'initial_messages.json'))
        round_no = sum(m['role'] == 'assistant' for m in messages[initial_len:])
        if round_no < len(calls):
            name, args = calls[round_no]
            msg = {'role': 'assistant', 'content': None, 'tool_calls': [{'id': 'fake-' + str(round_no),
                'type': 'function', 'function': {'name': name, 'arguments': json.dumps(args)}}]}
            body = response(msg, finish='tool_calls')
        else:
            body = response({'role': 'assistant', 'content': json.dumps(expected)})
        self.opener = Opener(body)
        return super().complete(messages, folder)


class PilotTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def prepared(self):
        out = self.root / 'pilot'
        with patch.object(pilot, 'load_config', return_value=config()):
            protocol = pilot.prepare(out)
        return out, protocol

    def test_all_inputs_frozen_and_only_actual_proactive_result_added(self):
        out, protocol = self.prepared()
        self.assertEqual(len(protocol['order']), 18)
        self.assertFalse(list(out.rglob('requests.jsonl')))
        old.frozen_unchanged(out)
        for family, condition in pilot.CASES:
            case = family + '__' + condition
            seed = out / 'seeds' / case
            prefix = pilot.load(seed / 'messages.json')
            initials = {}
            for arm in pilot.POLICIES:
                trial = out / 'trials' / (case + '__' + arm + '__r1')
                initial = pilot.load(trial / 'initial_messages.json')
                initials[arm] = initial
                self.assertEqual(initial[:-1], prefix)
                auto = pilot.load(trial / 'proactive.json')
                affected = pilot.load(trial / 'check.json')['affected_results']
                self.assertFalse((trial / 'workspace/final_report.json').exists())
                if arm == 'proactive' and affected:
                    self.assertEqual(auto['result']['value'], pilot.load(seed / 'metadata.json')['expected_report'])
                    self.assertEqual(auto['result']['executed_result_ids'], ['aggregate', 'report'])
                    self.assertEqual(sum(a['name'] == 'run_observed_program' for a in auto['actions']), 2)
                else:
                    self.assertIsNone(auto['result'])
                    self.assertEqual(auto['actions'], [])
            self.assertEqual(initials['sequential'], initials['batch'])
            if not affected:
                self.assertEqual(initials['batch'], initials['proactive'])
        self.assertEqual(pilot.tools_for('batch'), pilot.tools_for('proactive'))
        with self.assertRaises(FileExistsError):
            pilot.prepare(out)

    def test_full_fake_run_preserves_ledger_costs_and_no_proactive_reexecution(self):
        out, _ = self.prepared()
        with patch.object(pilot, 'Client', ScriptedClient), patch.object(old, 'load_config', return_value=config()):
            result = pilot.run(out)
        self.assertEqual(result['correct'], 18)
        self.assertEqual(result['requests'], 48)
        self.assertEqual(result['usage']['total_tokens'], 48 * 110)
        self.assertEqual([result['arms'][p]['requests'] for p in pilot.POLICIES], [20, 16, 12])
        self.assertEqual([result['arms'][p]['producer_runs'] for p in pilot.POLICIES], [8, 8, 8])
        for row in pilot.load(out / 'results.json'):
            if row['policy'] == 'proactive':
                trial = out / 'trials' / row['trial']
                self.assertEqual(row['receipt_cost'], pilot.load(trial / 'proactive.json')['receipt_cost'])
                trace = pilot.load(trial / 'execution_trace.json')['actions']
                pre = pilot.load(trial / 'proactive.json')['actions']
                self.assertEqual(trace[:len(pre)], pre)
        with self.assertRaisesRegex(RuntimeError, 'cannot be resumed'):
            pilot.run(out)
        completion = pilot.load(out / 'completion.json')
        completion['reported_total_tokens'] += 1
        pilot.dump(out / 'completion.json', completion)
        with self.assertRaises(AssertionError):
            pilot.analyze(out)

    def test_protocol_failure_stops_batch_and_keeps_reported_usage(self):
        out, _ = self.prepared()
        class Broken(pilot.Client):
            def complete(self, messages, folder):
                self.opener = Opener(response(finish='length'))
                return super().complete(messages, folder)
        with patch.object(pilot, 'Client', Broken), patch.object(old, 'load_config', return_value=config()):
            with self.assertRaises(ValueError):
                pilot.run(out)
        failure = pilot.load(out / 'failure.json')
        self.assertEqual(failure['attempted_requests'], 1)
        self.assertEqual(failure['reported_tokens'], 110)
        self.assertEqual(failure['completed_trials'], 0)
        self.assertEqual(len(list(out.rglob('responses.jsonl'))), 1)
        with self.assertRaisesRegex(RuntimeError, 'cannot be resumed'):
            pilot.run(out)
        for path in out.rglob('*.json*'):
            self.assertNotIn(config().api_key, path.read_text())

    def test_prepared_inputs_or_code_cannot_change(self):
        out, protocol = self.prepared()
        path = out / 'trials' / protocol['order'][0]['trial'] / 'prepared_executor.json'
        path.write_text('{}')
        with patch.object(pilot, 'Client') as client:
            with self.assertRaisesRegex(AssertionError, 'Frozen artifact'):
                pilot.run(out)
            client.assert_not_called()


if __name__ == '__main__':
    unittest.main()
