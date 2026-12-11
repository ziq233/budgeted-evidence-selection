import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from agentip.config import Config
from experiments.session_revalidation import observed_live_pilot as pilot
from experiments.session_revalidation import observed_live_task as task


def config():
    return Config(api_key='synthetic-test-secret', base_url='https://example.invalid/v1',
                  model='synthetic-test-model', enable_thinking=False,
                  timeout_seconds=60, max_rounds=12, command_timeout_seconds=15, packages=[])


def response(message=None, finish='stop'):
    return {'choices': [{'finish_reason': finish, 'message': message or
                        {'role': 'assistant', 'content': '{"result":4}'}}],
            'usage': {'prompt_tokens': 100, 'completion_tokens': 10, 'total_tokens': 110,
                      'prompt_tokens_details': {'cached_tokens': 80}}}


class Opener:
    def __init__(self, body=None, error=None):
        self.body, self.error, self.requests = body, error, []

    def open(self, request, timeout):
        self.requests.append(request)
        if self.error:
            raise self.error
        return io.BytesIO(json.dumps(self.body).encode())


class PilotTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def make_client(self, body=None, error=None, budget=250000):
        c = config()
        protocol = {'model': c.model, 'base_url': c.base_url, 'budget_guard': budget}
        with patch.object(pilot, 'load_config', return_value=c):
            client = pilot.Client(self.root, protocol)
        client.opener = Opener(body, error)
        folder = self.root / 'trial'
        folder.mkdir()
        return client, folder

    def test_request_response_usage_and_payload_exclude_credentials(self):
        client, folder = self.make_client(response())
        messages = [{'role': 'user', 'content': 'synthetic'}]
        _, usage = client.complete(messages, folder)
        self.assertEqual(usage['verified_cached_tokens'], 80)
        self.assertEqual(client.used, 110)
        self.assertEqual(len(client.opener.requests), 1)
        rows = [json.loads(s) for s in (folder / 'requests.jsonl').read_text().splitlines()]
        self.assertEqual(rows[0]['payload']['messages'], messages)
        self.assertEqual(pilot.digest(pilot.canonical(rows[0]['payload'])), rows[0]['payload_sha256'])
        for path in self.root.rglob('*'):
            if path.is_file():
                self.assertNotIn(config().api_key, path.read_text())

    def test_http_error_stops_once_and_redacts(self):
        error = HTTPError('https://example.invalid/v1', 429, 'limited', {},
                          io.BytesIO(('secret=' + config().api_key).encode()))
        client, folder = self.make_client(error=error)
        with self.assertRaisesRegex(RuntimeError, 'HTTP 429'):
            client.complete([], folder)
        self.assertEqual(client.attempts, 1)
        self.assertEqual(client.responses, 0)
        self.assertEqual(len(client.opener.requests), 1)
        self.assertNotIn(config().api_key, (folder / 'api_errors.jsonl').read_text())
        self.assertFalse((folder / 'responses.jsonl').exists())

    def test_budget_guard_prevents_request(self):
        client, folder = self.make_client(response(), budget=1)
        with self.assertRaisesRegex(RuntimeError, 'budget guard'):
            client.complete([], folder)
        self.assertEqual(client.attempts, 0)
        self.assertFalse(client.opener.requests)
        self.assertFalse((folder / 'requests.jsonl').exists())

    def test_truncated_response_usage_kept_without_retry(self):
        client, folder = self.make_client(response(finish='length'))
        with self.assertRaises(ValueError):
            client.complete([], folder)
        self.assertEqual(client.used, 110)
        self.assertEqual(pilot.load(self.root / 'usage.json')['reported_total_tokens'], 110)
        self.assertEqual(len(client.opener.requests), 1)
        self.assertTrue((folder / 'responses.jsonl').is_file())

    def test_missing_cache_usage_is_explicit_error_and_raw_response_saved(self):
        body = response()
        del body['usage']['prompt_tokens_details']
        client, folder = self.make_client(body)
        with self.assertRaisesRegex(ValueError, 'cached_tokens'):
            client.complete([], folder)
        self.assertTrue((folder / 'responses.jsonl').exists())
        self.assertEqual(len(client.opener.requests), 1)

    def test_prepare_freezes_all_pairs_and_real_old_snapshot(self):
        out = self.root / 'pilot'
        with patch.object(pilot, 'load_config', return_value=config()):
            protocol = pilot.prepare(out)
        self.assertEqual(len(protocol['order']), 24)
        self.assertEqual(pilot.load(out / 'prepared.json')['model_calls'], 0)
        self.assertFalse(list(out.rglob('requests.jsonl')))
        pilot.frozen_unchanged(out)
        for family, condition in pilot.CASES:
            case = family + '__' + condition
            seed = out / 'seeds' / case
            prefix = pilot.load(seed / 'messages.json')
            for rep in (1, 2):
                names = [pilot.trial_name(case, p, rep) for p in pilot.POLICIES]
                folders = [out / 'trials' / n for n in names]
                baseline, notice = [pilot.load(f / 'initial_messages.json') for f in folders]
                self.assertEqual(baseline[:-1], prefix)
                self.assertEqual(notice[:-1], prefix)
                self.assertEqual(baseline[-1]['content'], task.RESUME)
                self.assertEqual(notice[-1]['content'], task.RESUME + '\n' + (folders[1] / 'notice.txt').read_text())
                self.assertEqual(pilot.tree(folders[0] / 'workspace'), pilot.tree(folders[1] / 'workspace'))
            if case == 'history__pre_pause_drift':
                before = pilot.load(seed / 'production_workspace/data/input.json')
                after = pilot.load(seed / 'workspace/data/input.json')
                self.assertEqual(before['value'], 4)
                self.assertEqual(after['value'], 9)
        with self.assertRaises(FileExistsError):
            pilot.prepare(out)
        target = out / 'trials' / protocol['order'][0]['trial'] / 'workspace/data/input.json'
        target.write_text('{"value":999}')
        with self.assertRaisesRegex(AssertionError, 'Frozen artifact'):
            pilot.frozen_unchanged(out)

    def test_started_run_cannot_be_retried(self):
        out = self.root / 'pilot'
        out.mkdir()
        pilot.dump(out / 'protocol.json', {})
        pilot.dump(out / 'started.json', {})
        with patch.object(pilot, 'Client') as client:
            with self.assertRaisesRegex(RuntimeError, 'cannot be resumed'):
                pilot.run(out)
            client.assert_not_called()

    def test_live_segment_uses_actual_model_calls_and_keeps_full_prefix(self):
        case = self.root / 'seed'
        metadata = task.prepare_case(case, 'history', 'pre_pause_drift')
        checkpoint, prefix = pilot.load(case / 'checkpoint.json'), pilot.load(case / 'messages.json')
        executor = task.Executor(case / 'workspace', pilot.load(case / 'environment.json'), checkpoint)
        folder = self.root / 'segment'
        folder.mkdir()
        initial = pilot.initial_messages(prefix, 'fixed notice', 'notice')
        calls = [
            ('run_observed_program', {'result_id': 'aggregate', 'path': 'programs/aggregate.py'}),
            ('run_observed_program', {'result_id': 'report', 'path': 'programs/report.py'}),
            ('publish_report', {'content': json.dumps(metadata['expected_report'])}),
        ]
        messages = [{'role': 'assistant', 'content': None, 'tool_calls': [
            {'id': 'test-' + str(i), 'type': 'function', 'function':
             {'name': name, 'arguments': json.dumps(args)}}]} for i, (name, args) in enumerate(calls)]
        messages.append({'role': 'assistant', 'content': json.dumps(metadata['expected_report'])})

        class FakeClient:
            config = config()

            def __init__(self):
                self.seen = []

            def complete(self, current, _folder):
                self.seen.append(copy.deepcopy(current))
                return messages[len(self.seen) - 1], {'prompt_tokens': 10, 'completion_tokens': 2,
                    'total_tokens': 12, 'verified_cached_tokens': 0}

        client = FakeClient()
        state = pilot.run_trial(folder, initial, executor, client)
        self.assertEqual(state['status'], 'finished')
        self.assertEqual(state['usage']['total_tokens'], 48)
        self.assertTrue(all(m[:len(initial)] == initial for m in client.seen))
        self.assertTrue(task.evaluate(case / 'workspace', metadata['expected_report'], state['messages'][-1])['success'])
        self.assertEqual(len(state['actions']), 3)

    def test_tool_failure_persists_without_error_recovery_round(self):
        folder = self.root / 'segment'
        folder.mkdir()
        class FakeClient:
            config = config()
            calls = 0

            def complete(self, messages, folder):
                self.calls += 1
                return {'role': 'assistant', 'content': None, 'tool_calls': [{'id': 'x',
                    'type': 'function', 'function': {'name': 'read_file', 'arguments': '{"path":"bad"}'}}]}, {
                    'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2, 'verified_cached_tokens': 0}

        class BrokenExecutor:
            def execute(self, call):
                raise FileNotFoundError('bad')

        client = FakeClient()
        with self.assertRaises(FileNotFoundError):
            pilot.run_trial(folder, [], BrokenExecutor(), client)
        state = pilot.load(folder / 'state.json')
        self.assertEqual(state['status'], 'failed')
        self.assertEqual(client.calls, 1)
        self.assertEqual(state['actions'], [])


if __name__ == '__main__':
    unittest.main()
