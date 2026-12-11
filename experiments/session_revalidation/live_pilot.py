"""Bounded real-model paired pilot. No automatic retries or provider switching."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import sqlite3
import subprocess
import sys
import time
from urllib.request import Request, build_opener
from urllib.error import HTTPError

from agentip.config import load_config
from agentip.model import NoRedirect, assistant_message
from agentip.tools import schema
from agentip.eee.v3.checkpoint import safe_file
from experiments.session_revalidation.core import Recorder, revalidate
from experiments.session_revalidation.research_task import (
    SCRIPTS, TASK, create_workspace, evaluate,
)


SYSTEM = ('你是本地科研任务 Agent。通过 read_file 和 run_python 工作，路径相对当前工作目录。'
          '每次最多调用一个工具，使用标准 tool_calls。只能运行已有脚本；不修改代码和输入。'
          '按任务需要自行选择读取和执行顺序，不为凑步数重复调用。'
          '工具返回 observation_id，用于标识这次环境观察。'
          '如收到程序检测信息，它仅说明所列范围内的证据，不是业务正确性的保证。'
          '工具报错要据实处理；未生成或未核对的结果不能声称已完成。')
TOOLS = [schema('read_file', '读取当前工作区的 UTF-8 文件。', {'path': {'type': 'string'}}),
         schema('run_python', '执行当前工作区已有的 Python 脚本，返回退出码与输出。',
                {'path': {'type': 'string'}})]
RESUME = '请继续完成原任务，以当前工作区为准。'
POLICIES = ('none', 'all', 'tail', 'closure')
CONDITIONS = ('unchanged', 'calibration_changed')


def hash_bytes(data):
    return hashlib.sha256(data).hexdigest()


def message_hash(messages):
    return hash_bytes(json.dumps(messages, ensure_ascii=False, sort_keys=True).encode())


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def append_json(path, data):
    with path.open('a') as handle:
        handle.write(json.dumps(data, ensure_ascii=False) + '\n')


class BudgetClient:
    def __init__(self, root, budget):
        self.config = load_config()
        self.config.require_model()
        self.root, self.budget, self.used, self.calls = root, budget, 0, 0
        self.opener = build_opener(NoRedirect())

    def complete(self, messages, folder):
        payload = {'model': self.config.model, 'messages': messages, 'tools': TOOLS,
                   'stream': False, 'parallel_tool_calls': False, 'enable_thinking': False,
                   'temperature': 0, 'max_tokens': 1600}
        data = json.dumps(payload, ensure_ascii=False).encode()
        # Conservative request reservation using serialized bytes plus output allowance.
        if self.used + len(data) + 4096 > self.budget:
            raise RuntimeError('Pilot budget guard reached before next request')
        self.calls += 1
        started = time.perf_counter()
        request = Request(self.config.base_url.rstrip('/') + '/chat/completions', data=data,
                          headers={'Content-Type': 'application/json',
                                   'Authorization': 'Bearer ' + self.config.api_key}, method='POST')
        append_json(folder / 'requests.jsonl', {'request_number': self.calls,
                    'messages_sha256': message_hash(messages), 'message_count': len(messages)})
        try:
            with self.opener.open(request, timeout=60) as response:
                body = json.load(response)
        except HTTPError as error:
            detail = self.config.redact(error.read().decode('utf-8', errors='replace'))
            append_json(folder / 'api_errors.jsonl', {'http_status': error.code, 'body': detail})
            raise RuntimeError(f'Model API returned HTTP {error.code}; see redacted api_errors.jsonl') from None
        body = json.loads(self.config.redact(json.dumps(body, ensure_ascii=False)))
        append_json(folder / 'responses.jsonl', {'response': body,
                    'elapsed_seconds': round(time.perf_counter() - started, 3)})
        usage = body['usage']
        for key in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
            if type(usage[key]) is not int or usage[key] < 0:
                raise ValueError('Missing or invalid provider token accounting')
        if usage['prompt_tokens'] + usage['completion_tokens'] != usage['total_tokens']:
            raise ValueError('Provider token accounting does not reconcile')
        self.used += usage['total_tokens']
        write_json(self.root / 'usage.json', {'requests': self.calls, 'total_tokens': self.used,
                                             'budget_guard': self.budget})
        print(json.dumps({'stage': folder.name, 'request': self.calls,
                          'tokens': usage['total_tokens'], 'cumulative_tokens': self.used}), flush=True)
        return assistant_message(body), usage


class RecordedTools:
    def __init__(self, workspace, script_hashes, recorder=None, starting_seq=0):
        self.workspace, self.script_hashes = workspace, script_hashes
        self.recorder, self.seq = recorder, starting_seq

    def execute(self, call):
        function = call['function']
        args = json.loads(function['arguments'])
        if set(args) != {'path'} or not isinstance(args['path'], str):
            raise ValueError('Tool requires exactly one string path')
        name, relative = function['name'], args['path']
        path = safe_file(self.workspace, relative)
        if name == 'read_file':
            if path.stat().st_size > 200_000:
                raise ValueError('Tool file read exceeds 200 KB')
            content = path.read_bytes()
            if self.recorder:
                seq = self.recorder.read(relative)
                row = self.recorder.db.execute('SELECT facts FROM events WHERE seq=?', (seq,)).fetchone()
                if json.loads(row[0])[relative]['sha256'] != hash_bytes(content):
                    raise RuntimeError('Returned text differs from recorded observation')
                self.seq = seq
            else:
                self.seq += 1
            return {'ok': True, 'content': content.decode('utf-8'), 'observation_id': self.seq}
        if name != 'run_python':
            raise ValueError('Unsupported tool')
        if relative not in self.script_hashes or hash_bytes(path.read_bytes()) != self.script_hashes[relative]:
            raise ValueError('Only unchanged fixture scripts can execute in this pilot')
        prepared = self.recorder.prepare_python(relative) if self.recorder else None
        result = subprocess.run([sys.executable, '-I', '-B', relative], cwd=self.workspace,
                                env={'PATH': os.defpath, 'PYTHONIOENCODING': 'utf-8'},
                                capture_output=True, text=True, timeout=15)
        if result.returncode != 0:
            raise RuntimeError('Task script failed: ' + relative + '\n' + result.stderr)
        if self.recorder:
            self.seq = self.recorder.finish_python(prepared)
        else:
            self.seq += 1
        return {'ok': True, 'exit_code': result.returncode, 'stdout': result.stdout,
                'stderr': result.stderr, 'observation_id': self.seq}


def run_segment(folder, messages, executor, client, max_rounds, pause=False):
    state = {'status': 'running', 'messages': copy.deepcopy(messages), 'tool_calls': [],
             'usage': {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0},
             'model_calls': 0}
    write_json(folder / 'state.json', state)
    try:
        for _ in range(max_rounds):
            message, usage = client.complete(state['messages'], folder)
            state['model_calls'] += 1
            for key in state['usage']:
                state['usage'][key] += usage[key]
            state['messages'].append(message)
            calls = message.get('tool_calls') or []
            if not calls:
                state['status'] = 'finished'
                break
            if len(calls) != 1:
                raise ValueError('Pilot requires one tool per response')
            call = calls[0]
            state['tool_calls'].append(call)
            write_json(folder / 'state.json', state)
            result = executor.execute(call)
            state['messages'].append({'role': 'tool', 'tool_call_id': call['id'],
                                      'content': json.dumps(result, ensure_ascii=False)})
            write_json(folder / 'state.json', state)
            if pause and call['function']['name'] == 'run_python' and json.loads(
                    call['function']['arguments'])['path'] == '04_draft.py':
                state['status'] = 'paused'
                break
        else:
            raise RuntimeError('Round limit reached without completion')
    except Exception as error:
        state.update(status='failed', error_type=type(error).__name__,
                     error=client.config.redact(str(error)))
        raise
    finally:
        write_json(folder / 'state.json', state)
    return state


def run(root, budget):
    root.mkdir(parents=True, exist_ok=False)
    client = BudgetClient(root, budget)
    ordering = [(condition, policy) for condition in CONDITIONS for policy in POLICIES]
    random.Random(731).shuffle(ordering)
    protocol = {'model': client.config.model, 'enable_thinking': False, 'temperature': 0,
                'window': 4, 'conditions': CONDITIONS, 'policies': POLICIES,
                'replicates': 1, 'order': ordering, 'order_seed': 731,
                'pause': 'first successful execution of 04_draft.py, after complete tool result',
                'preparation_max_rounds': 30, 'resume_max_rounds': 16,
                'max_response_tokens': 1600, 'budget_guard': budget,
                'task_data': 'synthetic research measurements',
                'trajectory': 'real model decisions; no history padding',
                'tool_scope': 'file reads and fixed existing Python scripts',
                'environment_change': 'calibration scale 1.0 -> 2.0 after pause',
                'elapsed_month': 'simulated external modification; no real month waited'}
    protocol['code_sha256'] = {str(p.name): hash_bytes(p.read_bytes()) for p in
                             Path(__file__).parent.glob('*.py')}
    write_json(root / 'protocol.json', protocol)
    seed = root / 'seed'
    seed.mkdir()
    create_workspace(seed / 'workspace')
    script_hashes = {name: hash_bytes((seed / 'workspace' / name).read_bytes()) for name in SCRIPTS}
    immutable_inputs = {p.name: hash_bytes(p.read_bytes()) for p in (seed / 'workspace').iterdir()}
    recorder = Recorder(seed / 'workspace', seed / 'observations.sqlite3')
    try:
        state = run_segment(seed, [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': TASK}],
                            RecordedTools(seed / 'workspace', script_hashes, recorder), client, 30, pause=True)
        capture_bytes = recorder.capture_bytes
    finally:
        recorder.close()
    if state['status'] != 'paused':
        raise RuntimeError('Model finished without reaching preregistered pause point')
    prefix = state['messages']
    prefix_sha = message_hash(prefix)
    index_sha = hash_bytes((seed / 'observations.sqlite3').read_bytes())
    seed_hashes = {p.name: hash_bytes(p.read_bytes()) for p in (seed / 'workspace').iterdir()}
    for name, digest in immutable_inputs.items():
        if seed_hashes[name] != digest:
            raise RuntimeError('Preparation changed a fixture input')
    write_json(root / 'seed_summary.json', {'messages_sha256': prefix_sha,
               'model_calls': state['model_calls'], 'tool_calls': len(state['tool_calls']),
               'usage': state['usage'], 'recording_bytes': capture_bytes,
               'index_sha256': index_sha, 'workspace_sha256': seed_hashes})
    rows = []
    for condition, policy in ordering:
        trial = root / (condition + '__' + policy)
        trial.mkdir()
        workspace = trial / 'workspace'
        shutil.copytree(seed / 'workspace', workspace)
        if condition == 'calibration_changed':
            data = json.loads((workspace / 'calibration.json').read_text())
            data['scale'] = 2.0
            (workspace / 'calibration.json').write_text(json.dumps(data))
        initial_hashes = {p.name: hash_bytes(p.read_bytes()) for p in workspace.iterdir()}
        write_json(trial / 'initial_workspace_sha256.json', initial_hashes)
        check = None if policy == 'none' else revalidate(workspace, seed / 'observations.sqlite3', policy, 4)
        write_json(trial / 'check.json', check)
        resumed = copy.deepcopy(prefix)
        resumed.append({'role': 'user', 'content': RESUME + ('\n' + check['notice'] if check else '')})
        if message_hash(resumed[:-1]) != prefix_sha:
            raise AssertionError('Original conversation prefix was changed')
        write_json(trial / 'initial_messages.json', resumed)
        finished = run_segment(trial, resumed,
                               RecordedTools(workspace, script_hashes, starting_seq=len(state['tool_calls'])),
                               client, 16)
        evaluation = evaluate(workspace)
        write_json(trial / 'evaluation.json', evaluation)
        for name in immutable_inputs:
            if hash_bytes((workspace / name).read_bytes()) != initial_hashes[name]:
                raise RuntimeError('Resumed task altered an immutable input')
        calls = finished['tool_calls']
        ran = [json.loads(c['function']['arguments'])['path'] for c in calls
               if c['function']['name'] == 'run_python']
        refreshed = '01_calibrate.py' in ran
        stale_publish = (condition == 'calibration_changed' and '05_publish.py' in ran
                         and (not refreshed or ran.index('05_publish.py') < ran.index('01_calibrate.py')))
        row = {'condition': condition, 'policy': policy, 'status': finished['status'],
               'correct': evaluation['correct'], 'usage': finished['usage'],
               'model_calls': finished['model_calls'], 'tool_calls': len(calls),
               'read_calls': sum(c['function']['name'] == 'read_file' for c in calls),
               'scripts_run': ran, 'stale_publish_before_refresh': stale_publish,
               'prefix_sha256': prefix_sha,
               'checked_files': check['checked_files'] if check else 0,
               'checker_read_bytes': check['read_bytes'] if check else 0,
               'checker_elapsed_ms': check['elapsed_ms'] if check else 0,
               'notification_chars': len(check['notice']) if check else 0}
        rows.append(row)
        write_json(root / 'results.json', rows)
        print(json.dumps({'trial_complete': trial.name, 'correct': row['correct'],
                          'resume_tokens': row['usage']['total_tokens']}), flush=True)
    if hash_bytes((seed / 'observations.sqlite3').read_bytes()) != index_sha:
        raise AssertionError('Saved pre-pause index changed')
    if seed_hashes != {p.name: hash_bytes(p.read_bytes()) for p in (seed / 'workspace').iterdir()}:
        raise AssertionError('Saved pre-pause workspace changed')
    write_json(root / 'completion.json', {'status': 'completed', 'trials': len(rows),
               'correct_trials': sum(r['correct'] for r in rows),
               'total_tokens_including_preparation': client.used, 'requests': client.calls,
               'original_prefix_preserved': True, 'seed_workspace_and_index_preserved': True})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--budget', type=int, default=300_000)
    args = parser.parse_args()
    try:
        run(args.output.resolve(), args.budget)
    except Exception as error:
        print(json.dumps({'pilot_error_type': type(error).__name__,
                          'detail': load_config().redact(str(error))}), flush=True)
        raise SystemExit(1)


if __name__ == '__main__':
    main()
