"""Opt-in local v3 continuation. Historical Agent and SSH runners are unchanged."""
import json
from pathlib import Path
import time

from .eee.v3.checkpoint import history_digest
from .eee.v3.evidence import EvidenceSession
from .eee.v3.protocol import encode, change_notice, publication_key
from .model import assistant_message
from .runtime import Experiment, timestamp
from .tools import TOOL_SCHEMAS, ToolExecutor


class EvidenceExperiment(Experiment):
    def resume_with_evidence(self, name, python, capture, search_roots=('.',), verifier=None):
        folder = self.folder(name)
        state = json.loads((folder / 'checkpoint.json').read_text(encoding='utf-8'))
        if state['status'] != 'paused':
            raise ValueError('v3 continuation requires an explicitly paused, unused trial')
        if state['model'] != self.config.public_model() or state['model'] != capture['model']:
            raise ValueError('Model configuration differs from the paused session; no model substitution')
        if capture['history_sha256'] != history_digest(state['messages']):
            raise ValueError('v3 capture does not belong to this exact message history')
        if (folder / 'workspace').resolve() == Path(capture['captured_workspace']).resolve():
            raise ValueError('Fork the paused run first; v3 will not modify the captured source run')
        evidence_path = folder / 'evidence_v3.jsonl'
        notice_path = folder / 'notice_v3.json'
        if evidence_path.exists() or notice_path.exists():
            raise FileExistsError('Existing v3 evidence will not be overwritten or automatically resumed')
        python = Path(python).absolute()
        session = EvidenceSession(capture, folder / 'workspace', python, search_roots, verifier)
        executor = ToolExecutor(python, folder / 'workspace', self.config.command_timeout_seconds)
        started = time.perf_counter()
        segment = {'mode': 'evidence_v3', 'python': str(python), 'started_at': timestamp(),
                   'model_calls': 0, 'tool_calls': 0, 'failed_tool_calls': 0,
                   'checker_seconds': 0.0, 'task_verified': False, 'verifier': verifier}
        state['segments'].append(segment)
        state['status'] = 'running'
        self.save(folder, state)
        self.event(folder, 'segment_started', mode='evidence_v3', python=str(python))

        def record(receipt):
            with evidence_path.open('a', encoding='utf-8') as handle:
                handle.write(json.dumps(self.clean(receipt), ensure_ascii=False) + '\n')
            state['evidence_v3'] = session.compact_result()
            state['task_verified'] = bool(receipt['verification'] and receipt['verification']['passed'])
            segment['task_verified'] = state['task_verified']

        def measure(reason):
            before = time.perf_counter()
            try:
                measured = session.prepare() if reason == 'resume' else session.refresh(reason)
            except Exception as error:
                self.event(folder, 'evidence_check_failed', reason=reason,
                           error_type=type(error).__name__, error=self.config.redact(str(error)))
                raise
            finally:
                segment['checker_seconds'] += time.perf_counter() - before
            record(measured)
            return measured

        try:
            receipt = measure('resume')
            segment['identity_search_seconds'] = session.prepare_seconds
            notice = encode(receipt)
            with notice_path.open('x', encoding='utf-8') as handle:
                handle.write(json.dumps({'text': notice, 'version': 'environment/3',
                                         'evidence_id': receipt['evidence_id']}, ensure_ascii=False, indent=2) + '\n')
            state['messages'].append({'role': 'user', 'content':
                '任务已恢复，执行环境可能发生变化。保留此前任务进度，请在当前环境继续任务。\n' + notice})
            published = publication_key(receipt)
            self.save(folder, state)
            for _ in range(self.config.max_rounds):
                # The first notice already contains a fresh observation. Later requests recheck
                # external writes too; unchanged facts do not produce another prompt message.
                if segment['model_calls']:
                    fresh = measure('before_model_request')
                    if publication_key(fresh) != published:
                        state['messages'].append({'role': 'user', 'content': change_notice(fresh)})
                        published = publication_key(fresh)
                    self.save(folder, state)
                segment['model_calls'] += 1
                before = time.perf_counter()
                body = self.client.complete(state['messages'], TOOL_SCHEMAS)
                self.event(folder, 'model_response', duration_seconds=time.perf_counter() - before,
                           usage=body.get('usage'), response=body)
                message = self.clean(assistant_message(body))
                state['messages'].append(message)
                self.save(folder, state)
                calls = message.get('tool_calls') or []
                if not calls:
                    final = measure('before_accepting_final_answer')
                    if final['blocked']:
                        raise RuntimeError('Final answer has unresolved evidence changes: ' + repr(final['blocked']))
                    if verifier and not state['task_verified']:
                        raise RuntimeError('Final answer arrived without passing the configured task verifier')
                    state['status'] = 'finished'
                    (folder / 'answer.md').write_text(message['content'] + '\n', encoding='utf-8')
                    break
                for call in calls:
                    self.event(folder, 'tool_started', call=call, python=str(python))
                    invalidation = session.before_tool(call)
                    if invalidation:
                        self.event(folder, 'evidence_invalidated', invalidation=invalidation)
                        state['evidence_v3']['validity'] = 'invalidated'
                        state['task_verified'] = False
                        segment['task_verified'] = False
                        self.save(folder, state)
                    result = self.clean(executor.execute(call))
                    segment['tool_calls'] += 1
                    segment['failed_tool_calls'] += int(not result['ok'])
                    # Persist the exact tool outcome before any measurement can fail.
                    self.event(folder, 'tool_result', call=call, result=result,
                               segment_elapsed_seconds=time.perf_counter() - started)
                    tool_message = {'role': 'tool', 'tool_call_id': call['id'],
                                    'content': json.dumps(result, ensure_ascii=False)}
                    state['messages'].append(tool_message)
                    self.save(folder, state)
                    session.record_result(call, result)
                    fresh = measure('after_tool')
                    if publication_key(fresh) != published:
                        delivered = {**result, 'environment_evidence': session.compact_result()}
                        delivered['environment_evidence']['unknown'] = fresh['unknown']
                        tool_message['content'] = json.dumps(delivered, ensure_ascii=False)
                        self.event(folder, 'tool_evidence_delivered', call_id=call['id'],
                                   evidence=delivered['environment_evidence'])
                        published = publication_key(fresh)
                    self.save(folder, state)
            else:
                raise RuntimeError('v3 continuation round limit reached; no automatic continuation')
        except Exception as error:
            state['status'] = 'failed'
            state['task_verified'] = False
            segment['task_verified'] = False
            if 'evidence_v3' in state:
                state['evidence_v3']['validity'] = 'unconfirmed_after_error'
            self.event(folder, 'error', error_type=type(error).__name__, error=self.config.redact(str(error)))
            raise
        finally:
            segment.update(elapsed_seconds=time.perf_counter() - started, status=state['status'])
            self.save(folder, state)
            self.event(folder, 'segment_ended', segment=segment)
        return {'status': state['status'], 'task_verified': state['task_verified'], 'segment': segment}
