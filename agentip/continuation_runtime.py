"""Explicit environment/4 runner. The historical local and SSH loops are untouched."""
import json
from pathlib import Path
import time

from .eee.v3.checkpoint import history_digest
from .eee.v4.session import TaskSession
from .eee.v4.protocol import notice, publication_key
from .model import assistant_message
from .runtime import Experiment, timestamp
from .tools import TOOL_SCHEMAS, ToolExecutor


class ContinuationExperiment(Experiment):
    def resume_task(self, name, python, capture, search_roots, verifier, result_detail='full'):
        if result_detail not in ('full', 'status'):
            raise ValueError('Result detail must be full or status')
        folder = self.folder(name)
        workspace = folder / 'workspace'
        state = json.loads((folder / 'checkpoint.json').read_text(encoding='utf-8'))
        if state['status'] != 'paused':
            raise ValueError('Continuation requires an unused explicitly paused session')
        if state['model'] != self.config.public_model() or state['model'] != capture['model']:
            raise ValueError('Model configuration differs from the paused session')
        if history_digest(state['messages']) != capture['history_sha256']:
            raise ValueError('Task capture does not belong to this exact history')
        if workspace.resolve() == Path(capture['captured_workspace']).resolve():
            raise ValueError('Fork the paused run; do not modify the captured source')
        evidence_path, notice_path = folder / 'task_evidence.jsonl', folder / 'task_notice.json'
        if evidence_path.exists() or notice_path.exists():
            raise FileExistsError('Existing task evidence will not be overwritten or retried')
        python = Path(python).absolute()
        session = TaskSession(capture, workspace, python, search_roots, verifier)
        executor = ToolExecutor(python, workspace, self.config.command_timeout_seconds)
        started = time.perf_counter()
        segment = {'mode': 'environment_v4', 'python': str(python), 'started_at': timestamp(),
            'result_detail': result_detail, 'model_calls': 0, 'tool_calls': 0, 'failed_tool_calls': 0,
            'checker_seconds': 0.0, 'task_verified': False, 'evidence_deliveries': 0}
        state['segments'].append(segment)
        state['status'] = 'running'
        self.save(folder, state)
        self.event(folder, 'segment_started', mode='environment_v4', python=str(python))

        def measure(reason):
            before = time.perf_counter()
            try:
                receipt = session.prepare() if reason == 'resume' else session.refresh(reason)
            except Exception as error:
                self.event(folder, 'task_check_failed', reason=reason,
                    error_type=type(error).__name__, error=self.config.redact(str(error)))
                raise
            finally:
                segment['checker_seconds'] += time.perf_counter() - before
            with evidence_path.open('a', encoding='utf-8') as handle:
                handle.write(json.dumps(self.clean(receipt), ensure_ascii=False, allow_nan=False) + '\n')
            state['task_evidence'] = session.public_result(result_detail)
            state['task_verified'] = bool(receipt['verification'] and receipt['verification']['passed'])
            segment['task_verified'] = state['task_verified']
            segment['verifier_runs'], segment['verifier_reuses'] = session.verifier_runs, session.verifier_reuses
            self.save(folder, state)
            return receipt

        def require_resolved(receipt):
            if receipt['blocked'] or receipt['unknown']:
                raise RuntimeError('Task evidence requires review: ' + repr(receipt['blocked'] + receipt['unknown']))

        try:
            first = measure('resume')
            require_resolved(first)
            initial = notice(session, result_detail)
            with notice_path.open('x', encoding='utf-8') as handle:
                handle.write(json.dumps({'version': 'environment/4', 'text': initial}, ensure_ascii=False) + '\n')
            state['messages'].append({'role': 'user', 'content':
                '任务已恢复，执行环境可能发生变化。保留此前任务进度，请在当前环境继续任务。\n' + initial})
            published = publication_key(session, result_detail)
            self.save(folder, state)
            for _ in range(self.config.max_rounds):
                if segment['model_calls']:
                    fresh = measure('before_model_request')
                    require_resolved(fresh)
                    if publication_key(session, result_detail) != published:
                        state['messages'].append({'role': 'user', 'content': notice(session, result_detail)})
                        published = publication_key(session, result_detail)
                        segment['evidence_deliveries'] += 1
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
                if len(calls) > 1:
                    raise ValueError('This task protocol requires one tool per model turn')
                if not calls:
                    final = measure('before_accepting_final_answer')
                    require_resolved(final)
                    if not state['task_verified']:
                        raise RuntimeError('Final answer arrived before all stages and the result contract passed')
                    # A last-moment version change cannot silently attach new evidence to an old answer.
                    if publication_key(session, result_detail) != published:
                        raise RuntimeError('Task evidence changed while the model was answering')
                    state['status'] = 'finished'
                    (folder / 'answer.md').write_text(message['content'] + '\n', encoding='utf-8')
                    break
                call = calls[0]
                self.event(folder, 'tool_started', call=call, python=str(python))
                before_tool = measure('before_tool')
                require_resolved(before_tool)
                invalidation = session.before_tool(call)
                if invalidation:
                    self.event(folder, 'task_evidence_invalidated', invalidation=invalidation)
                    state['task_verified'] = segment['task_verified'] = False
                result = self.clean(executor.execute(call))
                segment['tool_calls'] += 1
                segment['failed_tool_calls'] += int(not result['ok'])
                # Persist the original outcome before a checker or verifier can fail.
                self.event(folder, 'tool_result', call=call, result=result,
                           segment_elapsed_seconds=time.perf_counter() - started)
                tool_message = {'role': 'tool', 'tool_call_id': call['id'],
                                'content': json.dumps(result, ensure_ascii=False)}
                state['messages'].append(tool_message)
                self.save(folder, state)
                session.record_result(call, result)
                fresh = measure('after_tool')
                if publication_key(session, result_detail) != published:
                    delivered = session.public_result(result_detail)
                    tool_message['content'] = json.dumps({**result, 'continuation_evidence': delivered}, ensure_ascii=False)
                    self.event(folder, 'task_evidence_delivered', call_id=call['id'], evidence=delivered)
                    published = publication_key(session, result_detail)
                    segment['evidence_deliveries'] += 1
                    self.save(folder, state)
            else:
                raise RuntimeError('Continuation round limit reached; no automatic continuation')
        except Exception as error:
            state['status'] = 'failed'
            state['task_verified'] = segment['task_verified'] = False
            if 'task_evidence' in state:
                state['task_evidence']['validity'] = 'unconfirmed_after_error'
            self.event(folder, 'error', error_type=type(error).__name__, error=self.config.redact(str(error)))
            raise
        finally:
            segment.update(elapsed_seconds=time.perf_counter() - started, status=state['status'])
            self.save(folder, state)
            self.event(folder, 'segment_ended', segment=segment)
        return {'status': state['status'], 'task_verified': state['task_verified'], 'segment': segment}
