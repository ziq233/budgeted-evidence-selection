"""Resume-only SSH adapter; preserves the frozen local runtime and history."""
import json
import time
from .model import assistant_message
from .runtime import Experiment, timestamp
from .ssh_transport import SshToolExecutor
from .tools import TOOL_SCHEMAS

COMMON_REMOTE_NOTICE = ('任务已恢复。当前工具已连接 Linux 远端工作区，所有文件读写和命令在远端执行；'
                        'python/python3 使用远端试次虚拟环境。保留此前进度，继续原任务。')


class RemoteExperiment(Experiment):
    def resume_remote(self, name, transport, study, trial, remote_python, notice_request=None):
        folder = self.folder(name)
        state = json.loads((folder / 'checkpoint.json').read_text())
        if state['status'] != 'paused' or state['model'] != self.config.public_model():
            raise ValueError('Expected a paused checkpoint with identical model configuration')
        started = time.perf_counter()
        segment = {'mode': 'ssh_resume', 'python': remote_python, 'execution_location': 'remote',
                   'model_calls': 0, 'tool_calls': 0, 'failed_tool_calls': 0, 'checker_seconds': 0.0,
                   'started_at': timestamp()}
        state['segments'].append(segment)
        state['status'] = 'running'
        self.save(folder, state)
        self.event(folder, 'segment_started', mode='ssh_resume', python=remote_python)
        executor = SshToolExecutor(transport, study, trial, self.config.command_timeout_seconds)
        try:
            notice = COMMON_REMOTE_NOTICE
            if notice_request is not None:
                before = time.perf_counter()
                evidence = transport.call('notice', study=study, trial=trial, **notice_request)
                seconds = time.perf_counter() - before
                evidence['seconds_including_ssh'] = seconds
                (folder / 'notice.json').write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + '\n')
                segment['checker_seconds'] = seconds
                notice += '\n' + evidence['text']
                self.event(folder, 'environment_notice', **evidence)
            state['messages'].append({'role': 'user', 'content': notice})
            self.save(folder, state)
            for _ in range(self.config.max_rounds):
                model_started = time.perf_counter()
                segment['model_calls'] += 1
                body = self.client.complete(state['messages'], TOOL_SCHEMAS)
                self.event(folder, 'model_response', duration_seconds=time.perf_counter() - model_started,
                           usage=body.get('usage'), response=body)
                message = self.clean(assistant_message(body))
                state['messages'].append(message)
                self.save(folder, state)
                calls = message.get('tool_calls') or []
                if not calls:
                    state['status'] = 'finished'
                    (folder / 'answer.md').write_text(message['content'] + '\n')
                    break
                for call in calls:
                    self.event(folder, 'tool_started', call=call, python=remote_python)
                    result = self.clean(executor.execute(call))
                    segment['tool_calls'] += 1
                    segment['failed_tool_calls'] += int(not result['ok'])
                    self.event(folder, 'tool_result', call=call, result=result,
                               segment_elapsed_seconds=time.perf_counter() - started)
                    state['messages'].append({'role': 'tool', 'tool_call_id': call['id'],
                                              'content': json.dumps(result, ensure_ascii=False)})
                    self.save(folder, state)
                    print(call['function']['name'] + (': ok (SSH)' if result['ok'] else ': ERROR (SSH)'), flush=True)
            else:
                raise RuntimeError('SSH resume round limit reached')
        except Exception as error:
            state['status'] = 'failed'
            self.event(folder, 'error', error_type=type(error).__name__, error=self.config.redact(str(error)))
            raise
        finally:
            segment.update(elapsed_seconds=time.perf_counter() - started, status=state['status'])
            self.save(folder, state)
            self.event(folder, 'segment_ended', segment=segment)
        return segment
