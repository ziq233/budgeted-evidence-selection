"""One authenticated SSH process per RPC, with strict errors and no retry."""
import json
from pathlib import Path
import subprocess
import time
from .runtime import timestamp


class SshTransport:
    def __init__(self, host, key, log_path):
        self.host, self.key, self.log_path = host, Path(key), Path(log_path)
        if not self.key.is_file():
            raise FileNotFoundError('Research SSH identity is missing')
        self.argv = ['ssh', '-F', '/dev/null', '-T', '-i', str(self.key),
                     '-o', 'BatchMode=yes', '-o', 'IdentitiesOnly=yes',
                     '-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=12',
                     '-o', 'ConnectionAttempts=1', '-o', 'ControlMaster=no', '-o', 'ControlPath=none',
                     'agentip@' + host]

    def call(self, operation, *, study=None, trial=None, **values):
        payload = {'op': operation, **values}
        if study is not None:
            payload.update(study=study, trial=trial)
        started = time.perf_counter()
        event = {'at': timestamp(), 'request': payload}
        try:
            result = subprocess.run(self.argv, input=json.dumps(payload, ensure_ascii=False),
                                    capture_output=True, text=True, timeout=180)
            event.update(exit_code=result.returncode, stderr=result.stderr)
            if result.stdout:
                response = json.loads(result.stdout)
                event['response'] = response
            else:
                raise RuntimeError('SSH returned no JSON: ' + result.stderr)
            if result.returncode or result.stderr or response.get('ok') is not True:
                raise RuntimeError('SSH/RPC failed: ' + json.dumps(response, ensure_ascii=False) + result.stderr)
            return response['result']
        except Exception as error:
            event.update(error_type=type(error).__name__, error=str(error))
            raise
        finally:
            event['seconds'] = time.perf_counter() - started
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open('a') as handle:
                handle.write(json.dumps(event, ensure_ascii=False) + '\n')


class SshToolExecutor:
    def __init__(self, transport, study, trial, timeout_seconds):
        self.transport, self.study, self.trial = transport, study, trial
        self.timeout_seconds = timeout_seconds

    def execute(self, call):
        return self.transport.call('tool', study=self.study, trial=self.trial,
                                   call=call, timeout_seconds=self.timeout_seconds)
