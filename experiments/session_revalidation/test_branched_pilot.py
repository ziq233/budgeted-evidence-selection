import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agentip.config import Config
from experiments.session_revalidation.branched_task import (
    SCRIPTS, TASK, archive_hashes, create_workspace, evaluate, expected, validate_archive,
)
from experiments.session_revalidation.branched_pilot import audit, mutate, run
from experiments.session_revalidation.core import Recorder, revalidate
from experiments.session_revalidation.live_pilot import RecordedTools, hash_bytes
from experiments.session_revalidation.warning_ablation import load


class BranchedFakeAPI:
    def open(self, request, timeout):
        messages=json.loads(request.data)['messages']
        latest=max(i for i,m in enumerate(messages) if m['role']=='user')
        preparation=messages[latest]['content']==TASK
        sequence=[s for s in SCRIPTS if s!='91_publish.py'] if preparation else [s for s in SCRIPTS if not s.startswith('reference_')]
        step=sum(m['role']=='tool' for m in messages[latest+1:])
        msg={'role':'assistant','content':'' if step<len(sequence) else 'Completed.'}
        if step<len(sequence):
            msg['tool_calls']=[{'id':f'fake_{latest}_{step}','type':'function','function':{'name':'run_python','arguments':json.dumps({'path':sequence[step]})}}]
        response={'choices':[{'message':msg,'finish_reason':'tool_calls' if step<len(sequence) else 'stop'}],
                  'usage':{'prompt_tokens':10,'completion_tokens':5,'total_tokens':15}}
        return io.BytesIO(json.dumps(response).encode())


class BranchedPilotTests(unittest.TestCase):
    def test_unmodified_detector_supports_branches_and_independent_oracle(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);workspace=root/'workspace';create_workspace(workspace)
            recorder=Recorder(workspace,root/'index.sqlite3')
            executor=RecordedTools(workspace,{s:hash_bytes((workspace/s).read_bytes()) for s in SCRIPTS},recorder)
            try:
                for script in SCRIPTS:
                    executor.execute({'function':{'name':'run_python','arguments':json.dumps({'path':script})}})
                validate_archive(workspace);archived=archive_hashes(workspace)
                self.assertTrue(evaluate(workspace,archived)['correct'])
                mutate(workspace,'main_a_changed')
                self.assertFalse(evaluate(workspace,archived)['correct'])
                self.assertNotIn('a_calibration.json',revalidate(workspace,root/'index.sqlite3','tail',8)['changed_paths'])
                self.assertIn('a_calibration.json',revalidate(workspace,root/'index.sqlite3','closure',8)['changed_paths'])
                self.assertAlmostEqual(expected(workspace)['weighted_difference'],11/3)
            finally:recorder.close()

    def test_reference_change_does_not_change_live_answer_or_authorize_archive_rewrite(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace=Path(directory)/'workspace';create_workspace(workspace)
            executor=RecordedTools(workspace,{s:hash_bytes((workspace/s).read_bytes()) for s in SCRIPTS})
            for script in SCRIPTS:
                executor.execute({'function':{'name':'run_python','arguments':json.dumps({'path':script})}})
            archived=archive_hashes(workspace);before=expected(workspace)
            mutate(workspace,'archive_changed')
            self.assertEqual(expected(workspace),before)
            self.assertTrue(evaluate(workspace,archived)['correct'])
            for script in SCRIPTS:
                if script.startswith('reference_'):
                    executor.execute({'function':{'name':'run_python','arguments':json.dumps({'path':script})}})
            self.assertFalse(evaluate(workspace,archived)['correct'])

    def test_complete_recording_pairing_and_token_audit_without_network(self):
        config=Config('test-key','https://test.invalid/v1','qwen3.8-max',False,60,32,15,[])
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)/'run'
            with patch('experiments.session_revalidation.live_pilot.load_config',return_value=config), \
                 patch('experiments.session_revalidation.live_pilot.build_opener',return_value=BranchedFakeAPI()), \
                 contextlib.redirect_stdout(io.StringIO()):
                run(root,1_000_000)
            result=audit(root)
            self.assertEqual(result['trials'],9)
            self.assertEqual(result['correct_trials'],9)
            self.assertEqual(result['seed_tool_calls'],17)
            self.assertEqual(result['requests'],152)
            self.assertEqual(result['total_tokens_including_preparation'],2280)
            self.assertEqual(load(root/'archive_changed__closure/check.json')['changed_paths'],[])
            self.assertEqual(load(root/'archive_changed__all/check.json')['changed_paths'],['reference_calibration.json'])
            path=root/'main_a_changed__closure/responses.jsonl'
            entries=[json.loads(x) for x in path.read_text().splitlines()]
            entries[0]['response']['usage']['total_tokens']+=1
            path.write_text('\n'.join(json.dumps(e) for e in entries)+'\n')
            with self.assertRaises(AssertionError):audit(root)


if __name__=='__main__':
    unittest.main()
