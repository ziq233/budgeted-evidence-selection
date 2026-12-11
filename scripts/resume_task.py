"""Explicit task capture or local environment/4 continuation; no implicit model calls."""
import argparse
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from agentip.config import load_config
from agentip.continuation_runtime import ContinuationExperiment
from agentip.eee.v4.checkpoint import capture_task
from agentip.eee.v4.verification import CONTRACTS
from scripts.compare_notice_policy import PolicyClient


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    capture = actions.add_parser('capture', help='Save a task graph without calling a model')
    capture.add_argument('--run', required=True)
    capture.add_argument('--out', required=True, type=Path)
    resume = actions.add_parser('resume', help='Call the configured model in a separate paused fork')
    resume.add_argument('--run', required=True)
    resume.add_argument('--capture', required=True, type=Path)
    resume.add_argument('--python', required=True, type=Path)
    resume.add_argument('--search-root', required=True, action='append')
    resume.add_argument('--verifier', required=True, choices=sorted(CONTRACTS))
    resume.add_argument('--result-detail', choices=['full', 'status'], default='full')
    resume.add_argument('--token-limit', required=True, type=int)
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', args.run):
        raise ValueError('Invalid run name')
    target = ROOT / 'runs' / args.run
    if args.action == 'capture':
        state = json.loads((target / 'checkpoint.json').read_text(encoding='utf-8'))
        result = capture_task(state, target / 'workspace')
        with args.out.open('x', encoding='utf-8') as handle:
            handle.write(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
        print(json.dumps({'capture': str(args.out), 'stages': result['order'], 'model_calls': 0}, ensure_ascii=False))
    else:
        if args.token_limit <= 0:
            raise ValueError('A positive returned-token soft limit is required')
        path = target / 'task_api.jsonl'
        if path.exists():
            raise FileExistsError('Refusing to overwrite or retry an existing API trace')
        config = load_config()
        budget = {'used': 0, 'limit': args.token_limit}
        client = PolicyClient(config, path, budget)
        result = ContinuationExperiment(config, client=client).resume_task(args.run, args.python,
            json.loads(args.capture.read_text(encoding='utf-8')), args.search_root, args.verifier, args.result_detail)
        print(json.dumps({'result': result, 'known_returned_tokens': budget['used']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
