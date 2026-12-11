"""Explicit v3 capture / local continuation. This implementation is not yet tested."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from agentip.config import load_config
from agentip.eee.v3.checkpoint import build_checkpoint
from agentip.evidence_runtime import EvidenceExperiment
from scripts.compare_notice_policy import PolicyClient


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    capture = actions.add_parser('capture', help='Read a paused session and write a new v3 sidecar; no model calls')
    capture.add_argument('--run', required=True)
    capture.add_argument('--out', type=Path, required=True)
    capture.add_argument('--next-script', help='Required only when the next step is not uniquely inferable')
    resume = actions.add_parser('resume', help='Explicitly execute a local trial and call the configured model')
    resume.add_argument('--run', required=True, help='Use a separate fork; historical trials must be preserved')
    resume.add_argument('--capture', type=Path, required=True)
    resume.add_argument('--python', type=Path, required=True)
    resume.add_argument('--search-root', action='append', required=True, help='Workspace-relative authorized search root')
    resume.add_argument('--verifier', choices=['log-summary-v1'])
    resume.add_argument('--token-limit', type=int, required=True, help='Returned-token soft limit; last call may overshoot')
    args = parser.parse_args()
    import re
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', args.run):
        raise ValueError('Invalid run name')
    folder = ROOT / 'runs' / args.run
    if args.action == 'capture':
        if args.out.exists():
            raise FileExistsError(args.out)
        state = json.loads((folder / 'checkpoint.json').read_text())
        result = build_checkpoint(state, folder / 'workspace', args.next_script)
        with args.out.open('x', encoding='utf-8') as handle:
            handle.write(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
        print(json.dumps({'capture': str(args.out), 'next_script': result['next_script'],
                          'model_requests': 0}, ensure_ascii=False))
    else:
        if args.token_limit <= 0:
            raise ValueError('A positive token soft limit is required')
        api_path = folder / 'evidence_v3_api.jsonl'
        if api_path.exists():
            raise FileExistsError('Refusing to overwrite or retry an existing v3 API trace')
        budget = {'used': 0, 'limit': args.token_limit}
        config = load_config()
        client = PolicyClient(config, api_path, budget)
        result = EvidenceExperiment(config, client=client).resume_with_evidence(
            args.run, args.python, json.loads(args.capture.read_text()), args.search_root, args.verifier)
        print(json.dumps({'result': result, 'known_returned_tokens': budget['used'],
                          'token_limit_type': 'soft; before each request'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
