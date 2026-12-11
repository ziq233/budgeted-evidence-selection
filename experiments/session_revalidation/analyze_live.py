"""Read-only audit of model accounting, pairing, and independently scored outputs."""
import argparse
import json
from pathlib import Path
import sqlite3

from experiments.session_revalidation.live_pilot import hash_bytes, message_hash, write_json
from experiments.session_revalidation.research_task import evaluate


def load(path):
    return json.loads(path.read_text())


def analyze(root):
    completed, protocol = load(root / 'completion.json'), load(root / 'protocol.json')
    rows, seed = load(root / 'results.json'), load(root / 'seed/state.json')
    seed_summary = load(root / 'seed_summary.json')
    prefix_sha = message_hash(seed['messages'])
    assert prefix_sha == seed_summary['messages_sha256']
    assert len(rows) == completed['trials'] == 8
    assert len({(r['condition'], r['policy']) for r in rows}) == 8
    request_count, tokens, cached = 0, 0, 0
    initial_by_condition = {}
    ledger = []
    for folder in [root / 'seed', *[root / (r['condition'] + '__' + r['policy']) for r in rows]]:
        state = load(folder / 'state.json')
        responses = [json.loads(line) for line in (folder / 'responses.jsonl').read_text().splitlines()]
        requests = [json.loads(line) for line in (folder / 'requests.jsonl').read_text().splitlines()]
        tally = {k: sum(r['response']['usage'][k] for r in responses) for k in state['usage']}
        assert tally == state['usage']
        assert len(responses) == len(requests) == state['model_calls']
        request_count += len(responses)
        tokens += tally['total_tokens']
        cached_count = sum(r['response']['usage'].get('prompt_tokens_details', {}).get('cached_tokens', 0)
                           for r in responses)
        cached += cached_count
        ledger.append({'segment': folder.name, **tally, 'cached_prompt_tokens': cached_count})
        if folder.name == 'seed':
            continue
        initial = load(folder / 'initial_messages.json')
        assert message_hash(initial[:-1]) == prefix_sha
        assert state['messages'][:len(initial)] == initial
        condition, policy = folder.name.split('__')
        workspace_hashes = load(folder / 'initial_workspace_sha256.json')
        if condition in initial_by_condition:
            assert workspace_hashes == initial_by_condition[condition]
        initial_by_condition[condition] = workspace_hashes
        evaluation = evaluate(folder / 'workspace')
        assert evaluation == load(folder / 'evaluation.json')
        row = next(r for r in rows if r['condition'] == condition and r['policy'] == policy)
        assert row['correct'] == evaluation['correct']
    assert request_count == completed['requests']
    assert tokens == completed['total_tokens_including_preparation'] == load(root / 'usage.json')['total_tokens']
    changed_inputs = sorted(name for name, digest in initial_by_condition['unchanged'].items()
                            if initial_by_condition['calibration_changed'][name] != digest)
    assert changed_inputs == ['calibration.json']
    index = root / 'seed/observations.sqlite3'
    assert hash_bytes(index.read_bytes()) == seed_summary['index_sha256']
    connection = sqlite3.connect(index.resolve().as_uri() + '?mode=ro', uri=True)
    observed = [r[0] for r in connection.execute('SELECT seq FROM events ORDER BY seq')]
    connection.close()
    ids = [json.loads(m['content'])['observation_id'] for m in seed['messages'] if m['role'] == 'tool']
    assert ids == observed
    return {'status': 'audit_passed', 'seed_observations': len(observed),
            'window': protocol['window'], 'same_prefix_all_arms': True,
            'same_initial_workspace_within_condition': True, 'only_changed_input': changed_inputs,
            'observation_ids_match_model_visible_history': True,
            'requests': request_count, 'provider_total_tokens': tokens,
            'cached_prompt_tokens_included_in_total': cached, 'ledger': ledger,
            'correct_trials': sum(r['correct'] for r in rows),
            'limitations': ['one prefix and one trial per condition and policy',
                            'synthetic task data with real model-selected calls',
                            'restricted tools and pre-existing scripts',
                            'not a natural month-long deployment',
                            'no source novelty or generalized token savings established']}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--save', action='store_true')
    args = parser.parse_args()
    result = analyze(args.root)
    if args.save:
        if (args.root / 'audit.json').exists():
            raise FileExistsError('Audit report already exists')
        write_json(args.root / 'audit.json', result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
