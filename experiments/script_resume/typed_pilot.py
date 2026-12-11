"""Separate protocol revision after the preserved r1 schema failure.

Only the shared final instruction gains explicit answer field types. The scorer,
data, scripts, histories, executor, ordering and projection policies are unchanged.
The failed run is never resumed/overwritten; its 2,944 reported tokens reduce the
new run's guard, keeping cumulative protection at 60,000 tokens (14 calls max).
"""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path

from experiments.script_resume import pilot, task, workflow

PRIOR = task.ROOT / 'runs/existing-script-projection-20261015'
PRIOR_TOKENS = 2944
TYPE_REQUIREMENT = ('\n字段类型要求：valid_rows 必须为 JSON 整数，不能加引号；'
                    'monthly 必须为以月份字符串为键、金额字符串为值的 JSON 对象；'
                    'total 必须为字符串；report_exists 必须为 JSON 布尔值。')
BASE_PREPARE_CASE = task.prepare_case


def prepare_typed_case(folder, condition):
    row = BASE_PREPARE_CASE(folder, condition)
    folder = Path(folder)
    for arm in task.ARMS:
        messages = pilot.load(folder / (arm + '.json'))
        messages[-1]['content'] += TYPE_REQUIREMENT
        task.save(folder / (arm + '.json'), messages)
        row['projections'][arm]['messages_sha256'] = workflow.digest(messages)
        row['projections'][arm]['serialized_bytes'] = len(workflow.canonical(messages))
    row['ordinary_equals_evidence'] = row['projections']['ordinary_clear']['messages_sha256'] == row['projections']['evidence_clear']['messages_sha256']
    row['prompt_revision'] = 'Explicit final answer field types; no coercion or scorer change.'
    task.save(folder / 'projections.json', row['projections'])
    task.save(folder / 'prompt_revision.json', {'added_instruction': TYPE_REQUIREMENT,
        'prior_run': str(PRIOR.relative_to(task.ROOT)), 'prior_actual_requests': 2,
        'prior_reported_tokens': PRIOR_TOKENS,
        'reason': 'The cleared-history response used string "6" where the unchanged scorer requires integer 6. Prior failed run retained.'})
    return row


@contextmanager
def configured():
    """Configure the shared runner without editing any source frozen in r1."""
    usage = pilot.load(PRIOR / 'usage.json')
    if not (usage['failed'] and usage['attempted_requests'] == usage['responses'] == 2
            and usage['reported_total_tokens'] == PRIOR_TOKENS):
        raise ValueError('prior failure accounting differs from this protocol revision')
    old_sources, old_budget, old_prepare = pilot.SOURCES, pilot.MAX_TOKENS, task.prepare_case
    pilot.SOURCES = [*old_sources, 'experiments/script_resume/typed_pilot.py', 'experiments/script_resume/test_typed.py',
                     'runs/existing-script-projection-20261015/usage.json',
                     'runs/existing-script-projection-20261015/failure.json']
    pilot.MAX_TOKENS = 60000 - PRIOR_TOKENS
    task.prepare_case = prepare_typed_case
    try:
        yield
    finally:
        pilot.SOURCES, pilot.MAX_TOKENS, task.prepare_case = old_sources, old_budget, old_prepare


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['prepare', 'run', 'audit'])
    parser.add_argument('--output', required=True)
    parser.add_argument('--save')
    args = parser.parse_args()
    with configured():
        if args.command == 'audit':
            from experiments.script_resume.audit import audit
            result = audit(args.output)
            if args.save:
                with Path(args.save).open('xb') as handle:
                    handle.write(workflow.canonical(result) + b'\n')
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            result = pilot.prepare(args.output) if args.command == 'prepare' else pilot.run(args.output)
            keys = ('max_requests', 'logical_trials', 'budget_guard') if args.command == 'prepare' else ('actual_requests', 'reported_total_tokens', 'ordinary_vs_full_total_reduction', 'evidence_vs_ordinary_total_reduction')
            print(json.dumps({k: result[k] for k in keys}, ensure_ascii=False))
