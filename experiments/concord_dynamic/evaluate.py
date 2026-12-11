"""Apply the frozen decision gate after both batches pass full replay audits."""
import argparse
import json
from pathlib import Path

from . import pilot as p


def paired(summary, baseline, candidate):
    cells = {(r['task'], r.get('repeat', 1), r['mode']): r for r in summary['trials']}
    pairs = [(row, cells[task, repeat, candidate]) for (task, repeat, mode), row in cells.items()
             if mode == baseline]
    source = sum(a['total_tokens'] for a, b in pairs)
    target = sum(b['total_tokens'] for a, b in pairs)
    return {'pairs': len(pairs), 'baseline_tokens': source, 'candidate_tokens': target,
            'saving_pct': 100 * (1 - target / source) if source else None,
            'accuracy_losses': [{'task': a['task'], 'repeat': a.get('repeat', 1),
                                 'baseline_answer': a['answer'], 'candidate_answer': b['answer'],
                                 'gold': a['gold']} for a, b in pairs if a['exact_match'] and not b['exact_match']],
            'accuracy_gains': [{'task': a['task'], 'repeat': a.get('repeat', 1)}
                              for a, b in pairs if not a['exact_match'] and b['exact_match']]}


def evaluate(primary, controls):
    audit = p.base.read(primary / 'audit.json')
    control_audit = p.base.read(controls / 'audit.json')
    assert audit['status'] == control_audit['status'] == 'passed'
    main, matched = [p.base.read(root / 'summary.json') for root in (primary, controls)]
    comparisons = {name: {baseline: paired(summary, baseline, 'dynamic') for baseline in ('stock', 'flat')}
                   for name, summary in (('primary', main), ('matched', matched))}
    differences = {}
    for label, root, summary in (('primary', primary, main), ('matched', controls, matched)):
        modes = {}
        for trial in summary['trials']:
            records = [json.loads(line) for line in
                       (root / 'trials' / trial['id'] / 'projection.jsonl').read_text().splitlines()]
            row = modes.setdefault(trial['mode'], {'requests_including_replayed_prefix': 0,
                                                   'flat_dynamic_different': 0, 'active_requests': 0})
            row['requests_including_replayed_prefix'] += len(records)
            row['flat_dynamic_different'] += sum(not record['flat_dynamic_same'] for record in records)
            row['active_requests'] += sum(record['statistics']['active'] for record in records)
        differences[label] = modes
    conditions = {'primary_stock_screen': audit['analysis']['dynamic']['stock_screen_passed'],
                  'primary_better_than_flat': comparisons['primary']['flat']['saving_pct'] > 0,
                  'primary_no_accuracy_loss_vs_flat': not comparisons['primary']['flat']['accuracy_losses'],
                  'matched_has_tasks': bool(matched['trials']),
                  'matched_real_policy_differences': any(row['flat_dynamic_different']
                                                         for row in differences['matched'].values())}
    for baseline, row in comparisons['matched'].items():
        conditions['matched_saves_vs_' + baseline] = row['saving_pct'] is not None and row['saving_pct'] > 0
        conditions['matched_no_accuracy_loss_vs_' + baseline] = not row['accuracy_losses']
    ledgers = [p.base.read(root / 'usage.json') for root in (primary, controls)]
    spending = {key: sum(ledger['reported_' + key] for ledger in ledgers)
                for key in ('prompt_tokens', 'completion_tokens', 'total_tokens', 'cached_tokens')}
    assert spending['total_tokens'] == matched['combined_actual_tokens'] <= 2000000
    return {'status': 'completed', 'decision_gate_passed': all(conditions.values()),
            'conditions': conditions, 'comparisons': comparisons, 'mechanism_coverage': differences,
            'primary_statistical_analysis': audit['analysis'], 'actual_spending': spending,
            'actual_requests': sum(ledger['responses'] for ledger in ledgers),
            'interpretation': 'Frozen screening gate, not statistical accuracy noninferiority proof',
            'model_calls_in_evaluation': 0}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--primary', type=Path, required=True)
    parser.add_argument('--controls', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.primary.resolve(), args.controls.resolve())
    p.save(args.output.resolve(), result)
    print(json.dumps(result, ensure_ascii=False))
