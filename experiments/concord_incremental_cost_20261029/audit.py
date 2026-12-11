"""Recompute result accounting without importing the maintenance engine."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(output):
    root = Path(__file__).resolve().parents[2]
    protocol = json.loads((output / 'protocol.json').read_text())
    summary = json.loads((output / 'summary.json').read_text())
    cases = {c['id']: c for c in json.loads((output / 'workload.json').read_text())}
    checked_files = {}
    for group in ('source_hashes', 'input_hashes'):
        for name, expected in protocol[group].items():
            if sha(root / name) != expected:
                raise AssertionError('Frozen hash mismatch: ' + name)
            checked_files[name] = expected
    if sha(output / 'workload.json') != protocol['workload_sha256']:
        raise AssertionError('Workload hash mismatch')
    rows = []
    for item in protocol['schedule']:
        path = output / f"r{item['repeat']:02d}--{item['arm']}" / 'result.json'
        selected = json.loads(path.read_text())
        if {r['case'] for r in selected} != cases.keys():
            raise AssertionError('Missing or unexpected cases')
        for row in selected:
            if row['repeat'] != item['repeat'] or row['arm'] != item['arm']:
                raise AssertionError('Incorrect case association')
            if abs(row['full_local_seconds'] - sum(row['phases'].values())) > 1e-12:
                raise AssertionError('Local timing total incorrect')
            case = cases[row['case']]
            expected_checks = sum(len(s['expected']) for s in case['steps'])
            if row['exact_query_checks'] != expected_checks:
                raise AssertionError('Query check accounting incorrect')
            per_step = [hashlib.sha256(encode(s['expected'])).hexdigest() for s in case['steps']]
            expected_digest = hashlib.sha256(encode(per_step)).hexdigest()
            if row['output_digest'] != expected_digest:
                raise AssertionError('Worker output checksum differs from frozen oracle')
            rows.append(row)
        checked_files[str(path.relative_to(root))] = sha(path)
    for kind, arm_summaries in summary['aggregate'].items():
        baseline = [sum(r['full_local_seconds'] for r in rows
                        if r['kind'] == kind and r['arm'] == 'journal-simple' and r['repeat'] == repeat)
                    for repeat in range(1, protocol['repeats'] + 1)]
        for arm, metrics in arm_summaries.items():
            times = [sum(r['full_local_seconds'] for r in rows
                         if r['kind'] == kind and r['arm'] == arm and r['repeat'] == repeat)
                     for repeat in range(1, protocol['repeats'] + 1)]
            savings = [1 - t / b for t, b in zip(times, baseline)]
            for key, value in [('repeat_seconds', times), ('median_seconds', statistics.median(times)),
                               ('paired_savings_vs_journal_simple', savings),
                               ('median_paired_saving', statistics.median(savings)),
                               ('positive_repeats', sum(s > 0 for s in savings))]:
                if metrics[key] != value:
                    raise AssertionError('Summary recomputation failed: ' + key)
    if len(rows) != summary['timed_case_runs']:
        raise AssertionError('Run count mismatch')
    checks = sum(r['exact_query_checks'] for r in rows)
    if checks != summary['exact_query_checks_all_timing_repeats']:
        raise AssertionError('Total check count mismatch')
    result = {'status': 'passed', 'timed_case_runs': len(rows), 'exact_query_checks': checks,
        'checked_file_hashes': checked_files, 'no_model_calls_in_protocol': protocol['model_calls'] == 0,
        'timing_totals_and_group_statistics_recomputed': True,
        'all_output_digests_match_frozen_original_tool_or_mechanism_oracles': True,
        'audit_scope': 'Independent accounting/hash verification; worker output assertions are not rerun here.',
        'summary_sha256': sha(output / 'summary.json'), 'protocol_sha256': sha(output / 'protocol.json')}
    with (output / 'independent-accounting-audit.json').open('x') as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write('\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'checked_file_hashes'}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    run(args.output.resolve())
