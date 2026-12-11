"""Offline typed-environment restoration matrix. All errors stop; no API calls.

The registered 24 conditions include two deliberate coverage misses and one
unsupported WAL refusal. They are not counted as successful semantic recovery.
The broad file baseline has a different scope/cost from the typed detector.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import traceback

from experiments.session_revalidation import environment_scenarios as scenarios
from experiments.session_revalidation import resource_adapters
from experiments.session_revalidation import resource_resume


ROOT = Path(__file__).resolve().parents[2]
CODE_FILES = ('experiments/session_revalidation/resource_adapters.py',
              'experiments/session_revalidation/resource_resume.py',
              'experiments/session_revalidation/environment_scenarios.py',
              'experiments/session_revalidation/environment_benchmark.py')


def code_hashes():
    return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in CODE_FILES}


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _assert(actual, expected, label):
    if actual != expected:
        raise AssertionError(label + ': ' + repr(actual) + ' != ' + repr(expected))


def _keywords(fixture):
    return {'python': fixture.python, 'environment': fixture.environment,
            'package_roots': ['packages'], 'hmac_key': scenarios.HMAC_KEY}


def _file_baseline(before, after):
    """Frozen existing paths; no discovery of new paths after pause.

    This offline counterfactual is computed from the independent integrity
    ledger. Its logical read scope is reported, not claimed to be equal-cost.
    """
    changed = [path for path, fact in before.items()
               if path not in after or fact['sha256'] != after[path]['sha256']]
    return {'name': 'frozen_existing_file_hash', 'frozen_paths': sorted(before),
            'changed_paths': sorted(changed), 'results_require_review': ['aggregate', 'report'] if changed else [],
            'logical_path_checks': len(before),
            'logical_current_file_bytes': sum(after[path]['bytes'] for path in before if path in after),
            'evaluation': 'Offline counterfactual over all existing fixture files; broader/different scope, not equal cost.'}


def _score(predicted, expected):
    p, e = set(predicted), set(expected)
    return {'true_positive': len(p & e), 'false_positive': len(p - e),
            'false_negative': len(e - p), 'true_negative': len({'aggregate', 'report'} - p - e)}


def summarize(records, protocol):
    accepted = [row for row in records if row['status'] != 'expected_refusal']
    method_names = ('typed', 'frozen_existing_file_hash', 'any_typed_change')
    comparison = {}
    for name in method_names:
        semantic, changed_outputs = [], []
        for row in accepted:
            predicted = row['predictions'][name]
            semantic.append(_score(predicted, row['expectations']['semantic_results_require_review']))
            changed_outputs.append(_score(predicted, row['actual_changed_results']))
        comparison[name] = {
            'vs_declared_and_known_fixture_dependency_oracle': {k: sum(score[k] for score in semantic) for k in ('true_positive', 'false_positive', 'false_negative', 'true_negative')},
            'vs_actual_business_output_difference': {k: sum(score[k] for score in changed_outputs) for k in ('true_positive', 'false_positive', 'false_negative', 'true_negative')},
            'accepted_cases': len(accepted), 'result_decisions': 2 * len(accepted),
        }
    cost = {}
    for stage in ('capture', 'check'):
        rows = [row[stage + '_cost'] for row in records if row[stage + '_cost'] is not None]
        keys = sorted({key for row in rows for key in row if key != 'elapsed_seconds'})
        cost[stage] = {key: sum(row.get(key, 0) for row in rows) for key in keys}
        cost[stage]['measured_elapsed_seconds'] = sum(row['elapsed_seconds'] for row in rows)
        cost[stage]['completed_cost_records'] = len(rows)
    return {
        'schema': 'environment-benchmark-summary/1', 'registered_cases': len(protocol['cases']),
        'completed_cases': len(records), 'accepted_checks': len(accepted),
        'expected_refusals': [row['id'] for row in records if row['status'] == 'expected_refusal'],
        'coverage_misses': [row['id'] for row in accepted if row['status'] == 'known_coverage_miss'],
        'declared_selector_contract_matches': sum(row['declared_contract_match'] is True for row in accepted),
        'business_oracle_matches': sum(row['business_oracle_match'] for row in records),
        'read_only_checks': sum(row['read_only_check'] for row in records),
        'business_output_changed_cases': [row['id'] for row in records if row['actual_changed_results']],
        'conservative_review_without_output_change': [row['id'] for row in accepted
            if row['predictions']['typed'] and not row['actual_changed_results']],
        'next_behavior_changed_while_presence_met': [row['id'] for row in accepted
            if row['expectations']['coverage_boundary'] == 'metadata_presence_does_not_certify_next_behavior'],
        'comparison': comparison, 'cost': cost,
        'model_calls': 0, 'provider_tokens': None, 'token_savings_measured': False,
        'cost_limits': ['No API continuation or token estimate was performed.',
            'Refused checks have no completed adapter cost record; partial refusal cost is not reported as zero.',
            'Integrity hashing, baseline ledger generation, fixture execution and artifact writing are outside detector cost.',
            'The 24 cases are mechanism conditions across 9 synthetic workflow families, not 24 independent natural tasks.',
            'A review flag is not proof the old business answer changed; compare the separate output-difference oracle.',
            'Package facts cover metadata, future predicates do not establish behavioral compatibility.',
            'Scope is caller-declared; dynamic and omitted dependencies remain uncovered.'],
    }


def run(output, *, cases=scenarios.CASES, python=None):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('output exists; reruns and overwrites are prohibited: ' + str(output))
    cases = tuple(cases)
    if not cases or len(set(cases)) != len(cases) or any(case not in scenarios.CASES for case in cases):
        raise ValueError('cases must be a unique nonempty registered subset')
    output.mkdir(parents=True)
    frozen_code = code_hashes()
    protocol = {'schema': 'environment-benchmark/1',
        'cases': [{'id': family + '__' + condition, 'family': family, 'condition': condition,
                   'expectations': scenarios.expectations(family, condition)} for family, condition in cases],
        'execution_order': [family + '__' + condition for family, condition in cases],
        'code_sha256': frozen_code, 'historical_model_context': 'synthetic actual tool outputs, full prefix retained',
        'dependency_provenance': 'caller_declared before every mutation; no automatic discovery claim',
        'api_calls_planned': 0, 'provider_token_measurement': False,
        'synthetic_hmac_key': 'Public fixture constant for repeatable tests only; not a production secret or authenticity guarantee.',
        'baselines': ['frozen entire existing fixture file list; content change marks all results',
                      'any change in the same typed scope marks all results'],
        'independent_oracles': ['declared selector impact', 'known actual fixture dependency impact', 'actual business output values'],
        'preparation_rule': 'All manifests, messages, checkpoints and evaluation labels are persisted before the first mutation.',
        'failure_rule': 'Unexpected error is persisted and stops the complete run; no retry or alternative implementation.'}
    scenarios.dump(output / 'protocol.json', protocol)
    fixtures, prepared, records = [], {}, []
    active_case = None
    try:
        for family, condition in cases:
            active_case = family + '__' + condition
            case_dir = output / 'cases' / active_case
            fixture = scenarios.create_fixture(case_dir / 'workspace', family, condition, python=python)
            fixtures.append(fixture)
            actual = scenarios.execute(fixture)
            _assert(actual['results'], scenarios.oracle(fixture, after=False), active_case + ' before business oracle')
            next_actual = scenarios.execute_next(fixture, after=False)
            scenarios.dump(fixture.workspace / 'cached_results.json', actual['results'])
            messages = scenarios.messages_for(fixture, actual)
            scenarios.dump(case_dir / 'manifest.json', fixture.manifest)
            scenarios.dump(case_dir / 'messages.json', messages)
            scenarios.dump(case_dir / 'expectations.json', scenarios.expectations(family, condition))
            scenarios.dump(case_dir / 'task_before.json', actual)
            scenarios.dump(case_dir / 'next_before.json', next_actual)
            before = scenarios.tree_hashes(fixture.workspace)
            checkpoint = resource_resume.capture(fixture.workspace, fixture.manifest, messages, **_keywords(fixture))
            after = scenarios.tree_hashes(fixture.workspace)
            _assert(before, after, active_case + ' capture mutated workspace')
            scenarios.dump(case_dir / 'checkpoint.json', checkpoint)
            scenarios.dump(case_dir / 'capture_read_only.json', {'before': before, 'after': after, 'unchanged': True})
            prepared[active_case] = {'manifest_sha256': _digest(case_dir / 'manifest.json'),
                'messages_sha256': _digest(case_dir / 'messages.json'),
                'checkpoint_sha256': _digest(case_dir / 'checkpoint.json'),
                'expectations_sha256': _digest(case_dir / 'expectations.json'),
                'task_before_sha256': _digest(case_dir / 'task_before.json')}
        _assert(code_hashes(), frozen_code, 'code changed during preparation')
        scenarios.dump(output / 'prepared.json', {'cases': prepared, 'all_prepared_before_mutation': True,
                                                'code_sha256': frozen_code})
        for fixture in fixtures:
            active_case = fixture.identifier
            case_dir = output / 'cases' / active_case
            for name in ('manifest', 'messages', 'checkpoint', 'expectations', 'task_before'):
                _assert(_digest(case_dir / (name + '.json')), prepared[active_case][name + '_sha256'], 'prepared file changed: ' + name)
            checkpoint = json.loads((case_dir / 'checkpoint.json').read_text())
            messages = json.loads((case_dir / 'messages.json').read_text())
            expected = json.loads((case_dir / 'expectations.json').read_text())
            old_results = json.loads((case_dir / 'task_before.json').read_text())['results']
            baseline_before = json.loads((case_dir / 'capture_read_only.json').read_text())['before']
            scenarios.mutate(fixture)
            actual = scenarios.execute(fixture)
            _assert(actual['results'], scenarios.oracle(fixture, after=True), active_case + ' after business oracle')
            next_actual = scenarios.execute_next(fixture, after=True)
            scenarios.dump(case_dir / 'task_after.json', actual)
            scenarios.dump(case_dir / 'next_after.json', next_actual)
            _assert(json.loads((fixture.workspace / 'cached_results.json').read_text()), old_results, 'old cached results changed')
            before_check = scenarios.tree_hashes(fixture.workspace)
            bundle, refusal = None, None
            try:
                bundle = resource_resume.check(fixture.workspace, checkpoint, messages, **_keywords(fixture))
            except resource_adapters.ResourceError as error:
                if expected['expected_rejection'] is None or expected['expected_rejection'] not in str(error):
                    raise
                refusal = {'type': type(error).__name__, 'message': str(error),
                           'expected': True, 'stage': 'check', 'model_calls': 0,
                           'completed_cost_record': None, 'not_business_recovery_success': True}
            after_check = scenarios.tree_hashes(fixture.workspace)
            _assert(before_check, after_check, active_case + ' check mutated workspace')
            scenarios.dump(case_dir / 'check_read_only.json', {'before': before_check, 'after': after_check, 'unchanged': True})
            file_baseline = _file_baseline(baseline_before, after_check)
            actual_changed = sorted(name for name in old_results if old_results[name] != actual['results'][name])
            record = {'id': active_case, 'family': fixture.family, 'condition': fixture.condition,
                'workspace_at_check': str(fixture.workspace), 'expectations': expected,
                'business_oracle_match': True, 'actual_changed_results': actual_changed,
                'read_only_capture': True, 'read_only_check': True,
                'capture_cost': checkpoint['capture_cost'], 'check_cost': None,
                'baselines': {'frozen_existing_file_hash': file_baseline},
                'model_calls': 0, 'next_step_actual': next_actual,
                'cached_results_preserved': True,
                'integrity_audit_bytes': sum(f['bytes'] for f in baseline_before.values()) * 2 +
                                         sum(f['bytes'] for f in before_check.values()) * 2}
            if refusal is not None:
                scenarios.dump(case_dir / 'rejection.json', refusal)
                snapshot = case_dir / 'check_workspace_snapshot'
                shutil.copytree(fixture.workspace, snapshot)
                copied = scenarios.tree_hashes(snapshot)
                _assert(copied, after_check, 'WAL evidence snapshot does not match checked state')
                record.update(status='expected_refusal', declared_contract_match=None,
                              semantic_dependency_oracle_match=None, predictions={},
                              preserved_check_workspace=str(snapshot), refusal=refusal,
                              wal_lifecycle='Real writer held through check; stable checked bytes copied before connection close. Detector did not checkpoint.')
                fixture.writer.close()
                fixture.writer = None
            else:
                if expected['expected_rejection'] is not None:
                    raise AssertionError('registered unsupported condition was silently accepted')
                _assert(bundle['changed_resources'], expected['resource_fact_changes'], active_case + ' typed facts')
                _assert(bundle['results_require_review'], expected['declared_results_require_review'], active_case + ' declared impact')
                _assert(bundle['unmet_requirements'], expected['unmet_requirements'], active_case + ' next requirements')
                _assert(bundle['goal_results_require_review'], [r for r in expected['declared_results_require_review'] if r == 'report'], active_case + ' goals')
                semantic_match = bundle['results_require_review'] == expected['semantic_results_require_review']
                if not semantic_match and expected['coverage_boundary'] not in (
                        'package_metadata_cannot_detect_same_version_code_change', 'caller_omitted_actual_dependency'):
                    raise AssertionError('unexpected semantic coverage miss')
                notice = resource_resume.render(bundle)
                if not isinstance(notice, str):
                    raise TypeError('render must return text')
                (case_dir / 'notice.txt').write_text(notice)
                scenarios.dump(case_dir / 'check.json', bundle)
                typed_all = ['aggregate', 'report'] if bundle['changed_resources'] else []
                record.update(status='declared_scope_match' if semantic_match else 'known_coverage_miss',
                    declared_contract_match=True, semantic_dependency_oracle_match=semantic_match,
                    changed_resources=bundle['changed_resources'],
                    unmet_requirements=bundle['unmet_requirements'],
                    predictions={'typed': bundle['results_require_review'],
                                 'frozen_existing_file_hash': file_baseline['results_require_review'],
                                 'any_typed_change': typed_all},
                    notice_utf8_bytes=len(notice.encode('utf-8')), check_cost=bundle['cost'])
                record['baselines']['any_typed_change'] = {'same_resource_scope': True,
                    'results_require_review': typed_all,
                    'evaluation': 'Reuses the exact same typed facts; changes all result decisions indiscriminately.'}
            scenarios.dump(case_dir / 'evaluation.json', record)
            records.append(record)
            scenarios.dump(output / 'results.json', records)
        _assert(code_hashes(), frozen_code, 'code changed during execution')
        for identifier, hashes in prepared.items():
            for name in ('manifest', 'messages', 'checkpoint', 'expectations', 'task_before'):
                _assert(_digest(output / 'cases' / identifier / (name + '.json')), hashes[name + '_sha256'], 'frozen input changed after run')
        summary = summarize(records, protocol)
        scenarios.dump(output / 'summary.json', summary)
        scenarios.dump(output / 'completion.json', {'complete': True, 'cases': len(records), 'model_calls': 0,
            'protocol_sha256': _digest(output / 'protocol.json'), 'code_sha256': frozen_code,
            'summary_sha256': _digest(output / 'summary.json')})
        return summary
    except BaseException as error:
        scenarios.dump(output / 'failure.json', {'case': active_case, 'type': type(error).__name__,
            'message': str(error), 'traceback': traceback.format_exc(), 'completed_cases': len(records),
            'model_calls': 0, 'retry_permitted': False})
        raise
    finally:
        for fixture in fixtures:
            if fixture.writer is not None:
                fixture.writer.close()
                fixture.writer = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.output), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
