"""Additional task-failure and mechanism audit for the frozen v4 protocol."""
from collections import Counter
import json
from pathlib import Path

from . import native_cache_audit as base

RUN = base.ROOT/'runs/concord-cache-native-20261029-v4'


def main():
    base.main(RUN)
    audit = base.read(RUN/'independent-audit.json')
    results = base.read(RUN/'results.json')
    protocol = base.read(RUN/'protocol.json')
    worlds = base.read(RUN/'initial-contexts.json')
    failures, counts, pairs, strata = [], {}, [], {}
    initial_rows_verified = 0
    for row in results:
        folder = RUN/'trials'/row['id']
        context_path = folder/'trajectories'/row['task']/'execution_context.json'
        context = base.read(context_path)
        for namespace, initial_rows in worlds[row['task']]['_dbs'].items():
            expected_rows = Counter(base.canonical(r) for r in initial_rows)
            actual_rows = Counter(base.canonical(r) for r in context['_dbs'][namespace])
            assert not (expected_rows-actual_rows), 'Frozen initial database rows missing from saved actual world history'
            initial_rows_verified += len(initial_rows)
        initial_max = max(r['sandbox_message_index'] for r in worlds[row['task']]['_dbs']['SANDBOX'])
        errors = [r for r in context['_dbs']['SANDBOX']
                  if r['sandbox_message_index'] > initial_max and r.get('tool_call_exception')]
        assert len(errors) == row['tool_errors']
        assert (row['status']=='tool_error') == bool(errors)
        if errors:
            assert row['no_retry'] is True
            assert row['conversation_ended'] is False
        for error in errors:
            exception = error['tool_call_exception']
            if exception == 'ConnectionError: Cellular service is not enabled':
                category = 'model_action_before_required_cellular_enable'
            elif exception.startswith('ValueError: No search criteria are given.'):
                category = 'model_supplied_no_required_search_criterion'
            else:
                raise ValueError('Unclassified official tool error; inspect before a complete audit claim')
            failures.append({'trial':row['id'], 'tool':error['openai_function_name'],
                'exception':exception, 'category':category,
                'changed_observation_exposures_before_stop':row['projection']['counters']['changed_observation_exposures'],
                'context_sha256':base.sha(context_path)})
    for arm in ('stock_concord','strong_dual','append_updates'):
        selected=[r for r in results if r['mode']==arm]
        counts[arm]={'trials':len(selected),
            'tool_error_stopped':sum(r['status']=='tool_error' for r in selected),
            'normally_ended':sum(r['status']=='completed' and r['conversation_ended'] for r in selected),
            'completed_loop_but_not_ended':sum(r['status']=='completed' and not r['conversation_ended'] for r in selected),
            'full_score_and_normally_ended':sum(r['status']=='completed' and r['conversation_ended'] and r['official_evaluation']['similarity']==1 for r in selected)}
    for task in protocol['tasks']:
        for repeat in (1,2):
            arms={r['mode']:r for r in results if r['task']==task and r['repeat']==repeat}
            assert len(arms)==3
            scores={k:r['official_evaluation']['similarity'] for k,r in arms.items()}
            changes={k:r['projection']['counters']['changed_observation_exposures'] for k,r in arms.items()}
            pairs.append({'task':task,'repeat':repeat,'scores':scores,
                'candidate_delta_vs_stock':scores['append_updates']-scores['stock_concord'],
                'candidate_delta_vs_strong':scores['append_updates']-scores['strong_dual'],
                'candidate_below_either':scores['append_updates'] < max(scores['stock_concord'],scores['strong_dual']),
                'changed_observation_exposures':changes,
                'any_arm_mechanism_triggered':any(changes.values()),
                'statuses':{k:r['status'] for k,r in arms.items()}})
    for trigger in (False,True):
        selected_pairs=[p for p in pairs if p['any_arm_mechanism_triggered']==trigger]
        selected_ids={(p['task'],p['repeat']) for p in selected_pairs}
        strata[str(trigger)]={arm:{
            'trials':len([r for r in results if r['mode']==arm and (r['task'],r['repeat']) in selected_ids]),
            'total_tokens':sum(r['usage']['total_tokens'] for r in results if r['mode']==arm and (r['task'],r['repeat']) in selected_ids),
            'uncached_prompt_tokens':sum(r['usage']['uncached_prompt_tokens'] for r in results if r['mode']==arm and (r['task'],r['repeat']) in selected_ids)}
            for arm in ('stock_concord','strong_dual','append_updates')}
    audit.update(task_failure_counts=counts, tool_error_diagnostics=failures,
        frozen_initial_rows_verified_in_actual_world_histories=initial_rows_verified,
        tool_error_category_counts=dict(Counter(f['category'] for f in failures)),
        per_task_repeat_score_comparisons=pairs, mechanism_strata_diagnostic_only=strata,
        candidate_below_either_baseline_pair_count=sum(p['candidate_below_either'] for p in pairs),
        prior_calibration_and_failed_development_tokens={'calibration':32045,'v3_tool_error_aborted':4812,
            'v1_v2_model_calls':0,'separate_from_v4':True},
        full_current_experiment_paid_tokens=audit['totals']['total_tokens']+32045+4812,
        failure_auditor_sha256=base.sha(Path(__file__)))
    audit['limitations'] += [
        'Original ToolSandbox can let the model recover after an ordinary tool error; v4 uniformly stops that trial immediately and evaluates its actual partial state. This is not an official leaderboard run.',
        'All tool errors remain in the main comparison; no task, score or token record is removed for favorable results.',
        'Mechanism-triggered strata are post-run diagnostics, not new primary subsets or independent held-out evaluation.',
        'Task failures before any changed observation cannot be attributed to cache repair; nonce and stochastic simulator/model behavior remain potential sources of path differences.',
        'V3 was a failed development run before the v4 stop-rule amendment. The same task set is retained, so v4 is exploratory and not wholly unseen after v3.',
        'Empty expected argument dictionaries in the official trace grader match any arguments; they do not require invalid empty search calls.',
    ]
    (RUN/'independent-audit.json').write_bytes(base.canonical(audit)+b'\n')
    print(json.dumps({k:audit[k] for k in ('task_failure_counts','tool_error_category_counts','candidate_below_either_baseline_pair_count','full_current_experiment_paid_tokens')},ensure_ascii=False))


if __name__=='__main__':
    main()
