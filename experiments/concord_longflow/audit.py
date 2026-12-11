"""Read-only local preflight for naturally multi-turn, independently graded tasks.

No model client, candidate agent, scenario playback or grader is run. Only new
audit artifacts are written. Metadata rankings are not measured task lengths.
The visibility canary checks the official initial-message export, not a future
candidate's complete information flow.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys
from attrs import evolve

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT/'reproductions/toolsandbox/upstream'
sys.path.insert(0, str(UPSTREAM))

from tool_sandbox.common.execution_context import RoleType, set_current_context
from tool_sandbox.common.message_conversion import to_openai_messages
from tool_sandbox.common.tool_conversion import convert_to_openai_tools
from tool_sandbox.common.tool_discovery import ToolBackend
from tool_sandbox.roles.openai_api_agent import OpenAIAPIAgent
from tool_sandbox.scenarios.multiple_user_turn_scenarios import named_multiple_user_turn_scenarios


SUMMARY_TOOL = re.compile(r'(summari[sz]|condens|compress|compact|manage_context|query_memory)', re.I)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    with path.open('xb') as handle:
        handle.write(canonical(value) + b'\n')


def read_json(path, inputs):
    data = path.read_bytes()
    inputs[str(path.relative_to(ROOT))] = hashlib.sha256(data).hexdigest()
    return json.loads(data)


def public_initial_view(context):
    """Inputs are only a context; no Scenario/Evaluation object is accepted."""
    set_current_context(context)
    messages = OpenAIAPIAgent.get_messages()
    tools = OpenAIAPIAgent.get_available_tools()
    def export(rows):
        visible = OpenAIAPIAgent.filter_messages(rows)
        wire, _ = to_openai_messages(visible)
        return {'messages': wire, 'tools': convert_to_openai_tools(tools)}
    original = export(messages)
    mutated = []
    hidden = 0
    canary = 'HIDDEN_USER_ONLY_CANARY_20261026_473982'
    for message in messages:
        if RoleType.AGENT not in message.visible_to:
            mutated.append(evolve(message, content=canary))
            hidden += 1
        else:
            mutated.append(message)
    if export(mutated) != original or canary.encode() in canonical(original):
        raise AssertionError('Hidden-message canary entered the official agent view')
    return {'public_initial_input_sha256': hashlib.sha256(canonical(original)).hexdigest(),
            'public_message_count': len(original['messages']),
            'hidden_messages_replaced': hidden,
            'official_initial_visibility_canary_passed': True,
            'tools': sorted(tools),
            'tool_modules': {name: tool.__module__ for name, tool in sorted(tools.items())}}


def scenario_inventory(inputs):
    used = set()
    for path in sorted((ROOT/'runs').glob('toolsandbox*/results.json')):
        for trial in read_json(path, inputs):
            if trial.get('scenario'):
                used.add(trial['scenario'])
    scenarios = named_multiple_user_turn_scenarios(ToolBackend.DEFAULT)
    if len(scenarios) != 28:
        raise ValueError('Expected the original 28 multi-user-turn scenarios')
    rows = []
    for name, scenario in sorted(scenarios.items()):
        public = public_initial_view(scenario.starting_context)
        # Evaluation metadata is accessed only here; no target dataframes,
        # expected answers, hidden instructions or evaluator contents exported.
        milestones = len(scenario.evaluation.milestone_matcher.milestones)
        external = sorted(name for name, module in public['tool_modules'].items()
                          if 'rapid_api' in module or 'rapidapi' in module)
        rows.append({'scenario': name, 'previously_used': name in used,
            'official_max_new_messages': scenario.max_messages,
            'official_milestone_count': milestones,
            'name_indicates_two_stage_update': 'twice' in name,
            'explicit_external_service_tools': external,
            'measured_agent_tool_calls': None,
            'provenance': 'Unmodified official ToolSandbox simulated scenario; not production data.',
            **public})
    rows.sort(key=lambda row: (-row['official_milestone_count'],
              -int(row['name_indicates_two_stage_update']), row['scenario']))
    for rank, row in enumerate(rows, 1):
        row['metadata_rank'] = rank
    return {'total': len(rows), 'unused': sum(not row['previously_used'] for row in rows),
            'previous_scenarios': sorted(used), 'rows': rows,
            'ranking_rule': 'Descending official milestone count, then name-indicated two-stage update, then scenario ID. No model calls or score/answer filtering.',
            'length_limit': 'Milestone counts and 30-message caps do not prove more than 10 tool actions. No local multi-user-turn rollouts exist.',
            'visibility_scope': 'Official initial agent exporter canary only. No candidate agent was run; future candidate leakage remains to be audited.'}


def log_files():
    """Bounded actual-log layouts; exclude audit replays and workspace copies."""
    files = set()
    for run in (ROOT/'runs').iterdir():
        if not run.is_dir():
            continue
        files.update(run.glob('trials/*/responses.jsonl'))
        if (run/'events.jsonl').is_file():
            files.add(run/'events.jsonl')
        files.update(run.glob('*_api.jsonl'))
        if run.name.startswith('toolsandbox'):
            files.update(run.glob('*/events.jsonl'))
    return sorted(files)


def recorded_trace_inventory(inputs):
    traces, response_ids, summary_names, all_tool_names = [], set(), Counter(), Counter()
    recognized = ignored = 0
    for path in log_files():
        raw = path.read_bytes()
        inputs[str(path.relative_to(ROOT))] = hashlib.sha256(raw).hexdigest()
        calls, repeated, tools, explicit_summary, roles = [], Counter(), Counter(), [], Counter()
        total_tokens = 0
        missing_usage = 0
        for line in raw.splitlines():
            row = json.loads(line)
            body = row.get('response')
            if not isinstance(body, dict) or not isinstance(body.get('choices'), list):
                ignored += 1
                continue
            recognized += 1
            if body.get('id'):
                response_ids.add(body['id'])
            roles[str(row.get('role', row.get('kind', 'unspecified')))] += 1
            usage = body.get('usage')
            if not isinstance(usage, dict) or type(usage.get('total_tokens')) is not int:
                missing_usage += 1
            else:
                total_tokens += usage['total_tokens']
            this_tools = []
            for choice in body['choices']:
                for call in choice.get('message', {}).get('tool_calls') or []:
                    function = call.get('function', {})
                    name = function.get('name')
                    if not isinstance(name, str):
                        raise TypeError('Recorded structured tool call lacks a name')
                    args = function.get('arguments')
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except json.JSONDecodeError:
                            # Audit records malformed arguments as raw observed
                            # protocol data; it does not execute or repair them.
                            args = {'malformed_json_argument_sha256': hashlib.sha256(args.encode()).hexdigest()}
                    fingerprint = hashlib.sha256(canonical([name, args])).hexdigest()
                    repeated[fingerprint] += 1
                    tools[name] += 1
                    all_tool_names[name] += 1
                    this_tools.append(name)
                    if SUMMARY_TOOL.search(name):
                        summary_names[name] += 1
                        explicit_summary.append({'request_ordinal': len(calls)+1, 'tool': name})
            calls.append({'structured_tool_count': len(this_tools)})
        if not calls:
            continue
        max_tools = max((call['structured_tool_count'] for call in calls), default=0)
        traces.append({'path': str(path.relative_to(ROOT)), 'sha256': inputs[str(path.relative_to(ROOT))],
            'recorded_model_responses': len(calls), 'recorded_structured_tool_calls': sum(tools.values()),
            'distinct_tool_names': dict(tools), 'max_tools_in_one_response': max_tools,
            'exact_repeated_tool_calls_beyond_first': sum(n-1 for n in repeated.values()),
            'explicit_summary_or_memory_tool_calls': explicit_summary,
            'recorded_usage_tokens': total_tokens, 'responses_missing_usage': missing_usage,
            'response_role_or_event_kind_counts': dict(roles),
            'provenance_note': 'Observed local log. May contain copied seed history or a synthetic task; length is not independent evidence of a natural long task.'})
    traces.sort(key=lambda row: (-row['recorded_structured_tool_calls'], -row['recorded_model_responses'], row['path']))
    counts = [row['recorded_structured_tool_calls'] for row in traces]
    return {'traces': traces, 'log_count_with_model_responses': len(traces),
        'recognized_response_records': recognized, 'unique_recorded_response_ids': len(response_ids),
        'non_response_records_ignored': ignored, 'structured_tool_name_counts': dict(all_tool_names),
        'explicit_summary_or_memory_tool_name_counts': dict(summary_names),
        'traces_with_more_than_10_structured_tool_calls': sum(n>10 for n in counts),
        'median_structured_tool_calls_per_recorded_log': statistics.median(counts) if counts else None,
        'scope': 'Only runs/*/trials/*/responses.jsonl, runs/*/events.jsonl, runs/*/*_api.jsonl, and ToolSandbox immediate-child events.jsonl. No audit copies or arbitrary workspace scanning.',
        'cost_limit': 'Recorded usage may include copied history. This inventory does not sum it into new billing or call program summarize_sales an LLM summarizer. No explicit summary tool match is not proof that no unlabelled summarizer exists.'}


def main(output):
    output.mkdir(parents=True, exist_ok=False)
    inputs = {}
    source_paths = [Path(__file__), UPSTREAM/'tool_sandbox/scenarios/multiple_user_turn_scenarios.py',
        UPSTREAM/'tool_sandbox/scenarios/base_scenarios.py',
        UPSTREAM/'tool_sandbox/common/scenario.py', UPSTREAM/'tool_sandbox/common/evaluation.py',
        UPSTREAM/'tool_sandbox/roles/base_role.py', UPSTREAM/'tool_sandbox/roles/openai_api_agent.py']
    source_hashes = {str(path.relative_to(ROOT)): sha(path) for path in source_paths}
    commit = subprocess.check_output(['git', '-C', str(UPSTREAM), 'rev-parse', 'HEAD'], text=True).strip()
    dirty = subprocess.check_output(['git', '-C', str(UPSTREAM), 'status', '--porcelain'], text=True)
    if dirty:
        raise RuntimeError('Official ToolSandbox checkout is modified')
    scenarios = scenario_inventory(inputs)
    traces = recorded_trace_inventory(inputs)
    for name, expected in {**source_hashes, **inputs}.items():
        if sha(ROOT/name) != expected:
            raise RuntimeError('Audited input changed: '+name)
    save(output/'scenarios.json', scenarios)
    save(output/'recorded-traces.json', traces)
    save(output/'provenance.json', {'sources': source_hashes, 'inputs': inputs,
        'toolsandbox_commit': commit, 'official_checkout_clean': True,
        'interpreter': sys.executable, 'python': platform.python_version()})
    summary = {'status': 'passed', 'model_calls': 0, 'new_paid_tokens': 0,
        'candidate_or_grader_runs': 0, 'original_multiple_user_turn_scenarios': scenarios['total'],
        'unused_multiple_user_turn_scenarios': scenarios['unused'],
        'initial_visibility_canaries_passed': sum(r['official_initial_visibility_canary_passed'] for r in scenarios['rows']),
        'recorded_log_count': traces['log_count_with_model_responses'],
        'recognized_response_records': traces['recognized_response_records'],
        'explicit_summary_or_memory_tool_name_counts': traces['explicit_summary_or_memory_tool_name_counts'],
        'traces_with_more_than_10_structured_tool_calls': traces['traces_with_more_than_10_structured_tool_calls'],
        'all_input_hashes_rechecked': True,
        'finding': 'No locally measured original ToolSandbox multi-user-turn trajectory proves long workflow length. Do not replace missing evidence with concatenated tasks, forced minimum turns or artificial summary calls.'}
    save(output/'summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ROOT/'runs/concord-longflow-preflight-20261026')
    main(parser.parse_args().output.resolve())
