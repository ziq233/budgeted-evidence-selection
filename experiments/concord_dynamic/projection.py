"""Rank current evidence using completed retrieval actions, without gold labels."""
import copy
import hashlib
import json

from experiments.concord_demand import projection as flat
from experiments.concord_holdout.projection import FORMAT, formatted
from experiments.concord_migration.transport import canonical
from experiments.concord_tree_native.projection import observation_parts

OLD_EVIDENCE_BYTES = flat.OLD_EVIDENCE_BYTES
GUIDE = flat.GUIDE
CONTROL_MODES = ('stock', 'flat', 'dynamic')
RETRIEVAL_WINDOW = 2


def retrieval_state(stock, parts):
    """Only completed grep/read_file calls count; prose and answer calls do not."""
    calls, events = {}, []
    for index, message in enumerate(stock):
        if message['role'] == 'assistant':
            for call in message.get('tool_calls', []):
                function = call['function']
                if function['name'] not in ('grep', 'read_file'):
                    continue
                args = json.loads(function['arguments'])
                field = 'pattern' if function['name'] == 'grep' else 'path'
                if not isinstance(args, dict) or not isinstance(args.get(field), str):
                    raise ValueError('Malformed completed retrieval arguments')
                if call['id'] in calls:
                    raise ValueError('Repeated retrieval call id')
                calls[call['id']] = {'name': function['name'], field: args[field]}
        elif message['role'] == 'tool' and message.get('tool_call_id') in calls:
            event = {**calls.pop(message['tool_call_id']), 'message_index': index}
            events.append(event)
    recent = events[-RETRIEVAL_WINDOW:]
    pattern = next((event['pattern'] for event in reversed(recent)
                    if event['name'] == 'grep'), '')
    active_sources = {}
    for age, event in enumerate(reversed(recent)):
        if event['name'] == 'read_file':
            for block in parts.get(event['message_index'], []):
                if block['scope'] is not None:
                    for source, version in block['scope']['sources']:
                        active_sources.setdefault((source, version), age)
    return recent, pattern, active_sources


def project(stock, parts, method, budget=OLD_EVIDENCE_BYTES):
    if method in ('stock', 'flat'):
        return flat.project(stock, parts, method, budget)
    if method != 'dynamic' or type(budget) is not int or budget < 0:
        raise ValueError('Invalid dynamic projection mode or budget')
    candidates, newest = flat.candidate_blocks(stock, parts)
    questions = [message.get('content') for message in stock if message['role'] == 'user']
    if not questions or any(not isinstance(question, str) for question in questions):
        raise ValueError('Expected explicit textual user query')
    recent, pattern, sources = retrieval_state(stock, parts)
    question_scores = flat.scores_for(candidates, '\n'.join(questions))
    retrieval_scores = flat.scores_for(candidates, pattern)
    scores = [a + b for a, b in zip(question_scores, retrieval_scores)]
    access_ranks = [min((sources[(source, version)]
                        for source, version in candidate['scope']['sources']
                        if (source, version) in sources), default=RETRIEVAL_WINDOW)
                    for candidate in candidates]
    order = sorted(range(len(candidates)), key=lambda k: (
        access_ranks[k], -scores[k], -candidates[k]['position'][0], candidates[k]['position'][1]))
    kept, used = set(), 0
    for k in order:
        candidate = candidates[k]
        if used + candidate['bytes'] <= budget:
            kept.add(candidate['position'])
            used += candidate['bytes']
    omitted = {candidate['position'] for candidate in candidates} - kept
    result = copy.deepcopy(stock)
    catalogs = {}
    for index, entries in sorted(parts.items()):
        hidden = [block for j, block in enumerate(entries) if (index, j) in omitted]
        if hidden:
            names = sorted({source for block in hidden for source, _ in block['scope']['sources']})
            catalog = '[Not loaded from: ' + '; '.join(names) + ']\n'
            catalogs[index] = catalog
            result[index]['content'] = ''.join(block['text'] for j, block in enumerate(entries)
                                               if (index, j) not in omitted) + '\n' + catalog
    if omitted:
        if result[0]['role'] != 'system' or not isinstance(result[0].get('content'), str):
            raise ValueError('Expected initial system instructions')
        result[0]['content'] += GUIDE
    for index, original in enumerate(stock):
        if index not in catalogs and not (index == 0 and omitted):
            assert result[index] == original
        assert {k: v for k, v in result[index].items() if k != 'content'} == {
            k: v for k, v in original.items() if k != 'content'}
    assert used <= budget
    stats = {'method': method, 'active': bool(omitted), 'budget_old_evidence_bytes': budget,
             'newest_tool_index': newest, 'candidate_blocks': len(candidates),
             'source_branches': len({candidate['branch'] for candidate in candidates}),
             'kept_positions': sorted(kept), 'omitted_positions': sorted(omitted),
             'old_available_bytes': sum(candidate['bytes'] for candidate in candidates),
             'old_kept_bytes': used, 'catalog_bytes': sum(len(s.encode()) for s in catalogs.values()),
             'guide_bytes': len(GUIDE.encode()) if omitted else 0,
             'stock_bytes': len(canonical(stock)), 'projected_bytes': len(canonical(result)),
             'scores': scores, 'traversal_order': order, 'question_scores': question_scores,
             'retrieval_scores': retrieval_scores, 'access_ranks': access_ranks,
             'recent_retrieval_events': recent, 'retrieval_pattern': pattern,
             'active_source_versions': [[source, version, age] for (source, version), age in sorted(sources.items())]}
    return result, stats


class NativeProjection:
    def __init__(self, official, mode, record):
        if mode not in CONTROL_MODES:
            raise ValueError('Unknown dynamic experiment mode')
        self.official, self.mode, self.record = official, mode, record

    def __call__(self, messages, **kwargs):
        original = self.official(messages, **kwargs)
        stock = formatted(original)
        parts = observation_parts(stock, kwargs['runtime'], kwargs['tool_evidence'])
        sent, stats = project(stock, parts, self.mode)
        flat_messages, _ = project(stock, parts, 'flat')
        dynamic_messages, _ = project(stock, parts, 'dynamic')
        self.record({'official_messages': original, 'stock_messages': stock, 'sent_messages': sent,
                     'observation_parts': parts, 'statistics': stats,
                     'flat_dynamic_same': flat_messages == dynamic_messages, 'format_contract': FORMAT,
                     'stock_sha256': hashlib.sha256(canonical(stock)).hexdigest(),
                     'sent_sha256': hashlib.sha256(canonical(sent)).hexdigest()})
        return sent
