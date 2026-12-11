"""Select historical JSON observations by path, checkpoint and JSON pointer.

The request is a structured contract supplied by the caller, not inferred from
natural language. Index construction observes read_file calls; it needs no task
database. Current values must be supplied by the existing revalidation boundary.
No interpretation/repair of free-text assistant claims is attempted here.
"""
from __future__ import annotations

import copy
import re

from experiments.concord_migration.transport import canonical, _strict_json
from experiments.script_resume import workflow


def pointer(value, address):
    """Strict RFC 6901 lookup. Missing values are errors, including array '-'."""
    if not isinstance(address, str) or (address and not address.startswith('/')):
        raise ValueError('invalid JSON pointer')
    if not address:
        return value
    for token in address[1:].split('/'):
        if re.search(r'~(?![01])', token):
            raise ValueError('invalid JSON pointer escape')
        key = token.replace('~1', '/').replace('~0', '~')
        if isinstance(value, dict) and key in value:
            value = value[key]
        elif isinstance(value, list) and re.fullmatch(r'0|[1-9][0-9]*', key) and int(key) < len(value):
            value = value[int(key)]
        else:
            raise ValueError('required JSON field is absent: ' + address)
    return value


def scan(history, checkpoint):
    """Validate archive and build an index of actual read_file observations."""
    body = workflow.validate(checkpoint, history)
    pending, observations, identifiers = {}, [], set()
    for position, message in enumerate(history):
        for call in message.get('tool_calls', []):
            identifier = call['id']
            if identifier in identifiers:
                raise ValueError('duplicate tool call identifier')
            identifiers.add(identifier)
            pending[identifier] = call['function']
        if message['role'] != 'tool':
            continue
        identifier = message['tool_call_id']
        if identifier not in pending or identifier not in body['bindings']:
            raise ValueError('unbound tool result')
        function = pending.pop(identifier)
        binding = body['bindings'][identifier]
        if workflow.digest(message['content']) != binding['content_sha256']:
            raise ValueError('historical content binding mismatch')
        if function['name'] != 'read_file':
            continue
        arguments = _strict_json(function['arguments'])
        if set(arguments) != {'path'} or binding['resources'] != [arguments['path']]:
            raise ValueError('read_file resource binding mismatch')
        path = arguments['path']
        if not isinstance(path, str) or not path or path.startswith('/') or any(p in {'', '.', '..'} for p in path.split('/')):
            raise ValueError('noncanonical historical path')
        observations.append({'id': identifier, 'position': position, 'path': path,
                             'content': message['content']})
    if pending:
        raise ValueError('unfinished tool calls in archive')
    return observations


def validate_contract(history, anchors, requirements):
    if not isinstance(anchors, dict) or not anchors:
        raise ValueError('explicit checkpoint positions required')
    for name, position in anchors.items():
        if (not isinstance(name, str) or not name or type(position) is not int
                or not 0 <= position < len(history) or history[position]['role'] != 'user'
                or history[position]['content'] != '[checkpoint:' + name + ']'):
            raise ValueError('checkpoint must bind an explicit archived user marker')
        if sum(m['role'] == 'user' and m['content'] == '[checkpoint:' + name + ']' for m in history) != 1:
            raise ValueError('duplicate checkpoint marker')
    if not isinstance(requirements, list):
        raise ValueError('requirements must be a list')
    seen = set()
    for item in requirements:
        if not isinstance(item, dict) or set(item) != {'path', 'at', 'pointer'}:
            raise ValueError('requirement needs exactly path, at, pointer')
        if any(not isinstance(item[k], str) for k in item):
            raise ValueError('requirement fields must be strings')
        if item['at'] not in anchors:
            raise ValueError('unknown historical checkpoint')
        key = (item['path'], item['at'], item['pointer'])
        if key in seen:
            raise ValueError('duplicate requirement')
        seen.add(key)


def selected_observations(history, checkpoint, anchors, requirements):
    validate_contract(history, anchors, requirements)
    indexed = {}
    for observation in scan(history, checkpoint):
        indexed.setdefault(observation['path'], []).append(observation)
    selected = {}
    for need in requirements:
        candidates = [r for r in indexed.get(need['path'], []) if r['position'] < anchors[need['at']]]
        if not candidates:
            raise ValueError('required historical observation missing: ' + need['path'])
        chosen = candidates[-1]
        value = pointer(_strict_json(chosen['content']), need['pointer'])
        entry = selected.setdefault(chosen['id'], {'path': chosen['path'], 'snapshots': {}})
        entry['snapshots'].setdefault(need['at'], {})[need['pointer']] = value
    return selected


def render(history, selected):
    messages = copy.deepcopy(history)
    for message in messages:
        if message['role'] == 'tool':
            identifier = message['tool_call_id']
            message['content'] = (canonical({'historical_evidence': selected[identifier]}).decode()
                                  if identifier in selected else workflow.MARKER)
    return messages


def project(history, checkpoint, anchors, requirements, max_bytes):
    """Only tool bodies change; original user/assistant messages are preserved."""
    if type(max_bytes) is not int or max_bytes <= 0:
        raise ValueError('positive byte budget required')
    selected = selected_observations(history, checkpoint, anchors, requirements)
    messages = render(history, selected)
    if len(canonical(messages)) > max_bytes:
        raise ValueError('complete historical view exceeds byte budget')
    return messages, selected


def retrieval_baseline(history, checkpoint, anchors, requirements, *, fields):
    """Strong exact task/time retrieval: independent linear scan per requirement.

    Same resource, time and field contract as indexed selection; no oracle values.
    fields=False retrieves whole observations; True is the field-aware comparator.
    Sharing the serializer ensures no advantage from a different prompt wrapper.
    """
    workflow.validate(checkpoint, history)
    validate_contract(history, anchors, requirements)
    selected, keep = {}, set()
    for need in requirements:
        calls, chosen = {}, None
        for message in history[:anchors[need['at']]]:
            for call in message.get('tool_calls', []):
                calls[call['id']] = call['function']
            if message['role'] != 'tool':
                continue
            function = calls[message['tool_call_id']]
            if (function['name'] == 'read_file'
                    and _strict_json(function['arguments']) == {'path': need['path']}):
                chosen = message
        if chosen is None:
            raise ValueError('baseline required historical observation missing')
        value = pointer(_strict_json(chosen['content']), need['pointer'])
        identifier = chosen['tool_call_id']
        keep.add(identifier)
        entry = selected.setdefault(identifier, {'path': need['path'], 'snapshots': {}})
        entry['snapshots'].setdefault(need['at'], {})[need['pointer']] = value
    if fields:
        return render(history, selected)
    messages = copy.deepcopy(history)
    for message in messages:
        if message['role'] == 'tool' and message['tool_call_id'] not in keep:
            message['content'] = workflow.MARKER
    return messages
