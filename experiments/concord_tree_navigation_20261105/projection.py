"""Keep observed source identities while budgeting old observation bodies.

The adapter understands the two explicit fixture header formats. It neither
summarizes bodies nor consults answers, query relevance, or unobserved files.
Missing/ambiguous headers are errors. All navigation arms use this same index;
their original lexical rankings are unchanged. The extra directory bytes are
charged against the shared body allowance, and all messages are billed live.
"""
from __future__ import annotations

import re

from experiments.concord_demand.projection import project
from experiments.concord_tree_synthetic_20261105.screen import completion_project


def source_navigation(stock, parts):
    titles, versions, sources = {}, {}, set()
    for entries in parts.values():
        for part in entries:
            scope = part['scope']
            if scope is None or not part['text']:
                continue
            if len(scope['sources']) != 1:
                raise ValueError('Navigation requires one explicit source per observation')
            source, version = scope['sources'][0]
            if not source or not version:
                raise ValueError('Navigation requires current source and version')
            sources.add(source)
            if source in versions and versions[source] != version:
                raise ValueError('Conflicting source versions in current observations')
            versions[source] = version
            for line in part['text'].splitlines():
                title = None
                if line.startswith('Title: '):
                    title = line[len('Title: '):].strip()
                    if not title:
                        raise ValueError('Empty source title')
                else:
                    match = re.fullmatch(r'(Plan [A-Za-z]+): .+', line)
                    if match:
                        title = match.group(1)
                if title is not None:
                    if source in titles and titles[source] != title:
                        raise ValueError('Conflicting titles for observed source')
                    titles[source] = title
    if not sources or set(titles) != sources:
        raise ValueError('Every observed source needs an explicit identity header')
    index = max(i for i, m in enumerate(stock) if m['role'] == 'tool')
    old = 'Available current sources:\n' + '\n'.join(sorted(sources))
    if stock[index]['content'] != old:
        raise ValueError('Expected the explicit current source inventory as newest observation')
    new = 'Available current sources:\n' + '\n'.join(
        f'{source} | {titles[source]}' for source in sorted(sources))
    extra = len(new.encode('utf-8')) - len(old.encode('utf-8'))
    return {'titles': titles, 'versions': versions, 'inventory_index': index,
            'content': new, 'extra_bytes': extra}


def project_navigation(stock, parts, method, budget):
    if method not in ('flat', 'tree', 'flat_complete'):
        raise ValueError('Unknown navigation projection')
    if type(budget) is not int or budget < 0:
        raise ValueError('Invalid shared evidence budget')
    navigation = source_navigation(stock, parts)
    remaining = budget - navigation['extra_bytes']
    if remaining < 0:
        raise ValueError('Source identities exceed the shared evidence budget')
    if method == 'flat_complete':
        sent, stats = completion_project(stock, parts, remaining)
    else:
        sent, stats = project(stock, parts, method, remaining)
    sent[navigation['inventory_index']]['content'] = navigation['content']
    stats = {**stats, 'navigation': navigation, 'body_budget': remaining,
             'shared_budget': budget,
             'charged_bytes': stats['old_kept_bytes'] + navigation['extra_bytes']}
    if stats['charged_bytes'] > budget:
        raise AssertionError('Navigation exceeded shared allowance')
    return sent, stats
