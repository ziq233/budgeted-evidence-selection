"""Native-tool correctness probes; no model or configuration access."""
import argparse
import json
from pathlib import Path
import shutil

from .views import HotpotViews, ViewRegistry, prior
from .test_views import fixture, put


CASES = [
    ('unchanged', 'grep', {'pattern': 'amber'}, None),
    ('existing_hit_rewritten', 'grep', {'pattern': 'amber'}, ('a', ['1. Amber is now archived.'])),
    ('new_hit_in_previous_nonhit', 'grep', {'pattern': 'amber'}, ('b', ['1. Birch now carries amber.'])),
    ('negative_to_positive', 'grep', {'pattern': 'violet'}, ('b', ['1. Birch now carries violet.'])),
    ('positive_to_negative', 'grep', {'pattern': 'amber'}, ('a', ['1. Alder carries jade.'])),
    ('scoped_unrelated_write', 'grep', {'pattern': 'amber', 'path': 'corpus/original/a.json'}, ('b', ['1. Birch carries amber.'])),
    ('glob_content_only', 'glob', {'pattern': '*.json'}, ('b', ['1. New content.'])),
    ('glob_new_member', 'glob', {'pattern': '*.json'}, ('c', ['1. New document.'])),
    ('empty_glob_new_member', 'glob', {'pattern': 'new*.json'}, ('new1', ['1. Created.'])),
    ('range_shift', 'read_file', {'path': 'corpus/original/a.json', 'start_line': 2, 'end_line': 2}, ('a', ['1. Inserted.', '2. Alder carries amber.', '3. Capacity is 12.'])),
    ('broad_read_rewrite', 'read_file', {'path': 'corpus/original/a.json'}, ('a', ['1. Entire replacement document.'])),
]


def run(output):
    prior.base.verify_upstream()
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for case, tool, args, mutation in CASES:
        contents = {}
        for mode in ('stock', 'replay_all', 'incremental'):
            root = output/case/mode
            adapter, runtime, native = fixture(root,
                {'a': ['1. Alder carries amber.', '2. Capacity is 12.'], 'b': ['1. Birch carries cobalt.']})
            backend = HotpotViews(adapter)
            manager = ViewRegistry(native, runtime, backend, mode) if mode != 'stock' else None
            registry = manager or native
            result = registry.execute(tool, args)
            document = runtime.new_document()
            for block in result.all_blocks():
                document.add_block(block)
            messages = [{'role': 'tool', 'tool_call_id': 'probe', 'name': tool, 'content': result.text}]
            evidence = {'probe': tuple(b.id for b in result.all_blocks())}
            initial = prior.OFFICIAL_PROJECT(messages, runtime=runtime, document=document, tool_evidence=evidence)
            if mutation:
                put(root, mutation[0], mutation[1], runtime)
            if manager:
                manager.refresh()
            sent = prior.OFFICIAL_PROJECT(messages, runtime=runtime, document=document, tool_evidence=evidence)
            fresh = HotpotViews(adapter).evaluate(tool, args)
            content = sent[0]['content']
            status = 'current' if content == fresh else 'omitted' if not content else 'outdated_or_incomplete'
            contents[mode] = (initial, sent)
            rows.append({'case': case, 'mode': mode, 'status': status,
                         'fresh_tool_text': fresh, 'sent_messages': sent,
                         'replayed_queries': sum(r['replayed'] for r in manager.refreshes) if manager else 0})
        assert contents['stock'][0] == contents['incremental'][0] == contents['replay_all'][0]
        assert contents['incremental'][1] == contents['replay_all'][1]
    summary = {mode: {s: sum(r['mode'] == mode and r['status'] == s for r in rows)
                      for s in ('current', 'omitted', 'outdated_or_incomplete')}
               for mode in ('stock', 'replay_all', 'incremental')}
    prior.save(output/'results.json', rows)
    prior.save(output/'summary.json', {'cases': len(CASES), 'arms': summary, 'model_requests': 0,
        'initial_prompts_identical': True, 'incremental_replay_all_prompts_identical': True,
        'interpretation': 'Constructed query-view tests, not answer accuracy or measured token savings. Stock omission is a supported safe outcome, not stale reuse.'})
    print(json.dumps(summary))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--output', required=True, type=Path)
    run(p.parse_args().output)
