"""Native-loop and label-canary preflight; fixed actions, no API access."""
import argparse
import copy
import json
from pathlib import Path
import shutil

from .pilot import base, prior, BoundaryRestore, patches_for, FORMAT
from .views import ViewRegistry, HotpotViews, NativeProjection
from experiments.concord_holdout.projection import NativeProjection as FlatProjection
from qa_agent import loop
from qa_agent.llm import LLMResponse, ToolCall, TokenUsage


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    old = prior.ROOT/'runs/concord-dynamic-new-20261023/fixtures/hotpotqa-25/pristine'
    all_rows = []
    for condition in ('stable', 'restore'):
        runs = {}
        for mode in ('stock', 'flat', 'incremental', 'replay_all'):
            for canary in ('LABEL_CANARY_A', 'LABEL_CANARY_B'):
                folder = output/f'{condition}--{mode}--{canary}'
                work = folder/'workspace'; shutil.copytree(old, work)
                task = base.read(work/'task.json')
                task['answer'] = canary
                task['supporting_facts'] = {'title': [canary], 'sent_id': [321]}
                prior.save(folder/'original-task-metadata.json', task)
                (work/'task.json').write_text(json.dumps(task))
                bundle = base.load_hotpot_instance(work)
                race = BoundaryRestore(patches_for(work) if condition == 'restore' else [])
                race.apply_a_side_mutations(bundle.runtime)
                manager = None
                if mode in ('incremental', 'replay_all'):
                    manager = ViewRegistry(bundle.registry, bundle.runtime, HotpotViews(bundle.adapter), mode)
                    bundle.registry = manager
                records = []
                hook = FlatProjection(prior.OFFICIAL_PROJECT, 'flat', records.append) if mode == 'flat' else NativeProjection(manager, records.append, FORMAT)
                class Replay:
                    cursor = 0
                    def chat(self, messages, tools):
                        if canary in json.dumps([messages, tools]):
                            raise AssertionError('Evaluation label leaked into model request')
                        actions = [('grep', {'pattern': 'NOT_FOUND_CANARY_QUERY'}),
                                   ('read_file', {'path': 'corpus/original/doc_01.json'}),
                                   ('grep', {'pattern': 'a', 'path': 'corpus/original/doc_01.json'}),
                                   ('answer', {'text': 'mechanism-only'})]
                        name, args = actions[self.cursor]
                        self.cursor += 1
                        return LLMResponse(content='', tool_calls=[ToolCall(id=f'c{self.cursor}', name=name, arguments=args)],
                            finish_reason='tool_calls', usage=TokenUsage())
                provider = Replay()
                assert loop.block_context_messages is prior.OFFICIAL_PROJECT
                loop.block_context_messages = hook
                try:
                    result = base.run_instance(bundle, provider, policy='block_context', max_events=8, race_controller=race)
                finally:
                    loop.block_context_messages = prior.OFFICIAL_PROJECT
                assert result.stop_reason == 'answer' and race.applied
                sent = [r['sent_messages'] for r in records]
                runs[(mode, canary)] = sent
                prior.save(folder/'projections.json', records)
                all_rows.append({'condition': condition, 'mode': mode, 'canary': canary, 'requests_replayed': provider.cursor})
            assert runs[(mode, 'LABEL_CANARY_A')] == runs[(mode, 'LABEL_CANARY_B')]
        for canary in ('LABEL_CANARY_A', 'LABEL_CANARY_B'):
            assert runs[('incremental', canary)] == runs[('replay_all', canary)]
            if condition == 'stable':
                assert runs[('stock', canary)] == runs[('incremental', canary)]
    prior.save(output/'summary.json', {'status': 'passed', 'model_requests': 0,
        'label_canary_inputs_identical': True, 'incremental_full_replay_identical': True,
        'stable_stock_incremental_identical': True, 'rows': all_rows})
    print(json.dumps({'status': 'passed', 'replays': len(all_rows), 'model_requests': 0}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--output', type=Path, required=True)
    run(p.parse_args().output)
