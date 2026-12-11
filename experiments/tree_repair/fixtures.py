from experiments.context_recovery_choice.fixtures import build as previous_fixtures, ROOT, replace_one


def workflow(sources, target_instruction, other_instruction):
    names = list(sources)
    specs = [{'id': f'note_{i}', 'inputs': [name],
              'instruction': 'Summarize the concrete facts, quantities, requirements and conditions in this source faithfully in at most 90 words. Preserve explicit numbers and names.'}
             for i, name in enumerate(names)]
    specs += [{'id': 'decision_target', 'inputs': ['note_0', 'note_1'], 'instruction': target_instruction},
              {'id': 'decision_other', 'inputs': [f'note_{i}' for i in range(2, len(names))], 'instruction': other_instruction}]
    return specs


def build():
    old = {
        'shipping_policy.txt': 'Domestic standard shipping is free when the merchandise subtotal is at least 100 yuan.\nBelow that threshold, shipping costs 8 yuan.\nNo membership exceptions apply.\n',
        'order.txt': 'Order A contains merchandise totaling 60 yuan. It uses domestic standard shipping. No coupon or membership discount applies.\n',
        'returns_policy.txt': 'Unopened items may be returned within 30 days.\nOpened food items cannot be returned.\n',
        'return_request.txt': 'Return request B concerns an unopened item delivered 10 days ago.\n',
    }
    new = dict(old)
    new['shipping_policy.txt'] = replace_one(old['shipping_policy.txt'], 'at least 100 yuan', 'at least 50 yuan')
    new['returns_policy.txt'] = replace_one(old['returns_policy.txt'], 'within 30 days', 'within 7 days')
    shipping = {'id': 'shipping', 'provenance': 'Synthetic controlled policy workflow; no private orders.',
        'before': old, 'after': new,
        'question': 'Under the CURRENT policy, does Order A qualify for free shipping? Answer YES or NO only.',
        'allowed': ['YES', 'NO'], 'expected': 'YES', 'target': 'decision_target',
        'specs': workflow(old, 'Assess whether Order A qualifies for free shipping. Give the threshold, subtotal and conclusion in at most 80 words.',
                         'Assess whether return request B meets the time window and product-condition rule. Use at most 80 words.')}

    previous = {x['id']: x for x in previous_fixtures()}
    config = previous['configuration']
    old = {'runtime-project.toml': config['before']['concord/pyproject.toml'],
           'deployment.txt': 'The proposed deployment uses Python 3.11. No alternative Python runtime is installed.\n',
           'acm-default.yaml': config['before']['acm/default.yaml'],
           'bench-project.toml': config['before']['concord/bench/pyproject.toml']}
    new = dict(old)
    new['runtime-project.toml'] = config['after']['concord/pyproject.toml']
    new['acm-default.yaml'] = config['after']['acm/default.yaml']
    runtime = {'id': 'runtime', 'provenance': 'Public Concord/ACM files with explicit synthetic substitutions and deployment proposal.',
        'before': old, 'after': new, 'target': 'decision_target',
        'question': 'Does the proposed Python 3.11 deployment satisfy the CURRENT runtime-project.toml Python requirement? Answer YES or NO only.',
        'allowed': ['YES', 'NO'], 'expected': 'NO',
        'specs': workflow(old, 'Determine whether the proposed deployment satisfies the main runtime project Python requirement. State the requirement and conclusion in at most 80 words.',
                         'Summarize the retrieval k, maximum iterations, and bench Python requirement in at most 80 words.')}

    qa = previous['multi_document_qa']
    old = {key: qa['before'][key] for key in ['doc_06.txt', 'doc_09.txt', 'doc_01.txt', 'doc_02.txt']}
    new = {key: qa['after'][key] for key in old}
    title = new['doc_01.txt'].splitlines()[0]
    new['doc_01.txt'] = replace_one(new['doc_01.txt'], title + '\n', title + ' (archive reviewed)\n')
    music = {'id': 'music', 'provenance': 'Four public HotpotQA documents from prior fixture; two target entities plus two distractors; explicit unrelated archive-note edit.',
        'before': old, 'after': new, 'target': 'decision_target',
        'question': 'According to the CURRENT documents and their stated timeframe, who released more solo albums, Nick Carter or Brady Seals? Answer Nick Carter or Brady Seals only.',
        'allowed': ['Nick Carter', 'Brady Seals'], 'expected': 'Brady Seals',
        'specs': workflow(old, 'Compare Nick Carter and Brady Seals solo album totals within the documents timeframe. Preserve the counts and state who released more in at most 90 words.',
                         'Produce a compact reference note combining these other music documents in at most 90 words.')}
    return [shipping, runtime, music]
