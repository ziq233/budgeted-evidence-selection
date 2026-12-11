"""Wire and oracle isolation checks; no actual network calls."""
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock,patch

from agentip.config import Config
from experiments.concord_migration.transport import Budget,canonical
from .wire import parse,validate,request
from .diagnostic import SHORT,STRUCTURED,evidence,score,PREVIOUS,read


def response(content,finish='stop',**extra):
    return {'choices':[{'finish_reason':finish,'message':{'role':'assistant','content':content,**extra}}],
            'usage':{'prompt_tokens':20,'completion_tokens':4,'total_tokens':24,'prompt_tokens_details':{'cached_tokens':0}}}


class ContractTests(unittest.TestCase):
    def test_short_schema_accepts_exact_json(self):
        self.assertEqual(parse(response('{"value":"total_allocation=107"}'),SHORT),{'value':'total_allocation=107'})

    def test_no_text_fence_or_duplicate_repair(self):
        for content in ('Answer: 107','```json\n{"value":"107"}\n```','{"value":"107","value":"99"}'):
            with self.subTest(content=content),self.assertRaises(ValueError):parse(response(content),SHORT)

    def test_truncation_and_tool_calls_are_errors(self):
        for finish in ('length','tool_calls','content_filter',None):
            with self.subTest(finish=finish),self.assertRaises(ValueError):parse(response('{"value":"107"}',finish),SHORT)
        with self.assertRaises(ValueError):parse(response('{"value":"107"}',tool_calls=[{}]),SHORT)

    def test_schema_rejects_extra_missing_wrong_types(self):
        for value in ({},{'value':3},{'value':'x','extra':1},{'value':''}):
            with self.subTest(value=value),self.assertRaises(ValueError):validate(value,SHORT)
        with self.assertRaises(ValueError):validate(True,{'type':'integer'})

    def test_structured_fields_and_arithmetic_score_separate(self):
        c=next(c for c in read(PREVIOUS/'fixtures.json') if c['budget']==2400)
        items=[{'item':i,'source':v['source'],'observed_load':v['observed_load'],'threshold':v['public_threshold'],
                'high_band':v['observed_load']>=v['public_threshold'],'selected_mode':v['selected_mode'],'selected_value':v['selected_value']}
               for i,v in enumerate(c['evaluator']['conditions'],1)]
        value={'items':items,'value':c['evaluator']['answer']};validate(value,STRUCTURED)
        self.assertTrue(score(value,c)['all_fields_correct']);self.assertTrue(score(value,c)['sum_consistent'])
        value['value']='total_allocation=999'
        self.assertTrue(score(value,c)['all_fields_correct']);self.assertFalse(score(value,c)['correct']);self.assertFalse(score(value,c)['sum_consistent'])

    def test_oracle_evidence_does_not_encode_gold_decisions_or_query_order(self):
        cases=[c for c in read(PREVIOUS/'fixtures.json') if c['budget']==2400]
        for c in cases:
            other=copy.deepcopy(c);other['evaluator']['conditions'].reverse();other['evaluator']['answer']='not transmitted'
            other['evaluator']['query_target_sources'].reverse()
            self.assertEqual(evidence(c),evidence(other))
            self.assertEqual(sum('Title:' in block['text'] and block['text'].strip() in evidence(c) for block in c['blocks']),3)
        for c in cases:
            mate=next(x for x in cases if x['seed']==c['seed'] and x['factors']['domain']==c['factors']['domain'] and x['factors']['reference']!=c['factors']['reference'])
            self.assertEqual(evidence(c),evidence(mate))

    def test_exact_wire_and_billing_before_parse_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder);cfg=Config('fake-test-secret','https://example.invalid/v1','test',False,3,4,1,[])
            protocol={'model':cfg.model,'base_url':cfg.base_url};budget=Budget(p,100000,2)
            opener=Mock();opener.open.return_value=io.BytesIO(canonical(response('ordinary tool text')))
            with patch('experiments.concord_tree_binding_20261105.wire.build_opener',return_value=opener):
                with self.assertRaises(RuntimeError):request(cfg,protocol,p/'trial',budget,[{'role':'user','content':'test'}],SHORT,False,lambda:None)
                self.assertEqual(budget.used,24);self.assertTrue(budget.failed)
                with self.assertRaisesRegex(RuntimeError,'no retries'):request(cfg,protocol,p/'trial2',budget,[],SHORT,False,lambda:None)
            self.assertEqual(opener.open.call_count,1)
            payload=json.loads(opener.open.call_args.args[0].data)
            self.assertEqual(payload['response_format']['json_schema']['strict'],True)
            self.assertFalse(payload['enable_thinking']);self.assertNotIn('tools',payload);self.assertNotIn('max_tokens',payload)
            for f in p.rglob('*.json*'):self.assertNotIn(cfg.api_key,f.read_text())


if __name__=='__main__':unittest.main()
