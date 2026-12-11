import copy
import unittest
from types import SimpleNamespace

from experiments.concord_demand.test_projection import fixture
from experiments.concord_demand import projection as old
from .projection import FORMAT, NativeProjection, formatted, project


class HoldoutProjectionTests(unittest.TestCase):
    def test_same_format_in_all_primary_arms_and_old_algorithms_exact(self):
        stock,parts=fixture(); source=copy.deepcopy(stock); common=formatted(stock)
        for mode in ('stock','flat','tree'):
            actual,stats=project(common,parts,mode,650)
            expected,expected_stats=old.project(common,parts,mode,650)
            self.assertEqual(actual,expected);self.assertEqual(stats,expected_stats)
            self.assertEqual(actual[0]['content'].count(FORMAT),1)
        self.assertEqual(stock,source)

    def test_contract_is_constant_and_not_an_answer_template(self):
        first,_=fixture();second=copy.deepcopy(first)
        second[1]['content']='A completely different question with different requested items.'
        self.assertEqual(formatted(first)[0],formatted(second)[0])
        self.assertNotIn('{',FORMAT);self.assertNotIn('Thomas',FORMAT)
        with self.assertRaises(ValueError): formatted(formatted(first))

    def test_recency_does_not_consume_question_relevance(self):
        stock,parts=fixture()
        first=project(formatted(stock),parts,'recent',650)[1]
        stock[1]['content']='beta unrelated'
        second=project(formatted(stock),parts,'recent',650)[1]
        self.assertEqual(first['kept_positions'],second['kept_positions'])

    def test_recent_budget_and_latest_preservation(self):
        stock,parts=fixture();common=formatted(stock)
        sent,stats=project(common,parts,'recent',650)
        self.assertEqual(sent[4],stock[4]);self.assertLessEqual(stats['old_kept_bytes'],650)

    def test_changed_old_block_is_pinned_and_budget_excess_visible(self):
        stock,parts=fixture();common=formatted(stock)
        sent,stats=project(common,parts,'tree_protect',1,changed=['block-b'])
        self.assertIn(parts[2][1]['text'],sent[2]['content'])
        self.assertEqual(stats['protected_positions'],[(2,1)])
        self.assertGreater(stats['protected_budget_excess'],0)
        self.assertEqual(sent[4],stock[4])

    def test_unseen_and_unchanged_blocks_are_not_pinned(self):
        stock,parts=fixture();common=formatted(stock)
        sent,stats=project(common,parts,'tree_protect',650)
        expected,_=project(common,parts,'tree',650)
        self.assertEqual(sent,expected);self.assertEqual(stats['protected_positions'],[])

    def test_version_change_detection_protects_exactly_next_request(self):
        def block(name,text,source):
            return SimpleNamespace(content=text,transform_type='verbatim',
                source_set=(SimpleNamespace(object_id=source,version='v1'),),
                is_mutable_block=lambda:True,is_valid=lambda:True)
        blocks={'old':block('old','long evidence '*300,'doc-a'),
                'new':block('new','Latest observed evidence.','doc-b')}
        runtime=SimpleNamespace(get_block=lambda k:blocks[k])
        def official(messages,**kwargs):
            result=copy.deepcopy(messages)
            for m in result:
                if m.get('role')=='tool':m['content']=blocks[m['tool_call_id']].content
            return result
        messages=[{'role':'system','content':'Rules'},{'role':'user','content':'a question'},
            {'role':'tool','tool_call_id':'old','content':''},
            {'role':'tool','tool_call_id':'new','content':''}]
        records=[];hook=NativeProjection(official,'tree_protect',records.append)
        kwargs={'runtime':runtime,'tool_evidence':{'old':('old',),'new':('new',)},'document':None}
        hook(messages,**kwargs)
        self.assertEqual(records[-1]['statistics']['protected_positions'],[])
        blocks['old'].source_set[0].version='v2'
        hook(messages,**kwargs)
        self.assertEqual(records[-1]['changed_block_ids'],['old'])
        self.assertEqual(records[-1]['statistics']['protected_positions'],[(2,0)])
        hook(messages,**kwargs)
        self.assertEqual(records[-1]['changed_block_ids'],[])
        self.assertEqual(records[-1]['statistics']['protected_positions'],[])


if __name__=='__main__': unittest.main()
