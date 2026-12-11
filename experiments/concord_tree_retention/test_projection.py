import copy
import unittest
from .projection import TreePolicy, MODES, MIN_NET_BYTES
from experiments.concord_demand.projection import project as original


def fixture(blocks):
    stock=[{'role':'system','content':'Use tools.'},{'role':'user','content':'find alpha'}]
    parts={}
    for number,(source,text,name) in enumerate(blocks):
        cid='call-'+str(number)
        stock.append({'role':'assistant','tool_calls':[{'id':cid,'type':'function',
            'function':{'name':name,'arguments':'{"path":"'+source+'"}'}}]})
        i=len(stock)
        stock.append({'role':'tool','tool_call_id':cid,'content':text})
        parts[i]=[{'text':text,'scope':{'transform':'verbatim','sources':[[source,'v1']]},'block_id':str(number)}]
    return stock,parts


class Tests(unittest.TestCase):
    def test_original_three_arms_exact(self):
        stock,parts=fixture([('a','alpha '*200,'grep'),('b','other '*400,'grep'),('c','latest','grep')])
        for mode in ('stock','flat','tree'):
            self.assertEqual(TreePolicy(mode).step(stock,parts),original(stock,parts,mode))

    def test_small_cut_is_not_activated(self):
        stock,parts=fixture([('a','alpha '*390,'grep'),('b','small '*30,'grep'),('c','latest','grep')])
        self.assertTrue(original(stock,parts,'tree')[1]['active'])
        sent,stats=TreePolicy('tree_gate').step(stock,parts)
        self.assertEqual(sent,stock);self.assertTrue(stats['gate_deferred'])
        self.assertLess(stats['proposed_net_bytes'],MIN_NET_BYTES)

    def test_large_cut_matches_original_tree(self):
        stock,parts=fixture([('a','alpha '*390,'grep'),('b','other '*400,'grep'),('c','latest','grep')])
        sent,stats=TreePolicy('tree_gate').step(stock,parts)
        self.assertTrue(stats['active']);self.assertEqual(sent,original(stock,parts,'tree')[0])

    def test_explicit_revisit_preserved_with_overflow(self):
        blocks=[('a','alpha '*390,'grep'),('b','other '*600,'grep'),('c','latest','grep')]
        policy=TreePolicy('tree_retain');stock,parts=fixture(blocks)
        _,first=policy.step(stock,parts);self.assertIn('b',first['previously_hidden_sources'])
        stock,parts=fixture(blocks+[('b','reopened '*400,'read_file')])
        _,read=policy.step(stock,parts);self.assertEqual(read['newly_retained_sources'],['b'])
        stock,parts=fixture(blocks+[('b','reopened '*400,'read_file'),('d','new','grep')])
        sent,stats=policy.step(stock,parts)
        self.assertGreater(stats['protected_budget_excess'],0)
        for i,entries in parts.items():
            if entries[0]['scope']['sources'][0][0]=='b':self.assertIn(entries[0]['text'],sent[i]['content'])

    def test_unrequested_search_hit_does_not_pin(self):
        blocks=[('a','alpha '*390,'grep'),('b','other '*600,'grep'),('c','latest','grep')]
        policy=TreePolicy('tree_retain');policy.step(*fixture(blocks))
        _,stats=policy.step(*fixture(blocks+[('b','new hit','grep')]))
        self.assertEqual(stats['retained_sources'],[])

    def test_read_without_prior_hiding_does_not_pin(self):
        policy=TreePolicy('tree_retain')
        _,stats=policy.step(*fixture([('a','small','grep'),('a','read','read_file')]))
        self.assertEqual(stats['retained_sources'],[])

    def test_pending_calls_do_not_pin(self):
        stock,parts=fixture([('a','alpha '*390,'grep'),('b','other '*600,'grep'),('c','latest','grep')])
        policy=TreePolicy('tree_retain');policy.step(stock,parts)
        stock.append({'role':'assistant','tool_calls':[{'id':'pending','function':{'name':'read_file','arguments':'{"path":"b"}'}}]})
        _,stats=policy.step(stock,parts);self.assertEqual(stats['retained_sources'],[])

    def test_pins_follow_current_versions_only(self):
        stock,parts=fixture([('a','alpha '*390,'grep'),('b','other '*600,'grep'),('c','latest','grep')])
        policy=TreePolicy('tree_retain');policy.step(stock,parts)
        policy.retained_sources.add('b')
        parts[5][0]['scope']['sources'][0][1]='v2'
        sent,stats=policy.step(stock,parts)
        self.assertIn(parts[5][0]['text'],sent[5]['content'])
        self.assertEqual(parts[5][0]['scope']['sources'][0][1],'v2')

    def test_metadata_cannot_change_inputs(self):
        stock,parts=fixture([('a','alpha '*390,'grep'),('b','other '*400,'grep'),('c','latest','grep')])
        alternate=copy.deepcopy(parts)
        for entries in alternate.values():entries[0]['answer']='CANARY'
        self.assertEqual(TreePolicy('tree_retain').step(stock,parts),TreePolicy('tree_retain').step(stock,alternate))

    def test_mismatched_evidence_raises(self):
        stock,parts=fixture([('a','text','grep')]);parts[3][0]['text']='different'
        for mode in MODES:
            with self.assertRaises(ValueError):TreePolicy(mode).step(stock,parts)


if __name__=='__main__':unittest.main()
