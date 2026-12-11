import unittest
from .projection import public_components,project


def c(text,index,source='x',version='1'):
    return {'text':text,'position':(index,0),'branch':source+'/'+version,
            'scope':{'sources':[(source,version)]}}


class PublicRelationsTests(unittest.TestCase):
    def test_generic_rule_and_values_form_one_atomic_component(self):
        clauses=[c('When volume reaches 18, use reserve allocation; below that use regular allocation.',0),
                 c('Regular allocation provides 7 units; reserve allocation provides 12 units.',1),
                 c('A reviewer checks the record within 4 days.',2)]
        groups,edges=public_components(clauses)
        self.assertEqual(groups,[[0,1],[2]]);self.assertEqual(len(edges),1)
        self.assertIn('allocation',edges[0]['shared_words'])

    def test_source_and_version_are_hard_boundaries(self):
        scope='At least 8 orders require extended service; smaller orders receive routine service.'
        fact='Routine service uses 3 units; extended service uses 6 units.'
        for source,version in [('other','1'),('x','2')]:
            groups,edges=public_components([c(scope,0),c(fact,1,source,version)])
            self.assertEqual(edges,[]);self.assertEqual(groups,[[0],[1]])

    def test_metadata_numbers_and_titles_do_not_create_edges(self):
        groups,edges=public_components([c('Source: corpus/record_123456.txt\nTitle: Above threshold 8\nAliases: Reserve regular\nGeneral notes.',0),
                                       c('Reserve regular values 3 and 6.',1)])
        self.assertEqual(edges,[])

    def test_unrelated_numbers_and_single_shared_word_do_not_bind(self):
        clauses=[c('If units exceed 8 use the emergency allowance.',0),c('The allowance is reviewed every 3 days with 2 reviewers.',1)]
        self.assertEqual(public_components(clauses)[1],[])

    def test_connected_component_keeps_all_detected_dependencies(self):
        clauses=[c('When volume reaches 10 use expanded service; otherwise routine service.',0),
                 c('Routine service allows 4 jobs and expanded service allows 8 jobs.',1),
                 c('Routine service costs 6 units and expanded service costs 9 units.',2)]
        groups,edges=public_components(clauses)
        self.assertEqual(groups,[[0,1,2]]);self.assertEqual(len(edges),2)

    def test_bundle_is_atomic_under_budget_and_graph_is_query_independent(self):
        from .diagnostic import PREVIOUS,read
        c=next(c for c in read(PREVIOUS/'prepared.json') if c['budget']==2400)
        parts={int(k):v for k,v in c['observation_parts'].items()}
        records=[]
        for mode in ('flat_bundle_nav','tree_bundle_nav'):
            _,stats=project(c['modes']['stock']['messages'],parts,mode,2400)
            kept={tuple(p) for p in stats['kept_positions']}
            for group in stats['components']:
                positions={tuple(p) for p in group}
                self.assertTrue(positions<=kept or not positions&kept)
            self.assertLessEqual(stats['charged_bytes'],2400)
            records.append(stats['dependency_edges'])
        self.assertEqual(records[0],records[1])

    def test_action_contract_does_not_accept_partial_answer_or_fake_read(self):
        from .benchmark import decode
        self.assertEqual(decode({'action':'read_source','path':'x','items':[],'value':None},{'x':'public'}),'read_source')
        for value in ({'action':'read_source','path':'missing','items':[],'value':None},
                      {'action':'read_source','path':'x','items':[],'value':'answer'},
                      {'action':'answer','path':None,'items':[],'value':'answer'}):
            with self.assertRaises(ValueError):decode(value,{'x':'public'})


if __name__=='__main__':unittest.main()
