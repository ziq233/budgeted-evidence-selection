"""Small explicit fixtures test rejection and accounting, not research outcomes."""
import copy
import unittest
from .acm_audit import audit_trace, reconstruct_trace


def fixture():
    raw = [
        {'role':'system','content':'Use available tools.'},
        {'role':'user','content':'Investigate the supplied documents.'},
        {'role':'assistant','content':'Read evidence.','tool_calls':[
            {'id':'r','function':{'name':'get_document','arguments':'{"docid":"one"}'}}]},
        {'role':'tool','tool_call_id':'r','content':'A document.'},
        {'role':'assistant','content':'Store progress.','tool_calls':[
            {'id':'s','function':{'name':'manage_context','arguments':'{}'}}]},
        {'role':'tool','tool_call_id':'s','content':'[summary_id: 1] A stored summary.'},
        {'role':'assistant','content':'Retrieve evidence.','tool_calls':[
            {'id':'q','function':{'name':'query_memory','arguments':'{"summary_id":1,"query":"Evidence?"}'}}]},
        {'role':'tool','tool_call_id':'q','content':'[query_memory: summary_id=1]\n\nA document.'},
        {'role':'assistant','content':'Done.'}]
    return {'raw_history':raw,'history':copy.deepcopy(raw[:2]+raw[4:]),
            'mem_operations':[{'tool':'manage_context','summary_id':1,'compressed_message_count':2},
                              {'tool':'query_memory','summary_id':1,'query':'Evidence?'}],
            'tool_call_counts':{'get_document':1,'manage_context':1,'query_memory':1},
            'num_turns':4,'status':'completed','min_turns':0,
            'suppressed_answer_count':0,'continue_mode':False}


class ArchiveAuditTests(unittest.TestCase):
    def test_missing_usage_stays_unknown(self):
        result=audit_trace(fixture())
        self.assertIsNone(result['complete_workflow_usage'])
        self.assertIsNone(result['reported_aggregate_usage_unverified'])
        self.assertEqual(result['memory_provider_operations_minimum'],2)

    def test_grading_labels_do_not_change_reconstructed_operations(self):
        original=fixture()
        poisoned=copy.deepcopy(original)
        poisoned.update(correct_answer='POISON',final_answer='POISON',confidence={'POISON':True})
        self.assertEqual(reconstruct_trace(original),reconstruct_trace(poisoned))

    def test_archive_range_corruption_raises(self):
        data=fixture()
        data['mem_operations'][0]['compressed_message_count']=1
        with self.assertRaisesRegex(ValueError,'boundary'):
            reconstruct_trace(data)

    def test_final_history_corruption_raises(self):
        data=fixture()
        data['history'][-1]['content']='Changed'
        with self.assertRaisesRegex(ValueError,'history differs'):
            reconstruct_trace(data)

    def test_forced_continuation_is_reported_ineligible_not_dropped(self):
        data=fixture()
        data['min_turns']=50
        result=audit_trace(data)
        self.assertFalse(result['natural_length_eligible'])
        self.assertIn('nondefault_min_turns',result['natural_length_ineligibility_reasons'])
        self.assertEqual(result['memory_provider_operations_minimum'],2)


if __name__ == '__main__':
    unittest.main()
