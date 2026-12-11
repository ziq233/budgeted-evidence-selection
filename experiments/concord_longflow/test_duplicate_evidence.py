import copy
import unittest
from .test_acm_audit import fixture
from .duplicate_evidence_audit import analyze


class DuplicateVisibilityTests(unittest.TestCase):
    def repeated_fixture(self, archived):
        data=fixture()
        extra=copy.deepcopy(data['raw_history'][2:4])
        extra[0]['tool_calls'][0]['id']='repeat'
        extra[1]['tool_call_id']='repeat'
        insertion=6 if archived else 4
        data['raw_history'][insertion:insertion]=extra
        if not archived:
            data['mem_operations'][0]['compressed_message_count']=4
        boundary=4 if archived else 6
        data['history']=copy.deepcopy(data['raw_history'][:2]+data['raw_history'][boundary:])
        data['tool_call_counts']['get_document']=2
        return data

    def test_archived_original_does_not_count_as_visible_duplicate(self):
        result=analyze(self.repeated_fixture(True))
        self.assertEqual(result['cumulative_over_decisions']['redundant_body_bytes'],0)
        self.assertEqual(result['repeat_counts'][0]['classification'],'all_earlier_full_bodies_archived')

    def test_live_original_counts_before_archive_then_disappears(self):
        result=analyze(self.repeated_fixture(False))
        self.assertEqual(result['repeat_counts'][0]['classification'],'earlier_full_body_visible')
        self.assertGreater(result['cumulative_over_decisions']['redundant_body_bytes'],0)
        self.assertEqual(result['decisions'][-1]['redundant_body_bytes'],0)


if __name__ == '__main__':
    unittest.main()
