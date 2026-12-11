"""Guard the extra baseline against falsely cheap incomplete-query behavior."""
import unittest

from experiments.concord_view_graph.backends import MemorySnapshotBackend
from experiments.concord_view_graph.core import PartitionQuery
from .probe import SimpleCache


class CompleteQueryCacheTests(unittest.TestCase):
    def setUp(self):
        self.backend = MemorySnapshotBackend({'a/one': 'closed', 'b/two': 'closed'})
        self.cache = SimpleCache(self.backend)
        self.cache.register_query(PartitionQuery('open', 'a',
            lambda key, value: key if value == 'open' else None,
            lambda parts: '|'.join(parts.values())))
        self.cache.register_query(PartitionQuery('members', 'a',
            lambda key, _value: key, lambda parts: '|'.join(parts.values()), True))

    def test_previously_nonmatching_member_can_become_match(self):
        self.backend.records['a/one'] = 'open'
        self.cache.refresh()
        self.assertEqual(self.cache.result('open'), 'a/one')
        self.assertEqual(self.cache.result('members'), 'a/one')
        self.assertEqual(self.cache.counters['complete_query_evaluations'], 3)

    def test_insert_delete_and_empty_membership(self):
        self.backend.records['a/new'] = 'open'
        self.cache.refresh()
        self.assertEqual(self.cache.result('open'), 'a/new')
        self.assertEqual(self.cache.result('members'), 'a/new|a/one')
        del self.backend.records['a/new']
        del self.backend.records['a/one']
        self.cache.refresh()
        self.assertEqual(self.cache.result('open'), '')
        self.assertEqual(self.cache.result('members'), '')

    def test_disjoint_scope_and_no_change_reuse(self):
        self.backend.records['b/two'] = 'open'
        self.cache.refresh()
        self.cache.refresh()
        self.assertEqual(self.cache.result('open'), '')
        self.assertEqual(self.cache.counters['complete_query_evaluations'], 2)


if __name__ == '__main__':
    unittest.main()
