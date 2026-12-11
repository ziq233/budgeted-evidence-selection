"""Independent no-model tests of historical/current observation contracts."""
import unittest

from .core import (ChangedObservation, CurrentStateUnavailable, DeletedObservation,
                   ObservationMismatch, TemporalContext, UnknownObservation)
from experiments.concord_view_graph.core import PartitionQuery, Snapshot


class Backend:
    def __init__(self, records=None):
        self.records = dict(records or {})
        self.revision = 1
        self.calls = 0
        self.failure = None

    def snapshot(self):
        self.calls += 1
        if self.failure:
            raise self.failure
        return Snapshot(self.revision, self.records)

    def replace(self, records):
        self.records = dict(records)
        self.revision += 1


def query(name='search', prefix='docs', include_keys=True):
    def reduce(parts):
        return '\n'.join(f'{key}={value}' if include_keys else value for key, value in parts.items())
    return PartitionQuery(name, prefix, lambda key, value: value if 'match' in value else None, reduce)


class TemporalContractTest(unittest.TestCase):
    def resource(self, content='old'):
        backend = Backend({'docs/a': content})
        context = TemporalContext(backend)
        context.register_resource('resource', 'docs/a')
        return backend, context

    def test_history_remains_old_and_current_returns_new(self):
        backend, context = self.resource()
        old = context.observe('event', 'resource', expected_content='old')
        backend.replace({'docs/a': 'new'})
        pair = context.pair('event')
        self.assertEqual(pair.historical, old)
        self.assertEqual(pair.current.content, 'new')
        self.assertTrue(pair.changed)
        self.assertEqual(context.historical('event').content, 'old')

    def test_changed_history_cannot_validate_as_current(self):
        backend, context = self.resource()
        context.observe('event', 'resource')
        backend.replace({'docs/a': 'new'})
        with self.assertRaises(ChangedObservation) as caught:
            context.validate_for_current('event')
        self.assertEqual(caught.exception.historical.content, 'old')
        self.assertEqual(caught.exception.current.content, 'new')

    def test_unrelated_change_advances_checkpoint_not_result_revision(self):
        backend, context = self.resource()
        event = context.observe('event', 'resource')
        backend.replace({'docs/a': 'old', 'unrelated': 'new'})
        current = context.validate_for_current('event')
        self.assertGreater(current.source_checkpoint, event.source_checkpoint)
        self.assertEqual(current.result_revision, event.result_revision)

    def test_changed_then_restored_value_can_again_satisfy_current(self):
        backend, context = self.resource()
        event = context.observe('event', 'resource')
        backend.replace({'docs/a': 'new'})
        context.current('resource')
        backend.replace({'docs/a': 'old'})
        current = context.validate_for_current('event')
        self.assertEqual(current.content, 'old')
        self.assertGreater(current.result_revision, event.result_revision)
        self.assertEqual(context.historical('event'), event)

    def test_required_resource_deletion_is_distinct_from_empty(self):
        backend, context = self.resource('')
        context.observe('event', 'resource', expected_content='')
        backend.replace({})
        with self.assertRaises(DeletedObservation) as caught:
            context.current('resource')
        self.assertEqual(caught.exception.missing_keys, ('docs/a',))
        self.assertEqual(context.historical('event').content, '')
        backend.replace({'docs/a': ''})
        self.assertEqual(context.validate_for_current('event').content, '')

    def test_negative_query_new_matches_and_return_to_empty(self):
        backend = Backend()
        context = TemporalContext(backend)
        context.register_view(query())
        event = context.observe('empty', 'search')
        self.assertEqual(event.content, '')
        backend.replace({'docs/a': 'match new'})
        self.assertEqual(context.current('search').content, 'docs/a=match new')
        self.assertEqual(context.historical('empty').content, '')
        backend.replace({})
        self.assertEqual(context.validate_for_current('empty').content, '')

    def test_nonmatching_member_can_enter_query(self):
        backend = Backend({'docs/a': 'match one', 'docs/b': 'ordinary'})
        context = TemporalContext(backend)
        context.register_view(query())
        context.observe('event', 'search')
        backend.replace({'docs/a': 'match one', 'docs/b': 'match two'})
        self.assertEqual(context.current('search').content, 'docs/a=match one\ndocs/b=match two')

    def test_membership_swap_with_equal_reduced_output_does_not_change_result(self):
        backend = Backend({'docs/a': 'match value'})
        context = TemporalContext(backend)
        context.register_view(query(include_keys=False))
        event = context.observe('event', 'search')
        backend.replace({'docs/b': 'match value'})
        current = context.validate_for_current('event')
        self.assertEqual(current.content, event.content)
        self.assertEqual(current.result_revision, event.result_revision)
        self.assertNotEqual(current.snapshot.records, event.snapshot.records)

    def test_scope_boundary_excludes_similar_prefix(self):
        backend = Backend({'docs/a': 'match', 'docs2/a': 'match outside'})
        context = TemporalContext(backend)
        context.register_view(query())
        self.assertEqual(context.current('search').content, 'docs/a=match')

    def test_expected_output_mismatch_does_not_create_history(self):
        backend, context = self.resource()
        with self.assertRaises(ObservationMismatch):
            context.observe('event', 'resource', expected_content='incorrect')
        with self.assertRaises(UnknownObservation):
            context.historical('event')
        self.assertEqual(context.observe('event', 'resource').content, 'old')

    def test_external_capture_does_not_acquire_another_snapshot(self):
        backend, context = self.resource()
        snapshot = Snapshot(3, {'docs/a': 'captured'})
        before = backend.calls
        event = context.observe_from_snapshot('external', 'resource', snapshot, expected_content='captured')
        self.assertEqual(backend.calls, before)
        self.assertIsNone(event.result_revision)
        self.assertEqual(event.snapshot, snapshot)
        self.assertEqual(context.historical('external').content, 'captured')
        self.assertEqual(backend.calls, before)

    def test_older_external_snapshot_is_explicit_history_not_current(self):
        backend, context = self.resource()
        backend.replace({'docs/a': 'latest'})
        context.current('resource')
        before = backend.calls
        old = context.observe_from_snapshot('old', 'resource', Snapshot(0, {'docs/a': 'earlier'}))
        self.assertEqual(old.content, 'earlier')
        self.assertEqual(backend.calls, before)
        self.assertEqual(context.current('resource').content, 'latest')

    def test_current_snapshot_older_than_external_capture_is_rejected(self):
        backend, context = self.resource()
        event = context.observe_from_snapshot('future', 'resource', Snapshot(4, {'docs/a': 'later'}))
        with self.assertRaises(CurrentStateUnavailable) as caught:
            context.current('resource')
        self.assertIsInstance(caught.exception.__cause__, ObservationMismatch)
        self.assertEqual(context.historical('future'), event)

    def test_same_revision_cannot_represent_different_external_snapshot(self):
        backend, context = self.resource()
        with self.assertRaises(ObservationMismatch):
            context.observe_from_snapshot('conflict', 'resource', Snapshot(1, {'docs/a': 'different'}))
        self.assertEqual(context.events, {})
        self.assertEqual(context.observe_from_snapshot('ok', 'resource', Snapshot(1, {'docs/a': 'old'})).content, 'old')

    def test_external_output_mismatch_does_not_publish_event(self):
        backend, context = self.resource()
        with self.assertRaises(ObservationMismatch):
            context.observe_from_snapshot('event', 'resource', Snapshot(2, {'docs/a': 'new'}), 'old')
        self.assertEqual(context.events, {})

    def test_failed_source_latches_current_but_explicit_history_needs_no_read(self):
        backend, context = self.resource()
        event = context.observe('event', 'resource')
        backend.failure = OSError('source unavailable')
        with self.assertRaises(CurrentStateUnavailable) as caught:
            context.current('resource')
        self.assertIs(caught.exception.__cause__, backend.failure)
        before = backend.calls
        self.assertEqual(context.historical('event'), event)
        self.assertEqual(backend.calls, before)
        backend.failure = None
        with self.assertRaises(CurrentStateUnavailable):
            context.current('resource')
        self.assertEqual(backend.calls, before)

    def test_evaluation_error_never_returns_stale_current(self):
        backend = Backend({'docs/a': 'ok'})
        context = TemporalContext(backend)
        def evaluate(key, value):
            if value == 'broken':
                raise ValueError('invalid resource')
            return value
        context.register_view(PartitionQuery('view', 'docs', evaluate, lambda parts: ''.join(parts.values())))
        context.observe('event', 'view')
        backend.replace({'docs/a': 'broken'})
        with self.assertRaises(CurrentStateUnavailable):
            context.current('view')
        self.assertEqual(context.historical('event').content, 'ok')

    def test_backend_revision_conflict_and_rollback_both_reject(self):
        for revision in (0, 1):
            with self.subTest(revision=revision):
                backend, context = self.resource()
                context.observe('event', 'resource')
                backend.revision, backend.records = revision, {'docs/a': 'different'}
                with self.assertRaises(CurrentStateUnavailable):
                    context.current('resource')

    def test_current_and_observe_each_use_one_acquisition_history_uses_none(self):
        backend, context = self.resource()
        before = backend.calls
        context.current('resource')
        self.assertEqual(backend.calls, before + 1)
        context.observe('event', 'resource')
        self.assertEqual(backend.calls, before + 2)
        context.historical('event')
        self.assertEqual(backend.calls, before + 2)

    def test_duplicate_event_and_view_contracts_cannot_be_overwritten(self):
        backend, context = self.resource()
        context.observe('event', 'resource')
        with self.assertRaises(ValueError):
            context.observe('event', 'resource')
        with self.assertRaises(ValueError):
            context.register_resource('resource', 'elsewhere')
        with self.assertRaises(UnknownObservation):
            context.current('missing')
        with self.assertRaises(UnknownObservation):
            context.historical('missing')

    def test_observations_expose_immutable_copies(self):
        backend, context = self.resource()
        event = context.observe('event', 'resource')
        with self.assertRaises(TypeError):
            event.snapshot.records['docs/a'] = 'mutated'
        with self.assertRaises(TypeError):
            context.events['event'] = None
        backend.records['docs/a'] = 'backend changed'
        self.assertEqual(context.historical('event').content, 'old')


if __name__ == '__main__':
    unittest.main()
