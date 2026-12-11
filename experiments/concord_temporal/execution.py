"""Capture supported reads at their real official ToolSandbox execution boundary.

The official executor still owns permutations, tool errors, context selection and
trace publication. Only the chosen permutation's successful reads are recorded.
This instrumentation is synchronous: ToolSandbox's module-global execution
context and our temporary hooks are not a concurrent execution interface.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from threading import Lock

from .sandbox import ReadSnapshot, SandboxReadAdapter
from tool_sandbox.common.execution_context import RoleType, get_current_context
from tool_sandbox.roles import execution_environment as official


_PATCH_LOCK = Lock()


@dataclass(frozen=True)
class CapturedRead:
    call_id: str
    tool_name: str
    arguments: dict
    text: str
    snapshot: ReadSnapshot


class AuditedExecutionEnvironment(official.ExecutionEnvironment):
    def __init__(self, projector, call_registry, adapter=None):
        if not isinstance(call_registry, dict):
            raise TypeError('call_registry must be the public structured-call dictionary')
        self.projector = projector
        self.call_registry = call_registry
        self.adapter = projector.adapter if adapter is None else adapter
        self.counters = Counter()
        self.audit = []

    def respond(self, ending_index=None):
        if not _PATCH_LOCK.acquire(blocking=False):
            raise RuntimeError('Concurrent or nested audited execution is unsupported')
        original_single = official.respond_to_single_message
        original_group = official.respond_to_messages
        groups = []
        active_group = None

        def single(interactive_console, message, role_type):
            nonlocal active_group
            if message.sender != RoleType.AGENT:
                return original_single(interactive_console, message, role_type)
            registration = self.call_registry.get(message.openai_tool_call_id)
            if registration is None:
                if message.openai_function_name in self.adapter.supported_tools:
                    raise ValueError('Supported read has no public structured-call registration')
                return original_single(interactive_console, message, role_type)
            name, arguments = registration
            if name != message.openai_function_name:
                raise ValueError('Public call registration name differs from the official message')
            if name not in self.adapter.supported_tools:
                return original_single(interactive_console, message, role_type)
            if active_group is None:
                raise RuntimeError('Supported read executed outside an official response group')
            if not isinstance(arguments, dict):
                raise TypeError('Public structured-call arguments must be a dictionary')
            # This is before the actual call, not after a mixed read/write batch.
            arguments = deepcopy(arguments)
            before = self.adapter.capture(get_current_context())
            self.counters['read_execution_attempts'] += 1
            result = original_single(interactive_console, message, role_type)
            if result is None:
                raise RuntimeError('An agent read unexpectedly produced no official response')
            if result.tool_call_exception is not None:
                self.counters['official_read_errors'] += 1
                return result
            expected = self.adapter.evaluate(before, name, arguments).text
            if result.content != expected:
                raise ValueError('Actual official read differs from its immediate pre-call snapshot query')
            active_group['reads'].append(CapturedRead(message.openai_tool_call_id,
                name, arguments, result.content, before))
            self.counters['verified_read_executions'] += 1
            return result

        def group(interactive_console, messages, role_type):
            nonlocal active_group
            if active_group is not None:
                raise RuntimeError('Nested official response groups are unsupported')
            captured = {'reads': [], 'failed': None,
                        'call_ids': [m.openai_tool_call_id for m in messages]}
            groups.append(captured)
            active_group = captured
            try:
                result = original_group(interactive_console, messages, role_type)
                captured['failed'] = any(m.tool_call_exception is not None for m in result)
                return result
            finally:
                active_group = None

        try:
            official.respond_to_single_message = single
            official.respond_to_messages = group
            try:
                super().respond(ending_index=ending_index)
            finally:
                official.respond_to_single_message = original_single
                official.respond_to_messages = original_group
            if not groups or any(g['failed'] is None for g in groups):
                raise RuntimeError('Official execution completed without complete group evidence')
            # The official function stops on its first failing permutation;
            # otherwise it restores the first permutation's context and responses.
            failed = [i for i, g in enumerate(groups) if g['failed']]
            if failed and failed != [len(groups) - 1]:
                raise RuntimeError('Official permutation failure-selection contract changed')
            selected_index = len(groups) - 1 if failed else 0
            selected = groups[selected_index]
            for read in selected['reads']:
                self.projector.record(read.call_id, read.tool_name, read.arguments,
                                      read.text, read.snapshot)
                self.counters['recorded_read_events'] += 1
            self.counters['official_groups_executed'] += len(groups)
            self.counters['discarded_successful_read_executions'] += sum(
                len(g['reads']) for i, g in enumerate(groups) if i != selected_index)
            self.audit.append({'groups_executed': len(groups), 'selected_group': selected_index,
                               'selected_group_failed': selected['failed'],
                               'selected_call_ids': selected['call_ids'],
                               'recorded_read_ids': [x.call_id for x in selected['reads']]})
        finally:
            # Also covers failure during recording, capture, evaluation, and
            # official execution; no error is converted into an old result.
            official.respond_to_single_message = original_single
            official.respond_to_messages = original_group
            _PATCH_LOCK.release()
