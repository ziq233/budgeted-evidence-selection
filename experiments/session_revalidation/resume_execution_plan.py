"""Batch replay of approved read-only producers after observed revalidation.

This layer consumes a checkpoint and its already verified check() bundle. It
does not authenticate an arbitrary pair supplied by an untrusted caller. The
plan depends on recorded result edges and the checker's affected set, never a
task family, mutation label, or expected answer. Producer approval is explicit
for each current source hash; a recorded historical path grants no approval.

The executor reuses the frozen continuation executor's actual producer/tool
logic. Trusted Python is not sandboxed, and dependency coverage remains limited
to mediated reads. A batch computes a goal value but never publishes it.
"""
from __future__ import annotations

import copy
import re
import time
from pathlib import Path

from experiments.session_revalidation import observed_live_task as task
from experiments.session_revalidation import observed_resume


SCHEMA = 'observed-resume-plan/1'
BATCH_TOOL = {'type': 'function', 'function': {
    'name': 'run_resume_plan',
    'description': 'Execute the approved read-only recovery plan for a recorded '
                   'goal. Recompute affected ancestors in dependency order and '
                   'return the goal value. Unchanged results are reused. This '
                   'does not publish the final report.',
    'parameters': {'type': 'object', 'properties': {
        'goal_id': {'type': 'string'}}, 'required': ['goal_id'],
        'additionalProperties': False}}}


def _path(value):
    if not isinstance(value, str) or not value or '\\' in value or '\x00' in value:
        raise ValueError('invalid approved program path')
    if any(not piece or piece in ('.', '..') or piece.startswith('.')
           for piece in value.split('/')):
        raise ValueError('approved program path must be non-hidden and relative')
    return value


def _graph(checkpoint):
    steps, goals = checkpoint.get('steps'), checkpoint.get('goals')
    if not isinstance(steps, list) or not 0 < len(steps) <= observed_resume.MAX_STEPS:
        raise ValueError('checkpoint requires a bounded nonempty step list')
    by_id = {}
    for step in steps:
        if not isinstance(step, dict):
            raise ValueError('checkpoint step must be an object')
        identifier = observed_resume._identifier(step.get('id'))
        parents = step.get('parents')
        if identifier in by_id:
            raise ValueError('duplicate checkpoint result identifier')
        if (not isinstance(parents, list) or any(not isinstance(p, str) for p in parents)
                or len(parents) != len(set(parents))
                or any(p not in by_id for p in parents)):
            raise ValueError('checkpoint parents must precede children in topological order')
        _path(step.get('program'))
        if task._sha(step.get('value')) != step.get('output_sha256'):
            raise ValueError('cached result digest mismatch')
        by_id[identifier] = step
    if (not isinstance(goals, list) or not goals
            or any(not isinstance(g, str) or g not in by_id for g in goals)
            or len(goals) != len(set(goals))):
        raise ValueError('checkpoint requires unique known goals')

    def closure(goal):
        selected = set()

        def visit(identifier):
            if identifier not in selected:
                selected.add(identifier)
                for parent in by_id[identifier]['parents']:
                    visit(parent)

        visit(goal)
        return [identifier for identifier in by_id if identifier in selected]

    return by_id, {goal: closure(goal) for goal in goals}


def plan(checkpoint, bundle, approved_programs):
    """Build an explicit replay plan from a verified checkpoint/check pair.

    ``approved_programs`` must cover exactly the recorded result IDs, each with
    ``{path, sha256, effects: 'read_only'}``. This declaration is made by the
    trusted application, not inferred from a historical filename or source.
    Source bytes are checked by PlanExecutor before any producer execution.
    """
    if not isinstance(checkpoint, dict) or not isinstance(bundle, dict):
        raise ValueError('checkpoint and check bundle must be objects')
    if checkpoint.get('schema') != observed_resume.SCHEMA or bundle.get('schema') != observed_resume.SCHEMA:
        raise ValueError('unsupported checkpoint or check schema')
    by_id, closures = _graph(checkpoint)
    if not isinstance(approved_programs, dict) or set(approved_programs) != set(by_id):
        raise ValueError('explicit approval is required for every recorded producer')
    for identifier, approval in approved_programs.items():
        if (not isinstance(approval, dict) or set(approval) != {'path', 'sha256', 'effects'}
                or approval['path'] != by_id[identifier]['program']
                or approval['effects'] != 'read_only'
                or not isinstance(approval['sha256'], str)
                or not re.fullmatch(r'[0-9a-f]{64}', approval['sha256'])):
            raise ValueError('producer requires matching path, SHA-256, and read_only approval')
    selected_set = {identifier for closure in closures.values() for identifier in closure}
    selected = [identifier for identifier in by_id if identifier in selected_set]
    scope = checkpoint.get('scope')
    if (not isinstance(scope, dict) or scope.get('selected_results') != selected
            or bundle.get('scope') != scope):
        raise ValueError('checkpoint/check goal scope mismatch')
    affected = bundle.get('affected_results')
    if (not isinstance(affected, list) or any(not isinstance(i, str) for i in affected)
            or len(affected) != len(set(affected)) or any(i not in selected_set for i in affected)):
        raise ValueError('affected results must be unique members of the selected scope')
    affected_set = set(affected)
    for identifier in selected:
        if set(by_id[identifier]['parents']) & affected_set and identifier not in affected_set:
            raise ValueError('affected results are not closed over selected descendants')
    ordered_affected = [identifier for identifier in selected if identifier in affected_set]
    return {'schema': SCHEMA, 'goals': list(closures),
            'selected_result_ids': selected, 'affected_result_ids': ordered_affected,
            'goal_plans': [{'goal_id': goal,
                'execution_result_ids': [i for i in closure if i in affected_set]}
                for goal, closure in closures.items()],
            'approved_programs': copy.deepcopy(approved_programs),
            'assurance': 'Trusted read-only producers and mediated dependency scope only; '
                         'the application must supply the verified checkpoint/check pair.'}


class _GuardedCache(dict):
    """Enforce the recorded parent set at the frozen context's cache boundary.

    The inherited _Context.result() tests membership before fetching a value;
    a new edge therefore raises before the stale cached parent can be observed.
    Its normal failed-read latch also catches producer attempts to swallow this
    exception. The final result assignment checks that no old edge was dropped.
    """
    def __init__(self, owner, values):
        super().__init__(values)
        self.owner = owner

    def __contains__(self, identifier):
        if self.owner._active_result is not None:
            if identifier not in self.owner._expected_parents:
                raise ValueError('producer attempted an unrecorded parent dependency')
        return super().__contains__(identifier)

    def __getitem__(self, identifier):
        if self.owner._active_result is not None:
            if identifier not in self.owner._expected_parents:
                raise ValueError('producer attempted an unrecorded parent dependency')
            self.owner._seen_parents.add(identifier)
        return super().__getitem__(identifier)

    def __setitem__(self, identifier, value):
        if self.owner._active_result is not None:
            if identifier != self.owner._active_result:
                raise ValueError('producer may only replace its own cached result')
            if self.owner._seen_parents != self.owner._expected_parents:
                raise ValueError('producer parent dependencies changed from the recorded set')
        return super().__setitem__(identifier, value)


class PlanExecutor(task.Executor):
    """Continuation executor with one shared-budget, explicitly approved batch.

    ``actions`` includes a batch wrapper and its original producer actions.
    A wrapper's receipt_cost is inclusive of its child actions; use ``cost``
    for unduplicated totals. Any execution error poisons this executor, so no
    retry, partial-result publication, or degradation is attempted afterwards.
    ``limits`` can lower, never raise, the inherited hard receipt budgets.
    """
    def __init__(self, workspace, environment, checkpoint, bundle,
                 approved_programs, *, limits=None):
        self.recovery_plan = plan(checkpoint, bundle, approved_programs)
        self.workspace = Path(workspace).resolve(strict=True)
        self.environment = copy.deepcopy(environment)
        self._steps = {s['id']: copy.deepcopy(s) for s in checkpoint['steps']}
        self.programs = {identifier: step['program'] for identifier, step in self._steps.items()}
        self.initial_tree = task.fixtures.tree(self.workspace)
        if 'final_report.json' in self.initial_tree:
            raise ValueError('fresh trial must not contain final_report.json')
        self.source_hashes = {}
        for identifier, path in self.programs.items():
            entry = self.initial_tree.get(path)
            if (entry is None or entry.get('kind') != 'file'
                    or entry['sha256'] != approved_programs[identifier]['sha256']):
                raise ValueError('current producer source does not match explicit approval')
            self.source_hashes[identifier] = entry['sha256']
        self._active_result = None
        self._expected_parents, self._seen_parents = set(), set()
        self.cache = _GuardedCache(self, {
            identifier: copy.deepcopy(step['value']) for identifier, step in self._steps.items()})
        self.actions = []
        self.trace = self.actions
        self._budget = observed_resume._Budget(limits)
        self._run_sequence = 0
        self._failed = None

    def export_state(self):
        """Freeze a successful unpublished local execution for a later trial.

        The checksum detects accidental snapshot corruption; it is not an
        authenticity guarantee against a caller able to rewrite the snapshot.
        Full input-tree, environment, plan/approval, and budget bindings prevent
        restoring into a different local trial. No producer is run by export.
        """
        if self._active_result is not None or self._failed is not None:
            raise ValueError('only a completed successful executor can be exported')
        self._verify_inputs()
        if (self.workspace / 'final_report.json').exists():
            raise ValueError('published trials cannot be exported for continuation')
        state = {'schema': SCHEMA + '/state',
                 'plan_sha256': task._sha(self.recovery_plan),
                 'input_tree_sha256': task._sha(self.initial_tree),
                 'environment_sha256': task._sha(self.environment),
                 'limits': copy.deepcopy(self._budget.limits),
                 'cache': copy.deepcopy(dict(self.cache)),
                 'actions': copy.deepcopy(self.actions),
                 'cost': self.cost, 'run_sequence': self._run_sequence}
        state['sha256'] = task._sha(state)
        return state

    def restore_state(self, state):
        """Restore a locally frozen execution, without replay or new costs.

        Must be called on a fresh matching executor. Cached producer values are
        checked against the latest successful action's exact output digest;
        untouched cached values must equal their checkpoint digest.
        """
        if self.actions or self._run_sequence or self._failed is not None or any(self.cost.values()):
            raise ValueError('restore requires a fresh executor')
        if not isinstance(state, dict):
            raise ValueError('executor state must be an object')
        state = copy.deepcopy(state)
        if set(state) != {'schema', 'plan_sha256', 'input_tree_sha256', 'environment_sha256',
                          'limits', 'cache', 'actions', 'cost', 'run_sequence', 'sha256'}:
            raise ValueError('invalid executor state fields')
        checksum = state.pop('sha256')
        if checksum != task._sha(state):
            raise ValueError('executor state checksum mismatch')
        expected = {'schema': SCHEMA + '/state',
                    'plan_sha256': task._sha(self.recovery_plan),
                    'input_tree_sha256': task._sha(self.initial_tree),
                    'environment_sha256': task._sha(self.environment),
                    'limits': self._budget.limits}
        if any(state[key] != value for key, value in expected.items()):
            raise ValueError('executor state belongs to a different approved trial')
        cost, actions, cache = state['cost'], state['actions'], state['cache']
        if (not isinstance(cost, dict) or set(cost) != set(self.cost)
                or any(type(value) is not int or value < 0 for value in cost.values())):
            raise ValueError('invalid restored receipt counters')
        if (not isinstance(actions, list)
                or any(not isinstance(action, dict) or action.get('status') != 'ok'
                       or action.get('name') not in ('read_file', 'run_observed_program', 'run_resume_plan')
                       for action in actions)):
            raise ValueError('restored actions must be successful and unpublished')
        if not isinstance(cache, dict) or set(cache) != set(self._steps):
            raise ValueError('restored cache does not match recorded results')
        latest, run_count = {}, 0
        for action in actions:
            if action['name'] == 'run_observed_program':
                arguments = action['arguments']
                if isinstance(arguments, str):
                    arguments = task._strict_json(arguments)
                if (not isinstance(arguments, dict) or set(arguments) != {'result_id', 'path'}
                        or arguments['result_id'] not in self.programs
                        or self.programs[arguments['result_id']] != arguments['path']):
                    raise ValueError('restored producer action is not registered')
                latest[arguments['result_id']] = action
                run_count += 1
        if type(state['run_sequence']) is not int or state['run_sequence'] != run_count:
            raise ValueError('restored producer sequence differs from action trace')
        for identifier, value in cache.items():
            if identifier not in latest:
                if task._sha(value) != self._steps[identifier]['output_sha256']:
                    raise ValueError('untouched restored cache differs from checkpoint')
                continue
            action = latest[identifier]
            parents = list(dict.fromkeys(read['id'] for read in action['parent_reads']))
            if set(parents) != set(self._steps[identifier]['parents']):
                raise ValueError('restored parent edges differ from checkpoint')
            output = {'id': identifier, 'program': self.programs[identifier],
                      'observations': [o['id'] for o in action['observations']],
                      'parents': parents, 'value': value, 'output_sha256': task._sha(value)}
            if task._sha(output) != action['output_sha256']:
                raise ValueError('restored cache is not bound to the producer output')
        self._verify_inputs()
        self.cache = _GuardedCache(self, cache)
        self.actions[:] = actions
        self._budget.cost = copy.deepcopy(cost)
        self._run_sequence = state['run_sequence']

    def _run(self, result_id, path, action):
        if self._active_result is not None:
            raise ValueError('nested producer execution is prohibited')
        if result_id not in self._steps:
            raise ValueError('unregistered result identifier')
        self._active_result = result_id
        self._expected_parents = set(self._steps[result_id]['parents'])
        self._seen_parents = set()
        try:
            return super()._run(result_id, path, action)
        finally:
            self._active_result = None
            self._expected_parents, self._seen_parents = set(), set()

    def execute(self, call):
        function = call.get('function', call) if isinstance(call, dict) else None
        name = function.get('name') if isinstance(function, dict) else None
        if self._failed is None and name != 'run_resume_plan':
            try:
                return super().execute(call)
            except Exception as error:
                self._failed = type(error).__name__
                raise
        started, before = time.perf_counter(), self.cost
        action = {'name': name, 'arguments': copy.deepcopy(function.get('arguments'))
                  if isinstance(function, dict) else None,
                  'status': 'started', 'observations': [], 'parent_reads': [],
                  'receipt_cost_accounting': 'inclusive_of_child_actions'}
        self.actions.append(action)
        child_start = len(self.actions)
        try:
            if self._failed is not None:
                raise ValueError('executor is closed after prior failure: ' + self._failed)
            arguments = function.get('arguments')
            if isinstance(arguments, str):
                arguments = task._strict_json(arguments)
            if type(arguments) is not dict or set(arguments) != {'goal_id'}:
                raise ValueError('run_resume_plan requires only goal_id')
            goal_id = arguments['goal_id']
            if not isinstance(goal_id, str) or goal_id not in self.recovery_plan['goals']:
                raise ValueError('batch goal must be a recorded checkpoint goal')
            self._verify_inputs()
            execution = next(p['execution_result_ids'] for p in self.recovery_plan['goal_plans']
                             if p['goal_id'] == goal_id)
            completed = []
            for identifier in execution:
                super().execute({'name': 'run_observed_program', 'arguments': {
                    'result_id': identifier, 'path': self.programs[identifier]}})
                completed.append(identifier)
            self._verify_inputs()
            output = {'goal_id': goal_id, 'value': copy.deepcopy(self.cache[goal_id]),
                      'executed_result_ids': completed}
            action['status'], action['output_sha256'] = 'ok', task._sha(output)
            return output
        except Exception as error:
            self._failed = type(error).__name__
            action['status'], action['error_type'], action['error'] = 'error', type(error).__name__, str(error)
            raise
        finally:
            action['child_action_indices'] = list(range(child_start, len(self.actions)))
            action['elapsed_seconds'] = time.perf_counter() - started
            action['receipt_cost'] = {key: self._budget.cost[key] - before[key]
                                      for key in self._budget.cost}
