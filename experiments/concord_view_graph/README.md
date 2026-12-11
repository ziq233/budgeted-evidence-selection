# Complete query views for Concord

Research prototype of partition-incremental query maintenance, exact-result revisions,
explicit derived dependencies, and interchangeable flat/tree scope dispatch.
See [the experiment report](../../docs/concord-view-graph-results-20261026.md) for measured
benefits, negative results, contracts, and reproduction commands.

The core and generic adapters use the Python standard library. Native Concord integration
uses the repository's existing Concord migration virtual environment.

```python
from experiments.concord_view_graph.backends import FileSnapshotBackend
from experiments.concord_view_graph.core import Engine, PartitionQuery

engine = Engine(FileSnapshotBackend('/absolute/path/to/quiescent/utf8/resources'))
engine.register_query(PartitionQuery(
    query_id='open-items',
    prefix='',
    evaluator=lambda key, text: key if 'status: open' in text else None,
    reducer=lambda parts: '\n'.join(parts.values()),
))
engine.register_derived(
    'count', ('open-items',),
    lambda inputs: str(len(inputs[0].splitlines())),
)
# After an external update, acquire and reconcile a new snapshot:
engine.refresh()
print(engine.ensure('count').content)
```

Declare every input dependency and use pure, fixed operators. Queries produce the complete
result on an acquired snapshot; `ensure` resolves dirty derived nodes. `read` exposes state
for diagnostics and may report a dirty derived node. An error latches the engine; it never
silently substitutes a different backend or returns an empty success.

`SQLiteSnapshotBackend` reads a `resource_key TEXT PRIMARY KEY, content TEXT` relation.
`SQLiteJournalBackend` additionally requires an explicitly installed trusted transactional
change journal via `install_journal`; it never installs itself. The optional journal mutates
the chosen database schema, rejects unsupported unique constraints/collations, and has no
automatic retention policy. Tests and probes install it only in their generated fixtures.

HTML is treated as UTF-8 text. These adapters do not automatically incrementally execute
arbitrary SQL, shell commands, semantic HTML queries, or unregistered reasoning. Tree dispatch
is not responsible for the measured reduction in partition evaluations. None of the current
local work counters constitute model token savings.
