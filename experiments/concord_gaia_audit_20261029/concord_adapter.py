"""Pure adapter for the pinned, unmodified Concord runtime.

This module never reads an ARE environment, invokes a tool, or inspects a task,
oracle, future event, or grading label. Its caller must provide complete source
contracts and versions captured at a boundary that also binds the observation
to that version. A version string alone does not establish that contract.

An app-wide source is conservative: changing an unrelated field can invalidate
an observation. Such invalidation is adapter behavior, not evidence that the
query result changed or that Concord made an incorrect decision.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class SourceVersion:
    source_id: str
    version: str
    contract_id: str

    def __post_init__(self) -> None:
        for key in ("source_id", "version", "contract_id"):
            if not isinstance(getattr(self, key), str) or not getattr(self, key):
                raise ValueError(f"{key} must be a nonempty string")


@dataclass(frozen=True)
class ObservationRecord:
    sequence: int
    native_message: str
    coverage: str
    reason: str | None
    source_ids: tuple[str, ...]
    block_id: str | None


@dataclass(frozen=True)
class Projection:
    messages: list[dict[str, Any]]
    rows: list[dict[str, Any]]
    omitted_sequences: tuple[int, ...]
    notice_block_id: str | None


def _digest(value: Any) -> str:
    body = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def _runtime_class():
    """Load the vendored official package without editing it."""
    root = Path(__file__).resolve().parents[2]
    source = root / "reproductions/concord-migration-contract-20261013/upstream/src"
    if not (source / "block_context/runtime.py").is_file():
        raise FileNotFoundError(f"Pinned Concord runtime missing: {source}")
    source_text = str(source)
    if source_text not in sys.path:
        sys.path.insert(0, source_text)
    module = importlib.import_module("block_context.runtime")
    if Path(module.__file__).resolve() != (source / "block_context/runtime.py").resolve():
        raise RuntimeError("A different block_context runtime is already imported")
    return module.BlockContextRuntime


class ConcordAdapter:
    """Source-version suppression with explicit coverage and no query replay.

    ``supported`` means the caller certifies both scope completeness and the
    observation/snapshot synchronization contract. If either is unproven, pass
    ``unknown`` or ``unsupported`` with a reason. Those records stay untouched;
    their presence prevents claiming complete Concord coverage.

    Source IDs, contract IDs and versions are public adapter metadata, never
    gold labels. A combined source file contains only a digest of supplied
    versions. It allows the official single-source observation constructor to
    represent a declared union of sources without using private runtime APIs.
    """

    def __init__(self, workspace: str | Path):
        self.workspace = Path(workspace)
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.runtime = _runtime_class()(workspace_root=self.workspace)
        self.observations: dict[int, ObservationRecord] = {}
        self.sources: dict[str, SourceVersion] = {}
        self._scope_files: dict[tuple[str, ...], Path] = {}
        self._scope_blocks: dict[tuple[str, ...], list[str]] = {}
        self.events: list[dict[str, Any]] = []

    def sync_sources(self, versions: Sequence[SourceVersion]) -> None:
        """Consume actual versions; never refresh/reexecute their observations."""
        incoming: dict[str, SourceVersion] = {}
        for version in versions:
            if version.source_id in incoming:
                raise ValueError(f"Duplicate source version: {version.source_id}")
            prior = self.sources.get(version.source_id)
            if prior is not None and prior.contract_id != version.contract_id:
                raise ValueError(f"Source contract changed: {version.source_id}")
            incoming[version.source_id] = version
        self.sources.update(incoming)
        for scope, path in self._scope_files.items():
            body = self._scope_body(scope)
            if path.read_text(encoding="utf-8") == body:
                continue
            path.write_text(body, encoding="utf-8")
            # Validate existing blocks BEFORE registering a later observation.
            # Official _cohere_source touches every block of a changed source,
            # including a newly registered block if this order is reversed.
            for block_id in self._scope_blocks[scope]:
                self.runtime.validate_before_use(block_id)
            self.events.append({"kind": "scope_version_changed", "source_ids": list(scope)})

    def _scope_body(self, scope: tuple[str, ...]) -> str:
        return _digest([asdict(self.sources[source]) for source in scope]) + "\n"

    def register_observation(
        self,
        sequence: int,
        native_message: str,
        *,
        versions: Sequence[SourceVersion] = (),
        coverage: str,
        reason: str | None = None,
    ) -> ObservationRecord:
        if not isinstance(sequence, int) or sequence < 0 or sequence in self.observations:
            raise ValueError("Observation sequence must be a unique nonnegative integer")
        if not isinstance(native_message, str) or not native_message.strip():
            raise ValueError("A nonempty, actual native observation message is required")
        if coverage not in {"supported", "unknown", "unsupported"}:
            raise ValueError("Coverage must be supported, unknown, or unsupported")
        if coverage == "supported":
            if not versions:
                raise ValueError("Supported observations require explicit source versions")
            self.sync_sources(versions)
            scope = tuple(sorted(version.source_id for version in versions))
            if scope not in self._scope_files:
                path = self.workspace / f"scope-{_digest(scope)[:24]}.txt"
                if path.exists():
                    raise FileExistsError(f"Scope source already exists: {path}")
                path.write_text(self._scope_body(scope), encoding="utf-8")
                self._scope_files[scope] = path
                self._scope_blocks[scope] = []
            path = self._scope_files[scope]
            block = self.runtime.create_verbatim_observation_block(
                path.name,
                native_message,
                title=f"native observation {sequence}",
                event_id=f"observation-{sequence}",
            )
            self._scope_blocks[scope].append(block.id)
            block_id = block.id
        else:
            if not reason:
                raise ValueError("Unknown/unsupported observations require an explicit reason")
            if versions:
                raise ValueError("Unknown/unsupported observations cannot claim source bindings")
            scope, block_id = (), None
        record = ObservationRecord(sequence, native_message, coverage, reason, scope, block_id)
        self.observations[sequence] = record
        self.events.append({"kind": "observation_registered", **asdict(record)})
        return record

    def audit_rows(self) -> list[dict[str, Any]]:
        return [
            {
                "sequence": record.sequence,
                "coverage": record.coverage,
                "reason": record.reason,
                "source_ids": list(record.source_ids),
                "block_id": record.block_id,
                "state": (
                    self.runtime.get_block(record.block_id).state.value
                    if record.block_id is not None else None
                ),
                # A scope version change alone cannot establish either claim.
                "query_output_changed": None,
                "incorrect_action_caused": None,
            }
            for record in self.observations.values()
        ]

    def project_messages(
        self,
        messages: Sequence[Mapping[str, Any]],
        observation_message_indices: Mapping[int, int],
        *,
        versions: Sequence[SourceVersion],
    ) -> Projection:
        """Project exact, index-bound observations; never search/replace text.

        Indices map observation sequence -> message index. The caller constructs
        this mapping from native logs, not from content similarity. One combined
        official refresh notice replaces the first suppressed observation; other
        suppressed messages are removed. Unbound messages are copied verbatim.
        """
        active_records: list[ObservationRecord] = []
        indices = list(observation_message_indices.values())
        if len(indices) != len(set(indices)):
            raise ValueError("More than one observation bound to a message index")
        for sequence, index in observation_message_indices.items():
            if sequence not in self.observations:
                raise ValueError(f"Unknown observation: {sequence}")
            if not isinstance(index, int) or not 0 <= index < len(messages):
                raise ValueError(f"Invalid message index: {index}")
            record = self.observations[sequence]
            if messages[index].get("content") != record.native_message:
                raise ValueError(f"Native observation binding mismatch: {sequence}")
            if record.coverage == "supported" and messages[index].get("attachments"):
                raise ValueError("Supported text projection cannot retain unvalidated attachments")
            active_records.append(record)
        required = {source for record in active_records for source in record.source_ids}
        provided = {version.source_id for version in versions}
        if required - provided:
            raise ValueError(f"Missing current source versions: {sorted(required - provided)}")
        self.sync_sources(versions)
        omitted = []
        for record in active_records:
            if record.block_id is not None:
                block = self.runtime.validate_before_use(record.block_id)
                if not block.is_valid():
                    omitted.append(record)
        omitted.sort(key=lambda record: observation_message_indices[record.sequence])
        omitted_indices = {observation_message_indices[record.sequence] for record in omitted}
        notice = None
        if omitted:
            notice = self.runtime.create_refresh_notice_block([
                self.runtime.get_block(record.block_id) for record in omitted
            ])
        result = []
        first_omitted = min(omitted_indices) if omitted_indices else None
        for index, message in enumerate(messages):
            if index not in omitted_indices:
                result.append(dict(message))
            elif index == first_omitted:
                replacement = dict(message)
                replacement["content"] = notice.content
                result.append(replacement)
        rows = self.audit_rows()
        return Projection(result, rows, tuple(record.sequence for record in omitted), notice.id if notice else None)
