"""Offline checks for preserving fixtures and aborting swallowed tool errors."""
from dataclasses import asdict
import shutil

import pytest

from experiments.concord_migration_contract import pilot
from qa_agent.llm import LLMResponse, TokenUsage, ToolCall


@pytest.mark.parametrize("task_id", pilot.TASKS)
def test_original_fixture_reloads_and_restores_without_gold_tool_access(tmp_path, task_id):
    bundle = pilot.load_pioneer_instance(
        task_id, bench_root=pilot.BENCH, cache_dir=tmp_path / "materialization",
        opaque_doc_ids=True, max_grep_per_event=None, max_tool_calls_per_event=1,
    )
    pristine = pilot.tree_hashes(bundle.instance_root)
    shutil.copytree(bundle.instance_root, tmp_path / "working")
    reloaded = pilot.load_hotpot_instance(tmp_path / "working")
    assert reloaded.question == bundle.question
    assert reloaded.gold_answer == bundle.gold_answer
    assert reloaded.registry.definitions() == bundle.registry.definitions()
    assert reloaded.adapter.workspace_summary() == bundle.adapter.workspace_summary()
    assert reloaded.adapter.glob("*")
    assert all(p.startswith("corpus/original/") for p in reloaded.adapter.glob("*"))
    with pytest.raises(FileNotFoundError):
        reloaded.registry.execute("read_file", {"path": "task.json"})
    patches = pilot.load_race_patches(pilot.BENCH / "patch_candidate_augmented.json", task_id)
    races = [pilot.RaceController(patches, delay_steps=0) for _ in range(2)]
    a = [asdict(r) for r in races[0].apply_a_side_mutations(bundle.runtime)]
    b = [asdict(r) for r in races[1].apply_a_side_mutations(reloaded.runtime)]
    assert a == b
    assert pilot.tree_hashes(bundle.instance_root) == pilot.tree_hashes(reloaded.instance_root)
    assert pilot.tree_hashes(reloaded.instance_root) != pristine
    if task_id == "hotpotqa-02":
        assert {r["evidence_id"]: r["status"] for r in b}["ev-02-c"] == "superseded"
    response = LLMResponse("", [ToolCall("offline-answer", "answer", {"text": "unused"})], "tool_calls", TokenUsage())
    assert races[1].inspect_response_for_answer(response, reloaded.runtime)
    assert races[1].applied
    assert pilot.tree_hashes(reloaded.instance_root) == pristine


def test_swallowed_official_tool_error_aborts_before_next_request(tmp_path):
    bundle = pilot.load_pioneer_instance(
        "hotpotqa-01", bench_root=pilot.BENCH, cache_dir=tmp_path,
        opaque_doc_ids=True, max_tool_calls_per_event=1,
    )
    latch = pilot.StopOnToolError(bundle.registry)
    bundle.registry = latch

    class OfflineProvider:
        requests = 0

        def chat(self, messages, tools):
            latch.check()
            self.requests += 1
            return LLMResponse("", [ToolCall("bad-path", "read_file", {"path": "missing.json"})],
                               "tool_calls", TokenUsage(1, 1, 2))

    provider = OfflineProvider()
    with pytest.raises(RuntimeError, match="Official tool raised FileNotFoundError"):
        pilot.run_instance(bundle, provider, max_events=3)
    assert provider.requests == 1


def test_hash_validation_rejects_missing_extra_changed_and_symlink(tmp_path):
    path = tmp_path / "fixture.json"
    path.write_text("original")
    frozen = pilot.tree_hashes(tmp_path)
    pilot.check_hashes(tmp_path, frozen)
    path.write_text("modified")
    with pytest.raises(ValueError, match="Frozen tree changed"):
        pilot.check_hashes(tmp_path, frozen)
    path.unlink()
    with pytest.raises(ValueError, match="Frozen tree changed"):
        pilot.check_hashes(tmp_path, frozen)
    path.write_text("original")
    (tmp_path / "extra").write_text("new")
    with pytest.raises(ValueError, match="Frozen tree changed"):
        pilot.check_hashes(tmp_path, frozen)
    (tmp_path / "link").symlink_to(path)
    with pytest.raises(ValueError, match="symlink"):
        pilot.tree_hashes(tmp_path)


def test_freeze_guard_rejects_config_and_source_change(tmp_path, monkeypatch):
    monkeypatch.setattr(pilot, "ROOT", tmp_path)
    config = tmp_path / "config.local.toml"
    source = tmp_path / "source.py"
    config.write_text("test configuration")
    source.write_text("original code")
    protocol = {"config_sha256": pilot.sha(config), "source_hashes": {"source.py": pilot.sha(source)}, "adapted_upstream_hashes": {}}
    pilot.save(tmp_path / "protocol.json", protocol)
    digest = pilot.sha(tmp_path / "protocol.json")
    pilot.validate_freeze(tmp_path, protocol, digest, all_inputs=False)
    config.write_text("changed configuration")
    with pytest.raises(ValueError, match="Configuration changed"):
        pilot.validate_freeze(tmp_path, protocol, digest, all_inputs=False)
    config.write_text("test configuration")
    source.write_text("changed code")
    with pytest.raises(ValueError, match="Frozen source changed"):
        pilot.validate_freeze(tmp_path, protocol, digest, all_inputs=False)
