"""Public upstream snapshots and explicitly controlled substitutions.

These are three development tasks with scripted intake histories, not a broad
benchmark or natural month-long conversations. No private project data is used.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def replace_one(text, before, after):
    if text.count(before) != 1:
        raise ValueError(f"Mutation must identify one occurrence: {before}")
    return text.replace(before, after)


def build():
    def read(name):
        return (ROOT / name).read_text()
    acm_readme = read("reproductions/acm/upstream/README.md")
    concord_readme = read("reproductions/concord-20261011/upstream/README.md")
    runtime_project = read("reproductions/concord-20261011/upstream/pyproject.toml")
    bench_project = read("reproductions/concord-20261011/upstream/bench/pyproject.toml")
    acm_config = read("reproductions/acm/upstream/configs/default.yaml")
    docs_old = {"acm/README.md": acm_readme, "concord/README.md": concord_readme}
    docs_new = dict(docs_old)
    docs_new["acm/README.md"] = replace_one(replace_one(acm_readme,
        "Requires `Python ≥ 3.11`.", "Requires `Python ≥ 3.12`."),
        "bf16 on 8×B200", "bf16 on 4×B200")
    config_old = {"acm/default.yaml": acm_config, "concord/pyproject.toml": runtime_project,
                  "concord/bench/pyproject.toml": bench_project}
    config_new = dict(config_old)
    config_new["acm/default.yaml"] = replace_one(replace_one(acm_config,
        "  k: 10", "  k: 6"), "  max_iterations: 100", "  max_iterations: 60")
    config_new["concord/pyproject.toml"] = replace_one(runtime_project,
        'requires-python = ">=3.11"', 'requires-python = ">=3.12"')
    case_root = ROOT / "runs/concord-migration-contract-20261013/fixtures/hotpotqa-01"
    qa_old, qa_new = {}, {}
    for source in sorted((case_root / "pristine/corpus/original").glob("*.json")):
        old = json.loads((case_root / "mutated/corpus/original" / source.name).read_text())
        new = json.loads(source.read_text())
        key = source.stem + ".txt"
        qa_old[key] = old["title"] + "\n" + "\n".join(old["sentences"]) + "\n"
        qa_new[key] = new["title"] + "\n" + "\n".join(new["sentences"]) + "\n"
    return [
        {"id": "documentation", "before": docs_old, "after": docs_new,
         "question": "According to the CURRENT ACM README, what is the minimum Python version and how many B200 GPUs are stated for bf16 serving? Use strings for python_min and integer for b200_count.",
         "expected": {"python_min": "3.12", "b200_count": 4}},
        {"id": "configuration", "before": config_old, "after": config_new,
         "question": "Read CURRENT file values, not undocumented defaults: report retrieval.k and runtime.max_iterations from acm/default.yaml, and project.requires-python from concord/pyproject.toml (not bench). Return integer retrieval_k, integer max_iterations, and string requires_python.",
         "expected": {"retrieval_k": 6, "max_iterations": 60, "requires_python": ">=3.12"}},
        {"id": "multi_document_qa", "before": qa_old, "after": qa_new,
         "question": "Using the CURRENT documents, who has released more solo albums, Nick Carter or Brady Seals? Return string winner, integer nick_albums and integer brady_albums. Use the timeframe described in these documents.",
         "expected": {"winner": "Brady Seals", "nick_albums": 3, "brady_albums": 4}},
    ]
