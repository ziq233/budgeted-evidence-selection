"""Assemble the prospectively authored forms without running a selector or a model."""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import urlsplit


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FORMAT = "Return the two values in order, separated by |."


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def pinned_sources():
    indexed = {}
    for directory in (ROOT / "runs").glob("concord-*-sources*"):
        for path in [*directory.rglob("sources.json"), *directory.rglob("manifest.json")]:
            manifest = load(path)
            entries = manifest["sources"] if isinstance(manifest, dict) else manifest
            for entry in entries:
                if "file" not in entry or "commit" not in entry:
                    continue  # Earlier archive layout is not part of this panel.
                name = path.parent / entry["project"] / entry["file"]
                if name.is_file():
                    indexed[name.resolve()] = entry
    return indexed


def main():
    proposed = load(HERE / "questions_a.json") + load(HERE / "questions_b.json")
    projects = defaultdict(list)
    for item in proposed:
        projects[item["project"]].append(item)
    if len(projects) != 6 or any(len(items) != 2 for items in projects.values()):
        raise ValueError("Expected two questions per project and six projects")
    if len({item["id"] for item in proposed}) != 12:
        raise ValueError("Question identifiers must be unique")
    archive = pinned_sources()
    final = []
    for project, items in sorted(projects.items()):
        for index, item in enumerate(sorted(items, key=lambda item: item["id"])):
            source = (ROOT / item["source"]).resolve()
            pin = archive[source]
            if (pin["project"] != project or sha256(source.read_bytes()).hexdigest() != pin["sha256"]
                    or pin["commit"] not in urlsplit(pin["url"]).path.split("/")):
                raise ValueError(f"Source pin mismatch for {source}")
            facts = [{**fact, "aliases": fact.get("aliases", [])} for fact in item["facts"]]
            question = item["question"]
            if len(facts) != 2 or not question.endswith(FORMAT):
                raise ValueError(f"Expected two independent questions for {item['id']}")
            parts = [part.strip() for part in question.removesuffix(FORMAT).strip().split("?")]
            if len(parts) != 3 or parts[-1] or not all(parts[:2]):
                raise ValueError(f"Unexpected question boundaries for {item['id']}")
            parts = parts[:2]
            lines = source.read_text(encoding="utf-8").splitlines()
            for fact in facts:
                if not fact["spans"] or not fact["answer"] or not fact["heading"]:
                    raise ValueError(f"Incomplete reference for {item['id']}")
                for start, end in fact["spans"]:
                    if not 8 < start <= end <= len(lines):
                        raise ValueError(f"Reference range outside historical-only region for {item['id']}")
            if facts[0]["heading"] == facts[1]["heading"]:
                raise ValueError(f"Both facts belong to the same section for {item['id']}")
            # Counterbalance document position before anyone sees either method's output.
            # Use the earliest annotated occurrence if a fact is expressed more than once.
            first, second = [min(span[0] for span in fact["spans"]) for fact in facts]
            if first == second:
                raise ValueError(f"Coincident reference locations for {item['id']}")
            if (first < second) != (index == 0):
                parts.reverse()
                facts.reverse()
            final.append({**item, "question": f"{parts[0]}? {parts[1]}? {FORMAT}",
                          "facts": facts, "source_pin": {key: pin[key] for key in ("commit", "sha256", "url")},
                          "second_reference_position": "later" if index == 0 else "earlier"})
    target = HERE / "questions.json"
    content = json.dumps(final, indent=2, ensure_ascii=False) + "\n"
    if target.exists() and target.read_text(encoding="utf-8") != content:
        raise ValueError("Existing frozen question set differs")
    target.write_text(content, encoding="utf-8")
    print(f"Frozen {len(final)} tasks from {len(projects)} projects, SHA-256 {sha256(content.encode()).hexdigest()}")


if __name__ == "__main__":
    main()
