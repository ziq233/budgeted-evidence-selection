"""Merge overlaps within an earlier tool response, preserving its attribution."""

from collections import defaultdict

from . import pilot, projection_replay


class Projection(projection_replay.ContainedProjection):
    def __init__(self, arm, task, revision, workspace):
        super().__init__("merged", task, revision, workspace)

    def merge_overlaps(self, sent, old, latest):
        compact = [dict(message) for message in sent]
        removed = 0
        for index, blocks in old:
            sources = defaultdict(list)
            for position, block in enumerate(blocks):
                ref, = block.source_set
                sources[ref.object_id, ref.version].append(
                    (ref.span.start_line, ref.span.end_line, position, block.content.splitlines(keepends=True)))

            rendered = []
            for (source, _version), spans in sources.items():
                merged = []
                for start, end, position, lines in sorted(spans):
                    if not merged or start > merged[-1][1]:
                        merged.append((start, end, position, lines))
                        continue
                    lower, upper, earlier, text = merged[-1]
                    overlap = min(upper, end) - start + 1
                    if text[start - lower:start - lower + overlap] != lines[:overlap]:
                        raise ValueError("Same source version has different overlapping text")
                    merged[-1] = lower, max(upper, end), min(earlier, position), text + lines[overlap:]
                for start, end, position, lines in merged:
                    rendered.append((position, f"{source} [lines {start}-{end}]\n" + "".join(lines)))

            replacement = "\n".join(text for _, text in sorted(rendered))
            if len(pilot.canonical(replacement)) < len(pilot.canonical(sent[index]["content"])):
                compact[index]["content"] = replacement
                removed += len(blocks) - len(rendered)
        if removed:
            self.records[-1].update(changed_projection=True, removed_excerpts=removed,
                                    sent_hash=pilot.digest(pilot.canonical(compact).decode()))
        return compact
