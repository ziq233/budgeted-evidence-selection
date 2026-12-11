# Budgeted Evidence Selection for Follow-up Questions on Previously Read Documents

This repository contains the prototype implementation, evaluation scripts, and archived experiment runs for **Budgeted Evidence Selection**—a model-free, byte-budgeted context selector that operates right after **Concord** verifies observation validity.

---

## Overview

When a tool-using document agent resumes a session to answer a multi-part follow-up on previously read manuals, upstream **Concord** checks whether earlier tool observations are still valid. Even when observations remain current, three issues remain:

1. **Redundant token cost**: overlapping reads and full-manual histories are resent on every turn.
2. **Lost section scope**: naive truncation strips Markdown headings, causing identically named settings (e.g., `enable`) across different sections to collide.
3. **Subquestion starvation**: under a strict byte cap, a single combined ranking often lets one subquestion consume the entire budget and starve the second.

Our selector runs locally before every model call with **zero extra LLM calls**:

1. **Line-level merging**: groups earlier valid reads by file and version, verifies overlapping lines, merges contiguous spans, and drops earlier spans fully covered by the latest valid observation $L_0$ (which is always retained in full).
2. **Heading-bound chunking**: parses remaining Markdown spans into $\le 4$-line chunks and binds each chunk to its visible ancestor headings.
3. **Per-subquestion BM25 queues**: splits multi-part follow-ups into independent subquestions and ranks candidates for each subquestion.
4. **Round-robin incremental budgeting**: packs passages across subquestion queues in round-robin order under an exact UTF-8 byte cap ($B = 1{,}200\text{ B}$), charging shared source lines and shared ancestor headings only once.

---

## Key Results

* **Inherited-history evaluation (12 follow-ups across 6 public projects — Astro, Docusaurus, Hugo, pandas, Polars, Typer)**:
  * Both merge-only and merge + budgeted selection achieved **12/12** accuracy (`Qwen3.8-Max`, $T=0$, all follow-up lookups billed).
  * Budgeted selection cut end-to-end token usage from **77,314 to 39,405 tokens (-49.0%)**.
* **Equal-budget 1,200 B head-to-head (12 cross-section two-part questions across Cargo, Cobra, Docker Compose, Node.js, TypeScript, Vitest; 2 repeats = 48 trajectories)**:
  * Subquestion round-robin lifted dual-fact initial coverage from **7/12 (58.3%)** to **10/12 (83.3%)** and first-call direct answers from **14/24** to **17/24**.
  * Lookups recovering an omitted annotated fact dropped from **10 to 4 (-60%)**.
  * Final accuracy tied at **24/24**, with **5.1%** fewer total tokens (concentrated in one Cargo question).

---

## Repository Structure

```text
.
├── agentip/                          # Python standard-library ReAct agent & continuation runtimes
├── experiments/                      # Experiment runners, replay auditors, and unit tests
├── scripts/                          # Analysis and comparison utilities
├── tests/                            # Core runtime test suite
├── examples/                         # Minimal reproducible task examples
├── docs/
│   └── Concord-等预算对照实验-20261202.md
├── runs/                             # Frozen experiment archives
│   ├── concord-natural-reread-20261124/
│   ├── concord-closing-20261123-v2/
│   ├── concord-tree-scope-followup-20261111-v1/
│   └── concord-equal-budget-20261202-v2/
└── config.example.toml               # Template for local OpenAI-compatible API settings
```

---

## Quick Verification

1. **Configuration**: copy `config.example.toml` to `config.local.toml` (ignored by Git) if running live model evaluations.
2. **Run unit tests**:
   ```bash
   python3 -m unittest discover -s tests
   ```
3. **Inspect frozen experiment archives**:
   * Inherited-history selector snapshot & results: `runs/concord-natural-reread-20261124/` (`code_snapshot/reread_cost.py`, `plan.json`, `comparison.json`, `preflight.json`)
   * Equal-budget head-to-head archive: `runs/concord-equal-budget-20261202-v2/` (`questions.json`, `paired-analysis.json`, `paired-tasks.csv`)
