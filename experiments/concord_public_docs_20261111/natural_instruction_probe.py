"""Randomized four-condition repeat, changing only the prior-read instruction in the new conditions."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random

from . import natural_evidence_probe as probe, reread_eval as e


ORIGINAL = "Search or read before answering."
REUSE = ("Earlier tool results count as a read. If they contain enough evidence, answer now. "
         "Otherwise search or read before answering.")


def prepare(out, parent):
    old_plan, old_cases = probe.inputs(parent)
    cases, keys = {}, []
    for name, old in old_cases.items():
        cases[name] = {**old, "messages": {}}
        for arm, wire in old["messages"].items():
            if wire[0]["role"] != "system" or wire[0]["content"].count(ORIGINAL) != 1:
                raise ValueError("Unexpected source instruction")
            cases[name]["messages"]["original_"+arm] = wire
            reuse = [dict(message) for message in wire]
            reuse[0]["content"] = reuse[0]["content"].replace(ORIGINAL, REUSE)
            cases[name]["messages"]["reuse_"+arm] = reuse
            for rule in ("original", "reuse"):
                for model in old_plan["models"]:
                    for rep in (1, 2):
                        keys.append(f"{model}/{rep}/{name}/{rule}_{arm}")
    Random(241125).shuffle(keys)
    out.mkdir(parents=True, exist_ok=False)
    e.N.save(out/"cases.json", cases)
    e.N.save(out/"plan.json", {**old_plan, "cells": keys, "seed": 241125, "parent_plan": e.N.sha(parent/"plan.json"),
        "cases_sha256": e.N.sha(out/"cases.json"), "instruction_code_sha256": e.N.sha(__file__),
        "original": ORIGINAL, "reuse": REUSE,
        "design": "Exploratory four-cell crossed replication after first probe. New live calls in all four arms, "
                  "shuffled together; no reuse of older model responses. Same five selected cases, two bounded "
                  "repetitions on each model, and original correct-on-next-decision endpoint. "
                  "Compare instruction effect with and without restored evidence."})
    print(len(keys), "new first decisions planned")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare","live","audit"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--parent", type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    if args.command == "prepare":
        prepare(out, args.parent)
    else:
        plan, _ = probe.inputs(out)
        if e.N.sha(__file__) != plan["instruction_code_sha256"]:
            raise ValueError("Frozen instruction study differs")
        if args.command == "live":
            with ProcessPoolExecutor(max_workers=3) as pool:
                list(pool.map(probe.live_cell, [(out, k) for k in plan["cells"]]))
        else:
            probe.audit(out)
