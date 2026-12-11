"""Serialize diagnostic line intervals consistently for strict live-versus-disk comparison."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import argparse

from . import reread_eval as evaluation


def run_cell(folder):
    original = evaluation.run_trial
    def with_json_intervals(*args):
        result, records = original(*args)
        for record in records:
            for field in ("observed","hidden","last_observation"):
                record[field] = {source:[list(pair) for pair in pairs]
                                 for source,pairs in record[field].items()}
        return result, records
    with patch.object(evaluation,"run_trial",with_json_intervals):
        evaluation.cell(folder)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    cli.add_argument("subset")
    args = cli.parse_args()
    out = args.out.resolve()
    keys = [k for k in evaluation.N.load(out/"plan.json")["cells"]
            if k==args.subset or k.startswith(args.subset+"/")]
    if not keys:
        raise ValueError("No cells in subset")
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(run_cell,[out/key for key in keys]))
