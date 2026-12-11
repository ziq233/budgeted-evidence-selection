"""Read-only, zero-model-call checker for an existing Recorder checkpoint."""
import argparse
import json
from pathlib import Path

from experiments.session_revalidation.budget_selection import POLICIES, revalidate_budget


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--index', type=Path, required=True)
    parser.add_argument('--policy', choices=sorted(POLICIES), required=True)
    parser.add_argument('--file-budget', type=int, required=True)
    parser.add_argument('--window', type=int, default=8)
    args = parser.parse_args()
    result = revalidate_budget(args.workspace, args.index, args.policy, args.file_budget, args.window)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
