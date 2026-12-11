"""Run the frozen original tasks serially in fresh native processes."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from experiments.concord_gaia_audit_20261029.run import verify


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=12)
    args = parser.parse_args()
    output = args.output.resolve()
    _, protocol = verify(output)
    if not 0 <= args.start < args.stop <= len(protocol["tasks"]):
        parser.error("Invalid frozen task index interval")
    for index in range(args.start, args.stop):
        with (output / f"console-{index:02d}.log").open("x") as console:
            code = subprocess.run([
                sys.executable, "-m", "experiments.concord_gaia_audit_20261029.run",
                "run", "--output", str(output), "--index", str(index),
            ], stdout=console, stderr=subprocess.STDOUT).returncode
        task_id = protocol["tasks"][index]["id"]
        directory = output / f"{index:02d}-{task_id}"
        result_path, usage_path = directory / "result.json", directory / "usage.json"
        result = json.loads(result_path.read_text()) if result_path.exists() else None
        usage = json.loads(usage_path.read_text()) if usage_path.exists() else None
        print(json.dumps({
            "index": index, "exit_code": code,
            "status": result["status"] if result else "missing_result",
            "success": result.get("native_result", {}).get("success") if result else None,
            "requests": usage["attempts"] if usage else None,
            "tokens": usage["total_tokens"] if usage else None,
        }), flush=True)
        if code != 0:
            raise SystemExit(code)


if __name__ == "__main__":
    main()
