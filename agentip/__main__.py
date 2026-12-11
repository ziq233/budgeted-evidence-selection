import argparse
import json
from pathlib import Path

from .config import ROOT, load_config
from .environment import interpreter, snapshot
from .runtime import Experiment, fork_run


def positive(value):
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("必须为正整数")
    return result


def main():
    parser = argparse.ArgumentParser(description="AgentIP：Python 环境切换与 Agent 任务续接实验")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check-config", help="检查模型配置，不发送 API 请求")
    inspect = sub.add_parser("inspect", help="实测指定环境，不需要 API Key")
    inspect.add_argument("--env", choices=["a", "b"], required=True)
    fork = sub.add_parser("fork", help="复制一个暂停点，用于同起点对照实验")
    fork.add_argument("--from-run", required=True)
    fork.add_argument("--run", required=True)
    for command in ("start", "resume"):
        cmd = sub.add_parser(command)
        cmd.add_argument("--run", required=True)
        cmd.add_argument("--env", choices=["a", "b"], required=True)
        cmd.add_argument("--pause-after-file")
        cmd.add_argument("--pause-after-rounds", type=positive)
        if command == "start":
            cmd.add_argument("--task-file", type=Path, default=ROOT / "examples" / "task.md")
            cmd.add_argument("--input", type=Path, action="append")
            cmd.add_argument("--capture-requirements", action="store_true",
                             help="暂停时从近期调用提取并记录 3E 依赖，供 eee 模式续接")
        else:
            cmd.add_argument("--mode", choices=["baseline", "checked", "facts", "eee"], required=True)
    args = parser.parse_args()
    config = load_config()
    if args.command == "check-config":
        config.require_model()
        print("模型配置完整（未发送请求，API Key 不输出）。")
        return
    if args.command == "fork":
        result = fork_run(ROOT / "runs", args.from_run, args.run)
    elif args.command == "inspect":
        result = snapshot(interpreter(args.env), ROOT, config.packages, [])
    else:
        experiment = Experiment(config)
        common = {"name": args.run, "python": interpreter(args.env),
                  "pause_after_file": args.pause_after_file, "pause_after_rounds": args.pause_after_rounds}
        if args.command == "start":
            result = experiment.start(**common, task=args.task_file.read_text(encoding="utf-8"),
                                      inputs=args.input if args.input is not None else [ROOT / "examples" / "sales.csv"],
                                      capture_requirements=args.capture_requirements)
        else:
            result = experiment.resume(**common, mode=args.mode)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
