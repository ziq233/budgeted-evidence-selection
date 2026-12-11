import json
from pathlib import Path
import re
import shutil
import time
from datetime import datetime, timezone

from .config import Config, ROOT
from .environment import difference, snapshot, workspace_path
from .model import ModelClient, assistant_message
from .tools import TOOL_SCHEMAS, ToolExecutor
from .eee.detector import requirements, detect
from .eee.analysis import analyze, compare_facts, scope
from .eee.protocol import encode, encode_facts


SYSTEM_PROMPT = """你是一个执行本地科研实验任务的 Agent。
通过 read_file、write_file、run_command 完成任务。文件路径相对当前工作目录。
每次响应最多调用一个工具；使用接口的 tool_calls 字段，不要在正文输出 XML 工具调用标记。
用 python 或 python3 执行当前实验环境的 Python，禁止切回旧解释器来绕过环境变化。
先查看相关文件，再逐步执行。每个阶段单独执行并保存中间结果，便于在工具轮次边界暂停。
工具失败时保留原始错误并分析原因，不得伪造成功、静默降级或改用与任务要求不符的实现。
不要读取工作目录之外的文件或密钥，不要删除文件，不要自行安装或卸载依赖。
最终明确说明已完成和未完成的内容；没有实际生成的文件不能宣称已完成。
"""


def timestamp():
    return datetime.now(timezone.utc).isoformat()


class Experiment:
    def __init__(self, config: Config, runs: Path = ROOT / "runs", client=None):
        self.config = config
        self.runs = runs
        self.client = client if client is not None else ModelClient(config)

    def folder(self, name: str):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name):
            raise ValueError("实验名只能包含字母、数字、下划线、连字符，且不能超过 64 字符")
        return self.runs / name

    def clean(self, value):
        return json.loads(self.config.redact(json.dumps(value, ensure_ascii=False)))

    def save(self, folder, state):
        temp = folder / "checkpoint.tmp"
        temp.write_text(json.dumps(self.clean(state), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temp.replace(folder / "checkpoint.json")

    def event(self, folder, kind, **values):
        event = self.clean({"timestamp": timestamp(), "kind": kind, **values})
        with (folder / "events.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")

    def start(self, name, python, task, inputs, pause_after_file=None, pause_after_rounds=None,
              capture_requirements=False):
        folder = self.folder(name)
        self.config.require_model()
        if len({source.name for source in inputs}) != len(inputs):
            raise ValueError("输入文件不能重名")
        for source in inputs:
            if not source.is_file():
                raise FileNotFoundError(source)
        workspace = folder / "workspace"
        if pause_after_file:
            workspace_path(workspace, pause_after_file)
            if pause_after_file in {source.name for source in inputs}:
                raise ValueError("暂停文件不能是已有的输入文件")
        folder.mkdir(parents=True, exist_ok=False)
        workspace.mkdir()
        for source in inputs:
            shutil.copy2(source, workspace / source.name)
        state = {
            "version": 1, "status": "created", "model": self.config.public_model(),
            "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": task}],
            "tracked_files": sorted({source.name for source in inputs} | ({pause_after_file} if pause_after_file else set())),
            "packages": self.config.packages, "segments": [], "capture_requirements": capture_requirements,
        }
        self.save(folder, state)
        return self.run(folder, state, python, "start", pause_after_file, pause_after_rounds)

    def resume(self, name, python, mode, pause_after_file=None, pause_after_rounds=None):
        folder = self.folder(name)
        state = json.loads((folder / "checkpoint.json").read_text(encoding="utf-8"))
        if state["status"] != "paused":
            raise ValueError("只允许继续已明确暂停的实验；当前状态: " + state["status"])
        if state["model"] != self.config.public_model() or state["packages"] != self.config.packages:
            raise ValueError("模型配置或检测包清单已变化，请恢复原配置或新建实验")
        if mode not in ("baseline", "checked", "facts", "eee"):
            raise ValueError("恢复模式必须是 baseline、checked、facts 或 eee")
        if mode in ("facts", "eee") and "eee_checkpoint" not in state:
            raise ValueError("该检查点没有 3E 记录，请从 start --capture-requirements 创建新实验")
        if pause_after_file:
            workspace_path(folder / "workspace", pause_after_file)
        return self.run(folder, state, python, mode, pause_after_file, pause_after_rounds)

    def run(self, folder, state, python, mode, pause_after_file, pause_after_rounds):
        started = time.perf_counter()
        workspace = folder / "workspace"
        executor = ToolExecutor(python, workspace, self.config.command_timeout_seconds)
        segment = {"mode": mode, "python": str(python), "model_calls": 0,
                   "tool_calls": 0, "failed_tool_calls": 0, "checker_seconds": 0.0,
                   "started_at": timestamp()}
        state["segments"].append(segment)
        state["status"] = "running"
        self.save(folder, state)
        self.event(folder, "segment_started", mode=mode, python=str(python))
        try:
            if mode == "start":
                initial = snapshot(python, workspace, state["packages"], state["tracked_files"])
                segment["checker_seconds"] += initial["duration_seconds"]
                state["environment"] = initial["facts"]
                self.event(folder, "initial_environment", **initial)
            else:
                notice = "任务已恢复，执行环境可能发生变化。保留此前任务进度，请在当前环境继续任务。"
                if mode == "checked":
                    current = snapshot(python, workspace, state["packages"], state["tracked_files"])
                    segment["checker_seconds"] += current["duration_seconds"]
                    changes = difference(state["environment"], current["facts"])
                    self.event(folder, "environment_check", changes=changes, **current)
                    notice += "\n以下是程序实测的当前环境和差异；包版本变化不等同于已证实不兼容。\n"
                    notice += json.dumps({"current": current["facts"], "changes": changes}, ensure_ascii=False)
                elif mode in ("facts", "eee"):
                    check_started = time.perf_counter()
                    previous = state["eee_checkpoint"]
                    plan = requirements(state["messages"], workspace)
                    # Keep previously observed dependencies in scope if a script has changed.
                    query = dict(plan)
                    for key in ("files", "modules", "commands"):
                        query[key] = sorted(set(plan[key]) | set(previous["plan"][key]))
                    current = detect(query, python, workspace)
                    if mode == "eee":
                        impact = analyze(previous["plan"], plan, previous["observation"]["facts"], current["facts"])
                        protocol = encode(impact, current["facts"])
                    else:
                        impact = None
                        delta = compare_facts(previous["observation"]["facts"], current["facts"])
                        protocol = encode_facts(delta, current["facts"], scope(plan))
                    elapsed = time.perf_counter() - check_started
                    segment["checker_seconds"] += elapsed
                    self.event(folder, "eee_check" if mode == "eee" else "facts_check",
                               plan=plan, observation=current, analysis=impact,
                               protocol=protocol, protocol_chars=len(protocol), duration_seconds=elapsed,
                               analyzer_model_calls=0)
                    notice += "\n" + protocol
                state["messages"].append({"role": "user", "content": notice})
            self.save(folder, state)
            for round_index in range(self.config.max_rounds):
                model_started = time.perf_counter()
                segment["model_calls"] += 1
                body = self.client.complete(state["messages"], TOOL_SCHEMAS)
                self.event(folder, "model_response", duration_seconds=time.perf_counter() - model_started,
                           usage=body.get("usage"), response=body)
                message = self.clean(assistant_message(body))
                state["messages"].append(message)
                self.save(folder, state)
                calls = message.get("tool_calls") or []
                if not calls:
                    state["status"] = "finished"
                    (folder / "answer.md").write_text(message["content"] + "\n", encoding="utf-8")
                    break
                for call in calls:
                    # 先记录即将发生的调用；异常中断后不自动重放可能有写入副作用的调用。
                    self.event(folder, "tool_started", call=call, python=str(python))
                    result = self.clean(executor.execute(call))
                    segment["tool_calls"] += 1
                    segment["failed_tool_calls"] += int(not result["ok"])
                    self.event(folder, "tool_result", call=call, result=result,
                               segment_elapsed_seconds=time.perf_counter() - started)
                    state["messages"].append({"role": "tool", "tool_call_id": call["id"],
                                              "content": json.dumps(result, ensure_ascii=False)})
                    if result["ok"] and call["function"]["name"] in ("read_file", "write_file"):
                        path = json.loads(call["function"]["arguments"])["path"]
                        if path not in state["tracked_files"]:
                            state["tracked_files"].append(path)
                    self.save(folder, state)
                    print(f"{call['function']['name']}: {'ok' if result['ok'] else 'ERROR'}", flush=True)
                file_reached = pause_after_file and workspace_path(workspace, pause_after_file).is_file()
                rounds_reached = pause_after_rounds and round_index + 1 >= pause_after_rounds
                if file_reached or rounds_reached:
                    before_pause = snapshot(python, workspace, state["packages"], state["tracked_files"])
                    segment["checker_seconds"] += before_pause["duration_seconds"]
                    state["environment"] = before_pause["facts"]
                    self.event(folder, "checkpoint_environment", **before_pause)
                    if state.get("capture_requirements"):
                        capture_started = time.perf_counter()
                        plan = requirements(state["messages"], workspace)
                        observation = detect(plan, python, workspace)
                        checkpoint = {"plan": plan, "observation": observation,
                                      "duration_seconds": time.perf_counter() - capture_started}
                        state["eee_checkpoint"] = checkpoint
                        segment["checker_seconds"] += checkpoint["duration_seconds"]
                        self.event(folder, "eee_checkpoint", **checkpoint)
                    state["status"] = "paused"
                    break
            else:
                raise RuntimeError(f"达到 {self.config.max_rounds} 轮限制，模型尚未结束；请查看执行日志")
        except Exception as error:
            state["status"] = "failed"
            self.event(folder, "error", error_type=type(error).__name__, error=self.config.redact(str(error)))
            raise
        finally:
            segment["elapsed_seconds"] = time.perf_counter() - started
            segment["status"] = state["status"]
            self.save(folder, state)
        self.event(folder, "segment_ended", segment=segment)
        return {"status": state["status"], "folder": str(folder), "segment": segment}


def fork_run(runs: Path, source: str, target: str):
    for name in (source, target):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name):
            raise ValueError("实验名格式不正确")
    original, destination = runs / source, runs / target
    state = json.loads((original / "checkpoint.json").read_text(encoding="utf-8"))
    if state["status"] != "paused":
        raise ValueError("只能复制暂停状态的实验")
    # 不覆盖现有目录，保留已有实验和输出。
    shutil.copytree(original, destination, symlinks=True)
    return {"source": str(original), "target": str(destination), "status": "paused"}
