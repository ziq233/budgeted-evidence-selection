import ast
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time

from ..environment import child_environment, workspace_path


HISTORY_LIMIT = 12
MAX_FILES = 64
MAX_SCRIPTS = 12


def recent_calls(messages, limit=HISTORY_LIMIT):
    if limit <= 0:
        raise ValueError("history limit must be positive")
    calls, results = [], {}
    for message in messages:
        if message["role"] == "assistant":
            calls.extend(message.get("tool_calls") or [])
        elif message["role"] == "tool":
            results[message["tool_call_id"]] = json.loads(message["content"])
    return [(call, results[call["id"]]) for call in calls[-limit:] if call["id"] in results], len(calls)


def python_arguments(argv):
    if not argv or not re.fullmatch(r"python(?:\d+(?:\.\d+)?)?", Path(argv[0]).name):
        return None
    args = argv[1:]
    while args and args[0] in ("-u", "-B", "-I", "-s", "-E"):
        args = args[1:]
    return args


def parse_script(source, label):
    """Extract candidates, not a proof of all runtime dependencies. Never execute source."""
    info = {"script": label, "modules": [], "inputs": [], "outputs": [], "unknown": []}
    try:
        tree = ast.parse(source, filename=label)
    except SyntaxError as error:
        info["unknown"].append(f"syntax_error:{error.lineno}:{error.msg}")
        return info
    modules, reads, writes = set(), set(), set()
    path_names = {"Path"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                info["unknown"].append(f"relative_import:{node.lineno}")
            elif node.module:
                modules.add(node.module.split(".")[0])
                if node.module == "pathlib":
                    path_names.update(alias.asname or alias.name for alias in node.names if alias.name == "Path")

    def literal(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.Call) and len(node.args) == 1 and (
            isinstance(node.func, ast.Name) and node.func.id in path_names
            or isinstance(node.func, ast.Attribute) and node.func.attr == "Path"
        ):
            return literal(node.args[0])
        return None

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and (
            (node.value.id == "sys" and node.attr == "argv") or
            (node.value.id == "os" and node.attr == "environ")
        ):
            info["unknown"].append(f"argument_or_environment_dependency:{node.lineno}")
        if not isinstance(node, ast.Call):
            continue
        name = node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", "")
        if name in ("__import__", "import_module", "exec", "eval"):
            info["unknown"].append(f"dynamic_code_or_import:{node.lineno}")
        if name in ("getenv", "chdir", "system", "Popen", "run", "check_call", "check_output"):
            info["unknown"].append(f"external_state_or_process:{node.lineno}")
        if name not in ("open", "read_text", "read_bytes", "write_text", "write_bytes"):
            continue
        if isinstance(node.func, ast.Name):
            file_node = node.args[0] if node.args else next((k.value for k in node.keywords if k.arg == "file"), None)
            mode_node = node.args[1] if len(node.args) > 1 else None
        else:
            file_node = node.func.value
            mode_node = node.args[0] if name == "open" and node.args else None
        mode_node = next((k.value for k in node.keywords if k.arg == "mode"), mode_node)
        mode = literal(mode_node) if mode_node is not None else "r"
        path = literal(file_node)
        if path is None or (name == "open" and mode is None):
            info["unknown"].append(f"dynamic_file_access:{node.lineno}")
            continue
        if name.startswith("write_") or (name == "open" and any(flag in mode for flag in "wax+")):
            writes.add(path)
        if name.startswith("read_") or (name == "open" and ("r" in mode or "+" in mode)):
            reads.add(path)
    if modules & {"socket", "requests", "urllib", "http", "subprocess", "ctypes"}:
        info["unknown"].append("network_native_or_subprocess_dependencies")
    info.update(modules=sorted(modules), inputs=sorted(reads), outputs=sorted(writes))
    info["unknown"] = sorted(set(info["unknown"]))
    return info


def requirements(messages, workspace: Path, limit=HISTORY_LIMIT):
    calls, total = recent_calls(messages, limit)
    plan = {"version": 1, "history_limit": limit, "history_total": total,
            "call_ids": [call["id"] for call, _ in calls], "python_required": False,
            "modules": [], "commands": [], "files": [], "steps": {}, "unknown": []}
    files, modules, commands = set(), set(), set()

    def add_file(name):
        try:
            path = workspace_path(workspace, name)
        except ValueError:
            plan["unknown"].append("file_outside_scope:" + str(name))
            return None
        relative = str(path.relative_to(workspace.resolve()))
        files.add(relative)
        if len(files) > MAX_FILES:
            raise ValueError(f"3E 文件检查项超过 {MAX_FILES}，请缩小近期调用范围")
        return relative

    def add_script(name, source=None):
        if name in plan["steps"]:
            return plan["steps"][name]
        if len(plan["steps"]) >= MAX_SCRIPTS:
            raise ValueError(f"3E 脚本数超过 {MAX_SCRIPTS}")
        if source is None:
            relative = add_file(name)
            if relative is None:
                return None
            path = workspace_path(workspace, relative)
            if not path.is_file():
                plan["unknown"].append("script_missing:" + relative)
                return None
            if path.stat().st_size > 200_000:
                raise ValueError("3E 脚本超过 200 KB: " + relative)
            source = path.read_text(encoding="utf-8")
        step = parse_script(source, name)
        step["observed_success"] = False
        step["invocations"] = []
        step["source_files"] = [] if name.startswith("inline:") else [name]
        step["inputs"] = [p for p in (add_file(p) for p in step["inputs"]) if p is not None]
        step["outputs"] = [p for p in (add_file(p) for p in step["outputs"]) if p is not None]
        plan["steps"][name] = step
        plan["python_required"] = True
        for module in list(step["modules"]):
            local = [module + ".py", module + "/__init__.py"]
            found = next((p for p in local if workspace_path(workspace, p).is_file()), None)
            if found:
                add_file(found)
                step["source_files"].append(found)
                step["unknown"].append("local_import_requires_review:" + found)
                step["modules"].remove(module)
            else:
                modules.add(module)
        return step

    for call, result in calls:
        function = call["function"]
        args = json.loads(function["arguments"])
        if function["name"] in ("read_file", "write_file"):
            path = add_file(args["path"])
            if path and path.endswith(".py"):
                add_script(path)
        elif function["name"] == "run_command":
            argv = args["argv"]
            py_args = python_arguments(argv)
            if py_args is not None:
                plan["python_required"] = True
                step = None
                if py_args and py_args[0] == "-c" and len(py_args) > 1:
                    step = add_script("inline:" + call["id"], py_args[1])
                elif py_args and py_args[0] == "-m" and len(py_args) > 1:
                    modules.add(py_args[1].split(".")[0])
                    plan["unknown"].append("module_execution_dependencies:" + py_args[1])
                elif py_args and not py_args[0].startswith("-"):
                    path = add_file(py_args[0])
                    if path:
                        step = add_script(path)
                else:
                    plan["unknown"].append("unsupported_python_command:" + call["id"])
                if step:
                    step["observed_success"] |= result["ok"]
                    step["invocations"].append({"call_id": call["id"], "argv": argv})
            elif argv:
                commands.add(argv[0])
                if Path(argv[0]).name not in ("ls", "pwd", "which"):
                    plan["unknown"].append("opaque_command:" + call["id"])
    plan.update(files=sorted(files), modules=sorted(modules), commands=sorted(commands),
                unknown=sorted(set(plan["unknown"])))
    return plan


PROBE = r'''
import importlib.metadata as md
import importlib.util
import json, platform, shutil, sys
query = json.loads(sys.argv[1])
aliases = {"PIL": "Pillow", "sklearn": "scikit-learn", "yaml": "PyYAML", "cv2": "opencv-python"}
modules = {}
for name in query["modules"]:
    spec = importlib.util.find_spec(name)
    standard = name in sys.stdlib_module_names or name in sys.builtin_module_names
    version = None
    distribution = None
    if spec is not None and not standard:
        candidate = aliases.get(name, name)
        try:
            version = md.version(candidate)
            distribution = candidate
        except md.PackageNotFoundError:
            pass
    modules[name] = {"discoverable": spec is not None, "stdlib": standard,
                     "distribution": distribution, "version": version}
print(json.dumps({"python": {"executable": sys.executable, "version": platform.python_version(),
                              "prefix": sys.prefix, "os": platform.system(), "machine": platform.machine()},
                  "modules": modules, "commands": {name: shutil.which(name) for name in query["commands"]}}))
'''


def detect(plan, python: Path, workspace: Path):
    started = time.perf_counter()
    if len(plan["files"]) > MAX_FILES:
        raise ValueError(f"3E 合并后文件检查项超过 {MAX_FILES}")
    # One target-interpreter probe, restricted to requested module/command names.
    output = subprocess.run([str(python), "-c", PROBE, json.dumps(plan)], cwd=workspace,
                            env=child_environment(python, workspace), text=True,
                            capture_output=True, timeout=30)
    if output.returncode != 0 or output.stderr.strip():
        raise RuntimeError(f"3E 环境探测失败 ({output.returncode}): {output.stderr}")
    facts = json.loads(output.stdout)
    if Path(facts["python"]["prefix"]) != python.parent.parent:
        raise RuntimeError("3E 探测未使用指定虚拟环境")
    facts["cwd"] = str(workspace.resolve())
    facts["files"] = {}
    for name in plan["files"]:
        path = workspace_path(workspace, name)
        if path.is_file():
            with path.open("rb") as handle:
                digest = hashlib.file_digest(handle, "sha256").hexdigest()
            facts["files"][name] = {"exists": True, "sha256": digest, "bytes": path.stat().st_size}
        elif path.exists():
            raise ValueError("3E 文件目标实际为目录: " + name)
        else:
            facts["files"][name] = {"exists": False}
    return {"facts": facts, "duration_seconds": time.perf_counter() - started,
            "probe_processes": 1, "module_queries": len(plan["modules"]), "file_queries": len(plan["files"])}
