import json
from pathlib import Path
import subprocess
import time

from .environment import child_environment, workspace_path


def reject_package_mutation(argv):
    """Enforce the experiment's no-install rule for direct package commands.

    This is not a security sandbox for arbitrary Python or shell programs.
    Independent trial environments and post-run inventories provide a second
    check against cross-trial contamination.
    """
    name = Path(argv[0]).name
    pip_args = None
    if name in ("pip", "pip3") or name.startswith("pip3."):
        pip_args = argv[1:]
    elif name.startswith("python") and "-m" in argv:
        module_index = argv.index("-m") + 1
        if module_index < len(argv) and argv[module_index] == "pip":
            pip_args = argv[module_index + 1:]
    if pip_args is not None:
        # Installation dry-runs still fetch package metadata and are outside
        # this experiment's allowed operations, even when no files are changed.
        if not pip_args or pip_args[0] not in ("list", "show", "check", "--version", "-V", "help"):
            raise ValueError("本实验禁止安装、卸载或修改依赖；仅允许 pip list/show/check/--version/help")
    if name in ("uv", "conda", "mamba", "micromamba", "poetry", "brew", "apt", "apt-get", "yum", "dnf"):
        raise ValueError("本实验禁止通过包管理器修改执行环境")


def schema(name, description, properties):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties,
                       "required": list(properties), "additionalProperties": False},
    }}


TOOL_SCHEMAS = [
    schema("read_file", "读取工作目录内的 UTF-8 文本文件，路径必须相对工作目录。",
           {"path": {"type": "string"}}),
    schema("write_file", "写入工作目录内的 UTF-8 文本文件；写入同名文件会覆盖。",
           {"path": {"type": "string"}, "content": {"type": "string"}}),
    schema("run_command", "在当前实验环境执行命令。argv 是参数数组，不解析 shell；"
           "使用 python 或 python3 调用当前虚拟环境。完整返回 stdout、stderr、退出码。",
           {"argv": {"type": "array", "items": {"type": "string"}, "minItems": 1}}),
]


class ToolExecutor:
    def __init__(self, python: Path, workspace: Path, timeout_seconds: int):
        self.python = python
        self.workspace = workspace.resolve()
        self.timeout_seconds = timeout_seconds

    def read_file(self, path):
        target = workspace_path(self.workspace, path)
        if target.stat().st_size > 200_000:
            raise ValueError("文件超过 200 KB，请用命令按需处理")
        return {"content": target.read_text(encoding="utf-8")}

    def write_file(self, path, content):
        if not isinstance(content, str):
            raise ValueError("content 必须是字符串")
        target = workspace_path(self.workspace, path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return {"path": path, "bytes": target.stat().st_size}

    def run_command(self, argv):
        if (not isinstance(argv, list) or not argv
                or any(not isinstance(arg, str) for arg in argv)):
            raise ValueError("argv 必须是非空字符串数组")
        reject_package_mutation(argv)
        actual = list(argv)
        if actual[0] in ("python", "python3"):
            actual[0] = str(self.python)
        elif actual[0] in ("pip", "pip3"):
            actual = [str(self.python), "-m", "pip", *actual[1:]]
        result = subprocess.run(actual, cwd=self.workspace,
                                env=child_environment(self.python, self.workspace),
                                capture_output=True, text=True, timeout=self.timeout_seconds)
        return {"exit_code": result.returncode, "stdout": result.stdout,
                "stderr": result.stderr, "executed_argv": actual}

    def execute(self, call):
        started = time.perf_counter()
        try:
            name = call["function"]["name"]
            methods = {"read_file": self.read_file, "write_file": self.write_file,
                       "run_command": self.run_command}
            if name not in methods:
                raise ValueError("未知工具: " + name)
            arguments = json.loads(call["function"]["arguments"])
            if not isinstance(arguments, dict):
                raise ValueError("工具参数必须是 JSON 对象")
            output = methods[name](**arguments)
            success = output.get("exit_code", 0) == 0
            result = {"ok": success, **output}
        except (OSError, ValueError, TypeError, subprocess.TimeoutExpired) as error:
            result = {"ok": False, "error_type": type(error).__name__, "error": str(error)}
            if isinstance(error, subprocess.TimeoutExpired):
                for key, value in (("stdout", error.stdout), ("stderr", error.stderr)):
                    result[key] = value.decode("utf-8", errors="replace") if isinstance(value, bytes) else value
        result["duration_seconds"] = time.perf_counter() - started
        return result
