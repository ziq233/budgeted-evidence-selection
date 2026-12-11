import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

from .config import ROOT


def interpreter(environment: str) -> Path:
    if environment not in ("a", "b"):
        raise ValueError("环境只能是 a 或 b")
    # 不 resolve 二进制符号链接，否则会丢失虚拟环境身份。
    path = ROOT / f".venv-{environment}" / "bin" / "python"
    if not path.is_file():
        raise FileNotFoundError(f"虚拟环境解释器不存在: {path}")
    return path


def child_environment(python: Path, workspace: Path):
    # 不向工具子进程传递 API Key、PYTHONPATH 或外部虚拟环境配置。
    env = {key: os.environ[key] for key in ("HOME", "LANG", "LC_ALL", "TZ", "TMPDIR")
           if key in os.environ}
    env.update({"PATH": str(python.parent) + os.pathsep + os.defpath,
                "VIRTUAL_ENV": str(python.parent.parent), "PYTHONNOUSERSITE": "1",
                "MPLCONFIGDIR": str(workspace / ".cache" / "matplotlib"),
                "XDG_CACHE_HOME": str(workspace / ".cache"), "MPLBACKEND": "Agg"})
    return env


def workspace_path(workspace: Path, relative: str) -> Path:
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        raise ValueError("文件路径必须是工作目录内的相对路径")
    path = (workspace / relative).resolve()
    if not path.is_relative_to(workspace.resolve()):
        raise ValueError("文件路径越出了实验工作目录")
    return path


PROBE = '''
import importlib.metadata
import json
import os
import platform
import sys
packages = {}
for name in json.loads(sys.argv[1]):
    try:
        packages[name] = {"installed": True, "version": importlib.metadata.version(name)}
    except importlib.metadata.PackageNotFoundError:
        packages[name] = {"installed": False, "version": None}
print(json.dumps({"python_executable": sys.executable, "python_version": platform.python_version(),
                 "prefix": sys.prefix, "base_prefix": sys.base_prefix,
                 "os": platform.system(), "machine": platform.machine(),
                 "cwd": os.getcwd(), "packages": packages}))
'''


def snapshot(python: Path, workspace: Path, packages: list[str], paths: list[str]):
    started = time.perf_counter()
    result = subprocess.run(
        [str(python), "-c", PROBE, json.dumps(packages)], cwd=workspace,
        env=child_environment(python, workspace), capture_output=True, text=True, timeout=30,
    )
    if result.returncode != 0:
        raise RuntimeError(f"环境检测失败 ({result.returncode}): {result.stderr}")
    if result.stderr.strip():
        raise RuntimeError("环境检测产生了异常 stderr: " + result.stderr)
    facts = json.loads(result.stdout)
    if Path(facts["prefix"]) != python.parent.parent:
        raise RuntimeError("检测实际执行的 Python 不属于指定虚拟环境")
    facts["files"] = {}
    for name in paths:
        path = workspace_path(workspace, name)
        if path.is_file():
            with path.open("rb") as handle:
                digest = hashlib.file_digest(handle, "sha256").hexdigest()
            facts["files"][name] = {"exists": True, "sha256": digest, "bytes": path.stat().st_size}
        elif path.exists():
            raise ValueError(f"需要检测的文件实际是目录: {name}")
        else:
            facts["files"][name] = {"exists": False}
    return {"facts": facts, "duration_seconds": time.perf_counter() - started}


def difference(before, after):
    changes = {}
    for name in sorted(before.keys() | after.keys()):
        old, new = before.get(name), after.get(name)
        if old != new:
            changes[name] = {"before": old, "after": new}
    return changes
