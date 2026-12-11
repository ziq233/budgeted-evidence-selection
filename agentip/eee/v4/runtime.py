"""V4 module-discovery probe excludes workspace imports; business calls are unchanged."""
import json
from pathlib import Path
import re
import subprocess

from ...environment import child_environment
from ..detector import PROBE


def runtime_facts(modules, python, workspace):
    if len(modules) > 64 or any(not re.fullmatch(r'[A-Za-z_]\w*', name) for name in modules):
        raise ValueError('V4 runtime probe requires at most 64 top-level module names')
    query = {'files': [], 'modules': modules, 'commands': []}
    # This is the one declared probe mode, not an error-triggered retry or alternate business runtime.
    output = subprocess.run([str(python), '-I', '-c', PROBE, json.dumps(query)], cwd=workspace,
        env=child_environment(python, workspace), text=True, capture_output=True, timeout=30)
    if output.returncode != 0 or output.stderr.strip():
        raise RuntimeError(f'V4 isolated environment probe failed ({output.returncode}): {output.stderr}')
    facts = json.loads(output.stdout)
    if Path(facts['python']['prefix']) != python.parent.parent:
        raise RuntimeError('V4 probe did not use the declared virtual environment')
    facts.update(cwd=str(workspace.resolve()), files={},
        probe_scope='Isolated interpreter and installed/standard module discovery; workspace imports and compatibility unproven')
    return facts
