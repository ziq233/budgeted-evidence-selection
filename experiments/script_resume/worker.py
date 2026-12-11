"""Child runner for reviewed, hash-approved standard-library-only scripts.

This is an observation boundary for trusted scripts, NOT a security sandbox for
hostile Python/native code. It audits file opens and refuses additional process,
network, directory enumeration and destructive filesystem operations. Scripts
may write ordinary files inside their disposable experiment workspace.
"""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import sys
import sysconfig

MAX_FILE = 2 * 1024 * 1024
MAX_BYTES = 64 * 1024 * 1024


def main():
    workspace, script, approved = Path(sys.argv[1]).resolve(), sys.argv[2], sys.argv[3]
    if Path.cwd().resolve() != workspace:
        raise ValueError('worker must run in its declared workspace')
    stdlib = Path(sysconfig.get_path('stdlib')).resolve()
    reads, writes, external, directories = {}, set(), {}, {}
    active, internal = False, False
    cost = {'project_read_events': 0, 'project_write_events': 0,
            'fingerprint_reads': 0, 'fingerprint_bytes': 0, 'external_read_events': 0,
            'stdlib_directory_entries': 0}

    def fingerprint(path):
        nonlocal internal
        previous, internal = internal, True
        try:
            if not path.exists():
                return {'exists': False}
            st = path.lstat()
            if not stat.S_ISREG(st.st_mode) or st.st_size > MAX_FILE:
                raise ValueError('only bounded regular files can be observed')
            body = path.read_bytes()
            cost['fingerprint_reads'] += 1
            cost['fingerprint_bytes'] += len(body)
            if cost['fingerprint_bytes'] > MAX_BYTES:
                raise ValueError('worker fingerprint budget exceeded')
            return {'exists': True, 'bytes': len(body), 'sha256': hashlib.sha256(body).hexdigest()}
        finally:
            internal = previous

    def project_path(path):
        raw = Path(path)
        raw = raw if raw.is_absolute() else workspace / raw
        resolved = raw.resolve()
        if raw.absolute() != resolved:
            raise ValueError('symlink or noncanonical paths are unsupported')
        return resolved

    def hook(event, args):
        nonlocal internal
        if not active or internal:
            return
        if event == 'os.listdir':
            path = project_path(args[0])
            if not path.is_relative_to(stdlib):
                raise ValueError('directory enumeration is only supported for standard-library imports')
            internal = True
            try:
                names = sorted(os.listdir(path))
            finally:
                internal = False
            cost['stdlib_directory_entries'] += len(names)
            if cost['stdlib_directory_entries'] > 10000:
                raise ValueError('standard-library directory budget exceeded')
            if str(path) in directories and directories[str(path)] != names:
                raise ValueError('standard-library directory changed during import')
            directories[str(path)] = names
            return
        if event in {'os.system', 'subprocess.Popen', 'socket.__new__', 'os.remove', 'os.rename',
                     'os.rmdir', 'os.mkdir', 'os.symlink', 'os.link', 'os.chdir', 'os.truncate',
                     'os.scandir', 'ctypes.dlopen'}:
            raise ValueError('unsupported operation during observed script: ' + event)
        if event != 'open':
            return
        raw, mode, flags = args
        if not isinstance(raw, (str, bytes, os.PathLike)):
            raise ValueError('file descriptor opens are unsupported')
        path = project_path(os.fsdecode(raw))
        writing = bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
        if path.is_relative_to(workspace):
            name = path.relative_to(workspace).as_posix()
            if writing:
                if flags & os.O_RDWR or 'a' in str(mode) or flags & os.O_APPEND:
                    raise ValueError('read/write and append handles are unsupported')
                writes.add(name)
                cost['project_write_events'] += 1
            else:
                fact = fingerprint(path)
                if name in reads and fact != reads[name]:
                    raise ValueError('input changed between reads')
                reads[name] = fact
                cost['project_read_events'] += 1
        elif not writing and path.is_relative_to(stdlib):
            external[str(path)] = fingerprint(path)
            cost['external_read_events'] += 1
        else:
            raise ValueError('file access outside workspace and standard library')

    failures = []

    def audit(event, args):
        try:
            hook(event, args)
        except Exception as error:
            failures.append(type(error).__name__ + ': ' + str(error))
            raise

    sys.addaudithook(audit)
    output = io.StringIO()
    active = True
    try:
        source = Path(script).read_bytes()
        if hashlib.sha256(source).hexdigest() != approved:
            raise ValueError('script differs from its approved source hash')
        with contextlib.redirect_stdout(output):
            exec(compile(source, script, 'exec'), {'__name__': '__main__', '__file__': script})
    finally:
        active = False
    if failures:
        raise ValueError('script caught an observation failure: ' + failures[0])
    if set(reads) & writes:
        raise ValueError('a script read and wrote the same resource')
    for name, before in reads.items():
        if fingerprint(workspace / name) != before:
            raise ValueError('input changed during script execution')
    # Bind preloaded modules too, which audit hooks installed later cannot see.
    for module in list(sys.modules.values()):
        name = getattr(module, '__file__', None)
        if name:
            path = Path(name).resolve()
            if path.is_relative_to(stdlib) and path.is_file():
                external.setdefault(str(path), fingerprint(path))
    if len(output.getvalue().encode()) > 65536:
        raise ValueError('stdout exceeds budget')
    binary = fingerprint(Path(sys.executable).resolve())
    result = {'schema': 'trusted-script-observation/1', 'script': script, 'approved_sha256': approved,
              'reads': reads, 'writes': {name: fingerprint(workspace / name) for name in sorted(writes)},
              'runtime': {'version': sys.version, 'executable': str(Path(sys.executable).resolve()),
                          'executable_sha256': binary['sha256'],
                          'stdlib_files': external, 'stdlib_directories': directories},
              'stdout': output.getvalue(), 'cost': cost}
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == '__main__':
    main()
