"""Local CLI for caller-declared, pause-time resource revalidation.

The declaration is manual scope, not inferred provenance. Matching pause facts
cannot certify that historical results were correct. No API or business task
runs here. A selected Python resource uses only the adapter's fixed isolated
probe in the caller-specified trusted interpreter. Errors stop the command.
"""
from __future__ import annotations

import argparse
import errno
import json
import os
from pathlib import Path
import secrets
import stat
import sys

from experiments.session_revalidation import resource_resume


MAX_ENV_JSON_BYTES = 1024 * 1024
MAX_KEY_BYTES = 4096


def _signature(st):
    return (st.st_dev, st.st_ino, st.st_mode, st.st_size,
            st.st_mtime_ns, st.st_ctime_ns)


def _json_object(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError('duplicate JSON object key')
        result[name] = value
    return result


def _read_json(path, maximum):
    initial = Path(path).stat()
    if not stat.S_ISREG(initial.st_mode):
        raise ValueError('JSON input must be a regular file')
    with Path(path).open('rb') as stream:
        before = os.fstat(stream.fileno())
        if _signature(before) != _signature(initial):
            raise ValueError('JSON input changed before open')
        if not stat.S_ISREG(before.st_mode):
            raise ValueError('JSON input must be a regular file')
        if before.st_size > maximum:
            raise ValueError('JSON input exceeds byte limit')
        raw = stream.read(maximum + 1)
        after = os.fstat(stream.fileno())
    if len(raw) > maximum:
        raise ValueError('JSON input exceeds byte limit')
    if _signature(before) != _signature(after):
        raise ValueError('JSON input changed while reading')
    return json.loads(raw, object_pairs_hook=_json_object)


def _read_key(path):
    path = Path(path)
    before = path.lstat()
    if not stat.S_ISREG(before.st_mode):
        raise ValueError('key file must be regular and cannot be a symbolic link')
    if before.st_mode & 0o077:
        raise ValueError('key file group/other permissions must be zero')
    if not 32 <= before.st_size <= MAX_KEY_BYTES:
        raise ValueError('key file length must be between 32 and 4096 bytes')
    if not hasattr(os, 'O_NOFOLLOW'):
        raise ValueError('platform does not support required O_NOFOLLOW')
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        opened = os.fstat(descriptor)
        if _signature(opened) != _signature(before):
            raise ValueError('key file changed before open')
        blocks, length = [], 0
        while True:
            block = os.read(descriptor, MAX_KEY_BYTES + 1 - length)
            if not block:
                break
            blocks.append(block)
            length += len(block)
            if length > MAX_KEY_BYTES:
                raise ValueError('key file exceeds byte limit')
        after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    if _signature(before) != _signature(after) or _signature(before) != _signature(path.lstat()):
        raise ValueError('key file changed during read')
    key = b''.join(blocks)
    if not 32 <= len(key) <= MAX_KEY_BYTES:
        raise ValueError('key file length must be between 32 and 4096 bytes')
    return key


def _unused_outputs(paths):
    seen = set()
    for path in paths:
        normalized = str(Path(path).absolute())
        if normalized in seen:
            raise ValueError('output paths must be distinct')
        seen.add(normalized)
        try:
            Path(path).lstat()
        except OSError as exc:
            if exc.errno == errno.ENOENT:
                continue
            raise
        raise FileExistsError('output already exists: ' + str(path))


def _write_new(path, payload):
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, 'wb', closefd=False) as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                       allow_nan=False) + '\n').encode('utf-8')


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    key = commands.add_parser('new-key', help='Create one local 32-byte secret key with mode 0600; never print it.')
    key.add_argument('--output', required=True)
    for name in ('capture', 'check'):
        command = commands.add_parser(name, help=(
            'Capture manually declared pause-time facts.' if name == 'capture'
            else 'Compare the same history and declared resources with pause-time facts.'))
        command.add_argument('--workspace', required=True)
        command.add_argument('--messages', required=True, help='JSON array containing the original unchanged history.')
        command.add_argument('--key-file', required=True, help='Regular local key file, 32..4096 bytes, no group/other permissions.')
        command.add_argument('--python', default=sys.executable,
                             help='Trusted interpreter; only selected Python resources trigger its fixed isolated probe.')
        command.add_argument('--package-root', action='append', default=[],
                             help='Explicit workspace-relative distribution metadata directory; repeat for multiple scopes.')
        command.add_argument('--env-json', help='Explicit synthetic/test string mapping. Without this option, only declared names in os.environ are queried.')
        command.add_argument('--output', required=True, help='New JSON artifact; existing paths are never overwritten.')
        if name == 'capture':
            command.add_argument('--manifest', required=True, help='Caller-declared dependency graph; not an automatically discovered complete dependency graph.')
        else:
            command.add_argument('--checkpoint', required=True)
            command.add_argument('--notice-output', help='Optional new UTF-8 model-facing notice file without resource values/hashes.')
    return parser


def main(argv=None):
    args = _parser().parse_args(argv)
    outputs = [args.output]
    if args.command == 'check' and args.notice_output is not None:
        outputs.append(args.notice_output)
    _unused_outputs(outputs)
    if args.command == 'new-key':
        _write_new(args.output, secrets.token_bytes(32))
        print('Created local key file with mode 0600; key contents are not displayed.')
        return 0
    key = _read_key(args.key_file)
    messages = _read_json(args.messages, resource_resume.MAX_HISTORY_BYTES)
    if args.env_json is None:
        environment = os.environ
    else:
        environment = _read_json(args.env_json, MAX_ENV_JSON_BYTES)
        if not isinstance(environment, dict) or any(not isinstance(name, str) or not isinstance(value, str)
                                                  for name, value in environment.items()):
            raise ValueError('env JSON must be an explicit string-to-string mapping')
    options = {'python': args.python, 'environment': environment,
               'package_roots': args.package_root, 'hmac_key': key}
    if args.command == 'capture':
        manifest = _read_json(args.manifest, resource_resume.MAX_MANIFEST_BYTES)
        result = resource_resume.capture(args.workspace, manifest, messages, **options)
        notice = None
    else:
        checkpoint = _read_json(args.checkpoint, resource_resume.MAX_MANIFEST_BYTES * 2)
        result = resource_resume.check(args.workspace, checkpoint, messages, **options)
        notice = resource_resume.render(result) if args.notice_output is not None else None
    encoded = _encoded(result)
    notice_bytes = (notice + '\n').encode('utf-8') if notice is not None else None
    _write_new(args.output, encoded)
    if notice_bytes is not None:
        _write_new(args.notice_output, notice_bytes)
    print('Created local ' + args.command + ' artifact; 0 model calls. Declared scope only.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
