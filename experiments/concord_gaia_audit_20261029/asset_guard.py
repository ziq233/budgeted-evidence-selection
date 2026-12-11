"""Fail explicitly on unreadable native resources without changing upstream files.

Install before creating/loading a scenario. Native metadata and placeholder
creation remain unchanged. Only actual content access is checked; subsequent
world writes are valid content, including deliberate writes of empty files.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
from threading import Lock
from typing import Callable
from unittest.mock import patch
from weakref import WeakKeyDictionary

from are.simulation.apps.utils.fallback_file_system import FallbackFileSystem
from are.simulation.exceptions import FatalError


class MissingResourceError(FatalError):
    """A model-visible read would have used an absent/unverified resource."""


@dataclass
class _World:
    expected: set[str]
    initial: dict[str, tuple]
    overwritten: set[str] = field(default_factory=set)
    loaded: set[str] = field(default_factory=set)
    empty_reported: set[str] = field(default_factory=set)


def _fingerprint(path):
    info = os.stat(path)
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


class AssetGuard:
    def __init__(self, manifest, on_failure, on_zero_length=None):
        if isinstance(manifest, (str, Path)):
            manifest = json.loads(Path(manifest).read_text())
        self.root = Path(manifest['filesystem_root']).resolve()
        self.verified = {}
        for record in manifest['verified_files']:
            relative = record['rfilename'].removeprefix('demo_filesystem/').lstrip('/')
            if relative in self.verified:
                raise ValueError('Duplicate verified filesystem resource: ' + relative)
            self.verified[relative] = record
        self.on_failure = on_failure
        self.on_zero_length = on_zero_length
        self.events = []
        self.worlds = WeakKeyDictionary()

    def fail(self, relative, detail):
        reason = f'missing_or_unverified_resource: /{relative}: {detail}'
        self.events.append({'type': 'missing_resource', 'path': '/' + relative, 'reason': reason})
        # Caller records this in its ledger and stops its Environment.
        self.on_failure(reason)
        raise MissingResourceError(reason)

    def register(self, fs, expected):
        paths = {os.path.normpath('/' + x.lstrip('/')).lstrip('/') for x in expected}
        initial = {}
        for relative in paths:
            local = os.path.join(fs.base_root, relative)
            if fs.fs.isfile(local):
                initial[relative] = _fingerprint(local)
        self.worlds[fs] = _World(paths, initial)

    def prepare_read(self, fs, path):
        if fs.fallback_root is None:
            return None
        if fs not in self.worlds:
            self.fail(str(path), 'guard must be installed before native load_state')
        world = self.worlds[fs]
        relative = fs._rel_path(os.fspath(path)).lstrip('/')
        if relative not in world.expected or not fs.fs.isfile(path):
            # In particular, removed files stay removed and the native read raises.
            return None
        if relative in world.overwritten or relative in world.loaded:
            return None
        current = _fingerprint(path)
        if current != world.initial.get(relative) and current[2] > 0:
            # Actual new bytes from a direct world write also count. Timestamp-only
            # changes to an unknown empty placeholder do not establish contents.
            world.overwritten.add(relative)
            return None
        record = self.verified.get(relative)
        if record is None or record.get('verified') is not True:
            self.fail(relative, 'no verified published body')
        if Path(fs.fallback_root).resolve() != self.root:
            self.fail(relative, 'native backing root differs from verified resource root')
        backing = self.root / relative
        if not backing.is_file():
            self.fail(relative, 'verified body is no longer present')
        body = backing.read_bytes()
        if len(body) != record['size'] or hashlib.sha256(body).hexdigest() != record['sha256']:
            self.fail(relative, 'published body size or SHA256 differs from verification')
        return relative, record

    def finish_read(self, fs, path, prepared):
        if prepared is None:
            return
        relative, record = prepared
        # Detect any native lazy-loader failure before a placeholder reaches a tool.
        body = Path(path).read_bytes()
        if len(body) != record['size'] or hashlib.sha256(body).hexdigest() != record['sha256']:
            self.fail(relative, 'native materialized body differs from verified resource')
        world = self.worlds[fs]
        world.loaded.add(relative)
        if record['size'] == 0 and relative not in world.empty_reported:
            event = {'type': 'published_zero_length_resource', 'path': '/' + relative,
                     'size': 0, 'sha256': record['sha256'], 'missing': False}
            self.events.append(event)
            world.empty_reported.add(relative)
            if self.on_zero_length is not None:
                self.on_zero_length(event)


_guard_lock = Lock()


@contextmanager
def strict_asset_guard(download_manifest, on_failure: Callable[[str], None], on_zero_length=None):
    """Temporarily guard native content access; restores every method on exit.

    ``on_failure(reason)`` must record the infrastructure error and stop the
    environment. This process-scoped patch rejects nested/concurrent contexts;
    use one context per worker process around native scenario construction/run.
    Zero-byte official resources remain valid and generate an audit event.
    """
    if not _guard_lock.acquire(blocking=False):
        raise RuntimeError('A strict asset guard is already active in this process')
    try:
        guard = AssetGuard(download_manifest, on_failure, on_zero_length)
    except BaseException:
        _guard_lock.release()
        raise
    original_ensure = FallbackFileSystem._ensure_file_loaded
    original_set_root = FallbackFileSystem.set_fallback_root
    original_open = FallbackFileSystem.open
    original_cat = FallbackFileSystem.cat
    original_cp_file = FallbackFileSystem.cp_file
    original_mv = FallbackFileSystem.mv

    def set_root(fs, fallback_root, expected_paths=None):
        result = original_set_root(fs, fallback_root, expected_paths)
        if expected_paths is None:
            expected_paths = {'/' + os.path.relpath(p, fs.base_root)
                              for p in fs.fs.find(fs.base_root) if fs.fs.isfile(p)}
        guard.register(fs, expected_paths)
        return result

    def ensure(fs, path):
        prepared = guard.prepare_read(fs, path)
        result = original_ensure(fs, path)
        guard.finish_read(fs, path, prepared)
        return result

    def open_file(fs, path, mode='rb', *args, **kwargs):
        # Truncating writes replace unknown old contents; append/r+ must read first.
        handle = original_open(fs, path, mode, *args, **kwargs)
        if any(flag in mode for flag in ('w', 'x')) and fs in guard.worlds:
            relative = fs._rel_path(os.fspath(path)).lstrip('/')
            guard.worlds[fs].overwritten.add(relative)
            guard.worlds[fs].loaded.discard(relative)
        return handle

    def cat(fs, path, recursive=False, on_error='raise', **kwargs):
        # Native recursive/glob cat delegates straight to the underlying FS.
        for source in fs.fs.expand_path(path, recursive=recursive):
            if fs.fs.isfile(source):
                fs._ensure_file_loaded(source)
        return original_cat(fs, path, recursive, on_error, **kwargs)

    def cp_file(fs, path1, path2, **kwargs):
        # fsspec copy/cp route through this; keep native unsupported-copy errors.
        fs._ensure_file_loaded(path1)
        return original_cp_file(fs, path1, path2, **kwargs)

    def mv(fs, path1, path2, recursive=False, maxdepth=None, **kwargs):
        # Native mv only checked registered published files, omitting missing ones.
        # Local directory renames may move descendants even with recursive=False.
        # Check every source body that would otherwise move as an empty placeholder.
        sources = fs.fs.find(path1) if fs.fs.isdir(path1) else [path1]
        for source in sources:
            if fs.fs.isfile(source):
                fs._ensure_file_loaded(source)
        return original_mv(fs, path1, path2, recursive, maxdepth, **kwargs)

    try:
        with patch.object(FallbackFileSystem, 'set_fallback_root', set_root), \
             patch.object(FallbackFileSystem, '_ensure_file_loaded', ensure), \
             patch.object(FallbackFileSystem, 'open', open_file), \
             patch.object(FallbackFileSystem, 'cat', cat), \
             patch.object(FallbackFileSystem, 'cp_file', cp_file), \
             patch.object(FallbackFileSystem, 'mv', mv):
            yield guard
    finally:
        _guard_lock.release()
