"""Shared locking and atomic writes for the JSON files the server persists.

Every writer of a JSON store (the server's handlers, the materialize job, the
ingest pipeline) must

1. hold the store's lock for the whole read-modify-write, re-reading the file
   inside the lock rather than writing back a copy it read earlier, and
2. write with `write_json`, which writes a uniquely named temp file next to the
   target and `os.replace`s it in, so a reader never sees a half-written file
   and a crash never leaves one behind.

The locks are process-wide (threading.RLock). That matches the deployment:
hypercorn runs a single worker, and the build/materialize jobs run in threads
of the same process. Separate processes (a CLI run next to the server) are not
coordinated.
"""
from __future__ import annotations

import json
import os
import tempfile
import threading

# document_store.json is written by the admin handlers, the materialize job and
# (on blob restore) the reindex job. One lock for all of them, whatever path
# the store has.
DOC_STORE_LOCK = threading.RLock()

_path_locks: dict[str, threading.RLock] = {}
_path_locks_guard = threading.Lock()


def lock_for(path: str) -> threading.RLock:
    """The process-wide lock for one file (keyed by its absolute path)."""
    key = os.path.abspath(path)
    with _path_locks_guard:
        lock = _path_locks.get(key)
        if lock is None:
            lock = _path_locks[key] = threading.RLock()
        return lock


def write_json(path: str, data, *, indent: int | None = 2) -> None:
    """Atomically replace `path` with `data` as UTF-8 JSON."""
    text = json.dumps(data, ensure_ascii=False, indent=indent)
    write_bytes(path, text.encode("utf-8"))


def write_bytes(path: str, data: bytes) -> None:
    """Atomically replace `path` with `data`: a reader sees the old file or the
    new one, never a truncated one."""
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp-", suffix=".tmp", dir=directory)
    try:
        try:
            os.chmod(tmp, 0o644)  # mkstemp creates 0600; keep the usual file mode
        except OSError:
            pass
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def read_json(path: str, default=None):
    """The parsed file, or `default` when it does not exist."""
    if not os.path.isfile(path):
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
