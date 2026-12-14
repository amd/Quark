#
# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

"""Portable inter-process file lock for venv builds and output directories (QUARK-681).

The lock is an OS lock (``flock`` on POSIX, ``msvcrt.locking`` on Windows, through
:py:class:`~quark.experimental.cli.core.host.Host`), so the OS releases it when a process dies: a
crashed run never leaves a stale lock. The holder writes ``{"host", "pid", "time"}`` into the
file so a busy lock can say who holds it.

Some shared filesystems (NFSv3 without a lock manager, some Lustre mounts) do not
support ``flock`` and fail with ``ENOLCK``/``EOPNOTSUPP``. Then the lock falls back to a
``<path>.excl`` file, published complete with its holder by hard-linking a private file to
that name (atomic, and fails if the name exists). Only a holder known to be dead, a process of
this host that no longer exists, is taken over, and only by one process at a time: they
serialize on an OS lock in this host's temporary directory, then recheck the holder. A holder
on another host is never presumed dead; the busy error names the file to delete if it is.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import socket
import time
import uuid
from pathlib import Path
from types import TracebackType
from typing import IO, Any

from quark.experimental.cli.core.errors import LockBusyError
from quark.experimental.cli.core.host import Host

_UNSUPPORTED = {errno.ENOLCK, errno.EOPNOTSUPP, errno.ENOTSUP, errno.ENOSYS}


def _identity() -> dict[str, Any]:
    return {"host": socket.gethostname(), "pid": os.getpid(), "time": time.time()}


class FileLock:
    """Exclusive lock on ``path``, held across processes and released if the holder dies.
    ``timeout=0`` fails at once if the lock is held; otherwise it waits up to ``timeout`` seconds,
    then raises :py:class:`~quark.experimental.cli.core.errors.LockBusyError` naming the holder.
    Managed venv builds and output directories use it.

    >>> import tempfile
    >>> from pathlib import Path
    >>> path = Path(tempfile.mkdtemp()) / "venv.lock"
    >>> with FileLock(path) as lock:
    ...     sorted(lock.holder())
    ['host', 'pid', 'time']
    """

    def __init__(self, path: Path, timeout: float = 3600.0) -> None:
        self.path = path
        self.timeout = timeout
        self._file: IO[str] | None = None
        self._excl: Path | None = None

    def __enter__(self) -> FileLock:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + self.timeout
        while not self._acquire():
            if time.monotonic() >= deadline:
                holder = self.holder()
                who = f" (held by pid {holder['pid']} on {holder['host']})" if holder else ""
                gone = f" If that process is gone, delete {self._excl}." if self._excl is not None else ""
                raise LockBusyError(f"Another quark-cli process holds {self.path}{who}.{gone}", holder)
            time.sleep(0.5)
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        if self._excl is not None:
            self._excl.unlink(missing_ok=True)
            self._excl = None
        if self._file is not None:
            self._unlock(self._file)
            self._file.close()
            self._file = None

    def holder(self) -> dict[str, Any] | None:
        """Who holds the lock, as written by the holder; ``None`` if unknown."""
        for candidate in (self.path.with_name(self.path.name + ".excl"), self.path):
            data = _read(candidate)
            if data is not None:
                return data
        return None

    def _acquire(self) -> bool:
        if self._excl is None:
            f = self.path.open("a+", encoding="utf-8")
            try:
                locked = self._try_lock(f)
            except OSError as e:
                f.close()
                if e.errno not in _UNSUPPORTED:
                    raise
                # The filesystem cannot lock: use the fallback file from now on.
                self._excl = self.path.with_name(self.path.name + ".excl")
                return self._try_excl()
            if not locked:
                f.close()
                return False
            f.seek(0)
            f.truncate()
            f.write(json.dumps(_identity()))
            f.flush()
            self._file = f
            return True
        return self._try_excl()

    def _try_excl(self) -> bool:
        assert self._excl is not None
        if _publish(self._excl):
            return True
        holder = _read(self._excl)
        if holder is None or not _dead_here(holder):
            return False
        self._take_over(holder)
        return _publish(self._excl)

    def _take_over(self, dead: dict[str, Any]) -> None:
        """Remove the fallback file of a dead holder, unless another process replaced it already."""
        assert self._excl is not None
        key = hashlib.sha256(str(self._excl.absolute()).encode()).hexdigest()[:16]
        with open(Host.current().takeover_dir() / f"quark-cli-takeover-{key}.lock", "a+", encoding="utf-8") as guard:
            host = Host.current()  # the guard directory is local: it can lock
            try:
                if not host.try_lock(guard):
                    return  # another process of this host is taking it over
            except OSError:
                return  # cannot serialize here: leave it to the user (see the busy error)
            try:
                if _read(self._excl) == dead:
                    self._excl.unlink(missing_ok=True)
            finally:
                host.unlock(guard)

    @staticmethod
    def _try_lock(f: IO[str]) -> bool:
        """True if locked, False if busy; raises ``OSError`` if the filesystem cannot lock."""
        return Host.current().try_lock(f)

    @staticmethod
    def _unlock(f: IO[str]) -> None:
        Host.current().unlock(f)


def _publish(path: Path) -> bool:
    """Create ``path`` holding this process's identity, atomically: never empty or partial."""
    private = path.with_name(f"{path.name}.{uuid.uuid4().hex}")
    private.write_text(json.dumps(_identity()), encoding="utf-8")
    try:
        os.link(private, path)
        return True
    except FileExistsError:
        # NFS may create the link, lose the reply and answer EEXIST to the retry: then the
        # private file has two links, and the lock is ours.
        return private.stat().st_nlink == 2
    finally:
        private.unlink(missing_ok=True)


def _read(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _dead_here(holder: dict[str, Any]) -> bool:
    """Only a process of this host can be known to be dead; any other holder may be alive."""
    try:
        pid = int(holder["pid"])
    except (KeyError, TypeError, ValueError):
        return False
    return bool(holder.get("host") == socket.gethostname() and not Host.current().pid_alive(pid))
