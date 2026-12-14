# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The model servers quark-eval launched as processes of its own, recorded where any later run on
the machine can find them: ``<cache>/servers/``, next to the virtualenvs (``QUARK_EVAL_CACHE``,
default ``~/.cache/quark-eval``).

A server's own ``logs/server-<name>.pid`` sits in the output directory of the run that started it,
which a later run, with another output directory, does not look in. This record is what lets that
run find a server a killed or crashed quark-eval left holding the GPUs, and stop it
(``SubprocessRuntime.orphans``). A clean stop removes it.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .envs import VenvCache
from .process_owner import ProcessOwner, valid_pid


@dataclass(frozen=True)
class ServerRecord:
    """One launched server: who launched it, and what it is, so that it can be told from another
    process that later got its pid."""

    owner: ProcessOwner
    """The quark-eval process that launched it."""
    pid: int
    """The server's own (leader) process."""
    pgid: int
    """The process group it leads: its workers are in it too."""
    started: str
    """The leader's start time (``Process.start_time``); "" where there is no ``/proc``."""
    command: str
    """What it runs: the name of its command (``vllm``)."""
    service: str
    log: str
    launched: float
    """When, in seconds since the epoch."""

    def to_json(self) -> str:
        data = asdict(self)
        data["owner"] = str(self.owner)
        return json.dumps(data, indent=2, sort_keys=True) + "\n"

    @classmethod
    def from_json(cls, text: str) -> ServerRecord:
        """Raises ``ValueError`` for anything that is not a record this version wrote."""
        try:
            data = json.loads(text)
            if not isinstance(data, dict):
                raise ValueError("not an object")
            owner = ProcessOwner.parse(cls._field(data, "owner", str))
            if owner is None:
                raise ValueError("owner")
            pid, pgid = cls._field(data, "pid", int), cls._field(data, "pgid", int)
            if not (valid_pid(pid) and valid_pid(pgid)):
                raise ValueError(f"pid {pid} or process group {pgid} is out of range")
            return cls(
                owner=owner,
                pid=pid,
                pgid=pgid,
                started=cls._field(data, "started", str),
                command=cls._field(data, "command", str),
                service=cls._field(data, "service", str),
                log=cls._field(data, "log", str),
                launched=float(cls._field(data, "launched", (int, float))),
            )
        except (KeyError, ValueError) as exc:
            raise ValueError(f"not a server record: {exc!r}") from exc

    @staticmethod
    def _field(data: dict[str, Any], name: str, kind: type | tuple[type, ...]) -> Any:
        """``data[name]``, of the type a record holds there (a JSON ``null``, or a number where a
        string belongs, is not a record), or ``ValueError``."""
        value = data[name]
        if isinstance(value, bool) or not isinstance(value, kind):
            raise ValueError(f"{name} is {value!r}")
        return value


class ServerRegistry:
    """The records in one directory: one small JSON file per launched server."""

    def __init__(self, root: Path) -> None:
        self.root = root

    @classmethod
    def default(cls) -> ServerRegistry:
        """``servers/`` in the cache directory of the current ``VenvCache`` (the one an
        ``Evaluator`` made current, else ``$QUARK_EVAL_CACHE`` or ``~/.cache/quark-eval``)."""
        return cls(VenvCache.default().root.parent / "servers")

    def add(self, record: ServerRecord) -> Path:
        """Write ``record``, whole or not at all (staged, flushed to disk, then renamed over its
        file), and return it. One file per host and leader pid, so a cache on a home directory
        several machines share keeps them apart.

        Raises:
            OSError: when the directory cannot be written.
        """
        host = re.sub(r"[^a-zA-Z0-9_.-]", "-", record.owner.host)
        path = self.root / f"{host}-{record.pid}.json"
        self.root.mkdir(parents=True, exist_ok=True)
        staged = path.with_suffix(".tmp")
        try:
            with open(staged, "w", encoding="utf-8") as out:
                out.write(record.to_json())
                out.flush()
                os.fsync(out.fileno())  # or a power loss can leave an empty file, "not a record" for good
            os.replace(staged, path)
        except BaseException:
            staged.unlink(missing_ok=True)  # a staged file that is not renamed matches no ``*.json``
            raise
        return path

    @staticmethod
    def remove(path: Path) -> None:
        """Delete a record; one already gone is fine."""
        path.unlink(missing_ok=True)

    def entries(self) -> Iterator[tuple[Path, ServerRecord | None]]:
        """Every record, with its file; None for a file that is not a record this version can
        read, which the caller says so about instead of skipping it."""
        if not self.root.is_dir():
            return
        for path in sorted(self.root.glob("*.json")):
            try:
                yield path, ServerRecord.from_json(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                yield path, None
