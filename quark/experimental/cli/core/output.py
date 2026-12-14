#
# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

"""Where a run's own output goes: the installer's and the recipe's (QUARK-681 D8, D11).

``--format json`` writes exactly one object to stdout and the Python API prints nothing, so
neither may let uv or a recipe's ``print`` reach stdout. :py:class:`RunOutput` leaves that output
on the console (``inherit``, the CLI's text mode), sends it to stderr (``stderr``, the CLI's
JSON mode) or writes it to ``output.log`` in the run directory (``log``, the API's default).

A recipe that runs in this process is redirected at both levels: ``sys.stdout`` / ``sys.stderr``
and file descriptors 1 and 2, so native code and the processes it starts follow too. One such
run at a time per process: the streams are the process's.
"""

from __future__ import annotations

import os
import sys
import threading
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import TracebackType
from typing import IO, Any, Literal, TextIO, cast

OutputMode = Literal["inherit", "stderr", "log"]

STDOUT_FD = 1
STDERR_FD = 2
_IN_PROCESS = threading.RLock()


class _Forward:
    """Stands in for ``sys.stdout`` / ``sys.stderr`` during a run and writes to ``target``. A logging
    handler created during the run keeps this object, so after the run it writes where the stream
    did before (``target`` is reset), never to the closed ``output.log``. It owns nothing to close."""

    def __init__(self, target: TextIO) -> None:
        self.target = target

    def write(self, text: str) -> int:
        return self.target.write(text)

    def flush(self) -> None:
        self.target.flush()

    def __getattr__(self, name: str) -> Any:  # fileno, isatty, encoding, ...: the target's
        return getattr(self.target, name)


@contextmanager
def _streams(stdout: TextIO, stderr: TextIO) -> Iterator[None]:
    saved = sys.stdout, sys.stderr
    forwards = _Forward(stdout), _Forward(stderr)
    sys.stdout, sys.stderr = cast(TextIO, forwards[0]), cast(TextIO, forwards[1])
    try:
        yield
    finally:
        for forward in forwards:
            forward.flush()
        sys.stdout, sys.stderr = saved
        forwards[0].target, forwards[1].target = saved


@contextmanager
def _descriptors(stdout_fd: int, stderr_fd: int) -> Iterator[None]:
    """Point descriptors 1 and 2 at ``stdout_fd`` and ``stderr_fd`` (skipped where they do not exist)."""
    try:
        saved = os.dup(STDOUT_FD), os.dup(STDERR_FD)
    except OSError:  # no console descriptors (pythonw, a service): Python-level only
        yield
        return
    for stream in (sys.__stdout__, sys.__stderr__):
        if stream is not None:
            stream.flush()
    try:
        os.dup2(stdout_fd, STDOUT_FD)
        os.dup2(stderr_fd, STDERR_FD)
        yield
    finally:
        for stream in (sys.__stdout__, sys.__stderr__):
            if stream is not None:
                stream.flush()
        os.dup2(saved[0], STDOUT_FD)
        os.dup2(saved[1], STDERR_FD)
        for fd in saved:
            os.close(fd)


class RunOutput:
    """Where one run sends the output of the installer and the recipe: ``inherit``, ``stderr`` or
    ``log`` (see the module's docstring). ``api.run(output=...)`` creates one per run; the runners
    use :py:meth:`streams` for a child process and :py:meth:`redirect` in this process.

    >>> import tempfile
    >>> from pathlib import Path
    >>> log = Path(tempfile.mkdtemp()) / "output.log"
    >>> with RunOutput("log", log) as out, out.redirect():
    ...     print("calibrating")
    >>> log.read_text()
    'calibrating\\n'
    """

    def __init__(self, mode: OutputMode = "inherit", log: Path | None = None) -> None:
        if mode == "log" and log is None:
            raise ValueError("RunOutput('log') needs the log file's path")
        self.mode = mode
        self.log = log
        self._file: IO[str] | None = None

    def __enter__(self) -> RunOutput:
        if self.mode == "log":
            assert self.log is not None
            self._file = self.log.open("a", encoding="utf-8")
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None

    def streams(self) -> dict[str, Any]:
        """``subprocess`` keyword arguments for a child process's stdout and stderr."""
        if self.mode == "stderr":
            return {"stdout": STDERR_FD}
        if self._file is not None:
            self._file.flush()  # keep what this process wrote before the child's output
            return {"stdout": self._file, "stderr": self._file}
        return {}

    def environ(self) -> dict[str, str]:
        """Environment a child process needs for its output. ``output.log`` is UTF-8, so the child
        writes UTF-8 to it whatever its locale or ``PYTHONUTF8`` says (a Windows code page cannot
        encode most of Unicode)."""
        return {"PYTHONIOENCODING": "utf-8"} if self._file is not None else {}

    @contextmanager
    def redirect(self) -> Iterator[None]:
        """Send this process's own output the same way while a recipe runs in it: ``print`` and
        logging, and what native code or a process the recipe starts writes to descriptors 1 and 2."""
        if self.mode == "inherit":
            yield
            return
        with _IN_PROCESS, ExitStack() as stack:
            if self._file is not None:
                stack.enter_context(_streams(self._file, self._file))
                stack.enter_context(_descriptors(self._file.fileno(), self._file.fileno()))
            else:
                stack.enter_context(_streams(sys.stderr, sys.stderr))
                stack.enter_context(_descriptors(STDERR_FD, STDERR_FD))
            yield
