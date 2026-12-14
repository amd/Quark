# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""How one phase of a backend's invocation runs (QUARK-1663).

A backend's :py:class:`~quark_eval.backend.Invocation` is a list of phases, each one command. The
core hands every phase to a :py:class:`PhaseRunner`: :py:class:`HostPhaseRunner` starts it as a process of
this machine; a runner that starts it in a container is another subclass. A runner keeps what the
phase printed (``stdout_log`` and ``stderr_log``, written as it prints) and can be asked to
:py:meth:`~PhaseRunner.cancel` from another thread, which is what a monitor of a launched server needs
to stop a workload whose server is gone.
"""

from __future__ import annotations

import codecs
import io
import signal
import subprocess
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import FrameType
from typing import IO

from .backend import Phase
from .host import Host

_TERM_TIMEOUT = 30.0
_KILL_TIMEOUT = 10.0
# How often a wait for a phase looks up: a wait that never returns would hold a Ctrl-C back on Windows
# (the phase's own group gets none), and a reader that failed is noticed this often.
_POLL = 0.1


@dataclass(frozen=True)
class PhaseResult:
    """What a phase printed, decoded as UTF-8 (undecodable bytes replaced), and how it ended."""

    returncode: int
    stdout: str
    stderr: str


class PhaseCancelled(Exception):
    """The phase was stopped by :py:meth:`PhaseRunner.cancel`, or was never started because the runner
    was already cancelled. ``str()`` is the reason it was given."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class PhaseRunner(ABC):
    """Runs the phases of one workload, one at a time.

    A runner is for one workload: once :py:meth:`cancel` is called it stays cancelled, so the phases
    after the one that was running do not start either.
    """

    @abstractmethod
    def run(self, phase: Phase, *, cwd: Path, env: dict[str, str], stdout_log: Path, stderr_log: Path) -> PhaseResult:
        """Run ``phase.argv`` in ``cwd`` with exactly ``env`` and wait for it, keeping its stdout
        in ``stdout_log`` and its stderr in ``stderr_log`` as it prints them.

        Raises:
            PhaseCancelled: when :py:meth:`cancel` ended the phase, or came before it started.
            OSError: when the program cannot be started.
        """

    @abstractmethod
    def cancel(self, reason: str) -> None:
        """Stop the running phase, and every phase after it, with ``reason``. Safe from any thread
        and to call twice (the first reason is kept), whether or not a phase is running."""

    @property
    @abstractmethod
    def cancelled(self) -> str | None:
        """The reason the runner was cancelled with, or None while it was not."""


class HostPhaseRunner(PhaseRunner):
    """Runs each phase as a process of this machine, in a process group of its own
    (``Host.popen_group``) that :py:meth:`cancel` stops whole, children included.

    Args:
        term_timeout: Seconds a stop waits after asking the group to stop, before ending it.
        kill_timeout: Seconds it waits after ending it.
        on_started: Called with the pid of each phase as soon as it has started, while
            :py:meth:`run` still blocks, so a caller can record it before the phase ends (with the
            start time, ``Host.process_start_time``: a pid alone gets reused). It runs on the thread
            that runs the phase; what it raises stops the phase and comes out of :py:meth:`run`.
    """

    def __init__(
        self,
        *,
        term_timeout: float = _TERM_TIMEOUT,
        kill_timeout: float = _KILL_TIMEOUT,
        on_started: Callable[[int], None] | None = None,
    ) -> None:
        self._term_timeout = term_timeout
        self._kill_timeout = kill_timeout
        self._on_started = on_started
        self._lock = threading.Lock()
        # The running phase, until what it printed is read: a child can hold its output after the
        # leader exits, and cancel() must still reach the group then.
        self._proc: subprocess.Popen[bytes] | None = None
        self._reason: str | None = None  # why cancel() was called, once it was
        self._stopped = False  # cancel() ended the running phase

    @property
    def cancelled(self) -> str | None:
        return self._reason

    def run(self, phase: Phase, *, cwd: Path, env: dict[str, str], stdout_log: Path, stderr_log: Path) -> PhaseResult:
        host = Host.current()
        proc: subprocess.Popen[bytes] | None = None
        readers: list[_Reader] = []
        # From before the phase starts until its group is down, so a signal that lands while it is being
        # stopped unwinds again instead of ending quark-eval with the group still up.
        with _signals_unwind():
            try:
                with self._lock:
                    if self._reason is not None:
                        raise PhaseCancelled(self._reason)
                    self._stopped = False
                    proc = self._start(host, phase, cwd, env)
                    self._proc = proc
                self._started(proc)  # outside the lock, with proc published: a failure stops it below
                if self._on_started is not None:  # outside the lock: it may cancel()
                    self._on_started(proc.pid)
                for stream, log, name in ((proc.stdout, stdout_log, "stdout"), (proc.stderr, stderr_log, "stderr")):
                    reader = _Reader(stream, log, name)
                    reader.start()
                    readers.append(reader)  # once started: only a started thread can be joined
                returncode = self._wait(proc, readers)
                self._drain(readers)
            except BaseException:  # Ctrl-C, SIGTERM, a hangup, a log it cannot write: the group is not ours to leave
                if proc is not None:
                    self._stop(proc)
                    # A process that left the group (its own session) may still hold the pipes: wait no longer.
                    for reader in readers:
                        reader.join(self._kill_timeout)
                    # A pipe whose reader never started (on_started raised, a thread could not start) is
                    # closed here; a started reader closes its own.
                    read = {id(reader.stream) for reader in readers}
                    for pipe in (proc.stdout, proc.stderr):
                        if pipe is not None and id(pipe) not in read:
                            pipe.close()
                raise
            finally:
                with self._lock:
                    self._proc = None
                    stopped, reason = self._stopped, self._reason
        if stopped and reason is not None:
            raise PhaseCancelled(reason)
        return PhaseResult(returncode, readers[0].text, readers[1].text)

    def _start(self, host: Host, phase: Phase, cwd: Path, env: dict[str, str]) -> subprocess.Popen[bytes]:
        """Start ``phase`` in a group of its own, its stdout and stderr on pipes (called holding the
        runner's lock, so a :py:meth:`cancel` waits for it)."""
        return host.popen_group(phase.argv, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def _started(self, proc: subprocess.Popen[bytes]) -> None:
        """What follows :py:meth:`_start` once ``proc`` is the running phase, outside the runner's
        lock: anything that may block (writing to its stdin) goes here, so a :py:meth:`cancel` is
        not held up, and a failure or a Ctrl-C here stops ``proc`` like one while it runs."""

    def _stop(self, proc: subprocess.Popen[bytes]) -> None:
        """Stop the group ``proc`` leads (``Host.terminate_group``): on a cancel, Ctrl-C, a signal,
        or a failure while it runs. Safe to call twice."""
        Host.current().terminate_group(proc, term_timeout=self._term_timeout, kill_timeout=self._kill_timeout)

    def _wait(self, proc: subprocess.Popen[bytes], readers: list[_Reader]) -> int:
        """Wait for the phase's leader to exit; a reader that failed stops it instead."""
        while True:
            try:
                return proc.wait(timeout=_POLL)
            except subprocess.TimeoutExpired:
                _Reader.raise_failed(readers)

    def _drain(self, readers: list[_Reader]) -> None:
        """Wait until the readers have all the phase printed: as long as a child of its group holds its
        output, or ``kill_timeout`` once :py:meth:`cancel` stopped the group (a process that left it may
        hold the pipes for good). A reader that failed is raised."""
        deadline: float | None = None
        while any(reader.is_alive() for reader in readers):
            for reader in readers:
                reader.join(_POLL)
            _Reader.raise_failed(readers)
            if deadline is None and self._stopped:
                deadline = time.monotonic() + self._kill_timeout
            if deadline is not None and time.monotonic() >= deadline:
                return
        _Reader.raise_failed(readers)

    def cancel(self, reason: str) -> None:
        with self._lock:
            if self._reason is None:
                self._reason = reason
            proc = self._proc
            if proc is not None:  # its leader may have exited while a child still holds its output
                self._stopped = True
        if proc is not None:
            self._stop(proc)


@contextmanager
def _signals_unwind() -> Iterator[None]:
    """While a phase runs, make a hangup (SIGHUP: a closed terminal, a dropped SSH session) or a
    SIGTERM unwind quark-eval as ``SystemExit(128 + signum)``, so the phase's group is stopped with it.

    The phase runs in a session of its own, which neither the terminal's hangup nor a signal to
    quark-eval's own group reaches; by default Python dies on either at once, which would leave the
    evaluator running. Only in the main thread, which alone may set handlers, for the host's stop
    signals (``Host.stop_signals``), and only over the default handler: one already set (``nohup``
    ignores SIGHUP, a run that launches servers handles both, the caller's own handling) is left as
    it is."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def unwind(signum: int, frame: FrameType | None) -> None:
        raise SystemExit(128 + signum)

    ours = [signum for signum in Host.current().stop_signals if signal.getsignal(signum) is signal.SIG_DFL]
    for signum in ours:
        signal.signal(signum, unwind)
    try:
        yield
    finally:
        for signum in ours:
            signal.signal(signum, signal.SIG_DFL)


class _Reader(threading.Thread):
    """Copies one of a phase's streams to its log as it arrives, so the file follows the phase, and
    keeps it for :py:class:`PhaseResult`. Decoded as text mode would (UTF-8, undecodable bytes replaced,
    ``\\r\\n`` and ``\\r`` read as ``\\n``) but a read at a time, not a line at a time, so output that has
    not ended its line yet (a prompt, a progress bar) is in the log too. A failure (a log it cannot
    write) is kept in :py:attr:`error` for :py:meth:`raise_failed`."""

    def __init__(self, stream: IO[bytes] | None, log: Path, name: str) -> None:
        super().__init__(name=f"phase-{name}", daemon=True)
        self.stream = stream  # the pipe it reads, and closes when done
        self._log = log
        self._parts: list[str] = []
        self.error: BaseException | None = None

    @property
    def text(self) -> str:
        return "".join(self._parts)

    def run(self) -> None:
        if self.stream is None:  # pragma: no cover - Popen was given PIPE
            return
        decoder = io.IncrementalNewlineDecoder(codecs.getincrementaldecoder("utf-8")("replace"), translate=True)
        try:
            with self.stream, open(self._log, "w", encoding="utf-8") as file:
                while chunk := self.stream.read1(65536):  # type: ignore[attr-defined]
                    self._keep(decoder.decode(chunk), file)
                self._keep(decoder.decode(b"", final=True), file)
        except Exception as exc:  # noqa: BLE001 - handed to the thread that runs the phase
            self.error = exc

    def _keep(self, text: str, file: IO[str]) -> None:
        if text:
            self._parts.append(text)
            file.write(text)
            file.flush()

    @staticmethod
    def raise_failed(readers: list[_Reader]) -> None:
        for reader in readers:
            if reader.error is not None:
                raise reader.error
