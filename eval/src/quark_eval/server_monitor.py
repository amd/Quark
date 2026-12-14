# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Checking a launched server while a workload runs on it (QUARK-1498, broker design § 6 "Monitor").

Internal: the orchestrator drives it from config (``engine.monitor_interval`` and
``engine.monitor_failures``), and nothing else uses it, so it is not part of the API reference.
"""

from __future__ import annotations

import dataclasses
import logging
import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, ClassVar

from .provenance import Timing

if TYPE_CHECKING:
    from types import TracebackType

    from .servers import ServerRuntime

log = logging.getLogger("quark_eval")


@dataclasses.dataclass
class Outage:
    """A run of failed checks of a server, as :py:class:`ServerMonitor` found it."""

    timing: Timing
    """When it began: the first check that failed."""
    reason: str
    """Why the last failed check failed (``ServerRuntime.lost``)."""
    times: dict[str, Any]
    """``started``, ``finished`` and ``duration_seconds`` (:py:meth:`Timing.finished`): ``finished``
    is None while the outage is not over, and the duration then runs to the last check that failed."""

    @classmethod
    def begin(cls, reason: str) -> Outage:
        """The outage a check that fails now starts."""
        timing = Timing.start()
        return cls(timing, reason, {**timing.finished(), "finished": None})

    def failed(self, reason: str) -> None:
        """Another check failed: the outage lasted until now, and is not over."""
        self.reason, self.times = reason, {**self.timing.finished(), "finished": None}

    def over(self) -> None:
        """A check passed: the outage ended now."""
        self.times = self.timing.finished()

    def record(self) -> dict[str, Any]:
        """The outage, as a run's server provenance keeps it: ``started``, ``finished`` (None
        while it is not over) and ``duration_seconds`` as ``provenance.timing`` has them, and the
        ``reason``."""
        return {**self.times, "reason": self.reason}


class ServerMonitor:
    """Checks a started server while a workload runs on it, from a thread of its own: every
    ``engine.monitor_interval`` seconds, whether its process (or container) still runs
    (``ServerRuntime.exited``) and its health path answers (``ServerRuntime.lost``).

    A server whose process or container ended is lost at that check, whatever
    ``engine.monitor_failures`` is. A health path that does not answer is a failed check; failed
    checks in a row are an outage, and ``engine.monitor_failures`` of them are the loss of the
    server. Either way ``on_lost`` is called with why, once, and the monitor ends. A shorter
    outage, which a check that passes again ends, is only kept (:py:meth:`outages`): the backend's
    requests may have failed meanwhile, and been retried.

    The checks start ``monitor_interval`` seconds apart, however long one takes (one of a server
    that runs and does not answer takes ``ServerRuntime.lost_probe_timeout`` seconds); one that
    takes longer than the interval is followed by the next at once.

    A context manager around the workload's phases: the checks start on entry and stop on exit,
    however the block ends (an exception, a Ctrl-C, a SIGTERM that unwinds the run). The thread is
    a daemon and never raises into the one that runs the workload: a check that fails is logged,
    and an ``on_lost`` that fails is logged and kept in :py:attr:`cancel_error`, for the run to
    warn about once the workload ends.

    Args:
        server: The started server.
        on_lost: Called from the monitor's thread when the server is lost, with why in one line.
    """

    join_timeout: ClassVar[float] = 5.0
    """Seconds :py:meth:`stop` waits for the thread: a check under way may take longer
    (``ServerRuntime.lost_probe_timeout``); what it finds is dropped."""

    def __init__(self, server: ServerRuntime, on_lost: Callable[[str], None] | None = None) -> None:
        self.server = server
        self.interval = server.engine.monitor_interval
        self.failures = server.engine.monitor_failures
        self.lost: str | None = None
        """Why the server is lost, once it is."""
        self.cancel_error: str | None = None
        """What ``on_lost`` raised, when it did: the workload was not stopped."""
        self._on_lost = on_lost
        self._outages: list[Outage] = []
        self._failed = 0  # checks in a row that failed: the last outage is not over while any did
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def __enter__(self) -> ServerMonitor:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.stop()

    def start(self) -> None:
        """Start checking; the first check is one interval from now."""
        self._thread = threading.Thread(target=self._watch, name=f"quark-eval-monitor-{self.server.name}", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop checking. Safe to call twice, and before :py:meth:`start`."""
        self._stop.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(self.join_timeout)

    def outages(self) -> list[dict[str, Any]]:
        """The outages found so far.

        Returns:
            Each as :py:meth:`Outage.record` gives it, the oldest first. The last may not be over
            (its ``finished`` is None).
        """
        with self._lock:
            return [outage.record() for outage in self._outages]

    def answered(self) -> None:
        """Tell the monitor that the server passed a check that was not the monitor's own (the
        run's, as the workload ends): an outage that was not over ends now, and the failed checks
        are counted from none again. Nothing changes for a server that is already lost."""
        with self._lock:
            if self.lost is None:  # a lost server stays lost
                self._passed()

    def _passed(self) -> None:
        if self._failed:
            outage = self._outages[-1]
            outage.over()
            log.info("server '%s' answers again after %.3gs", self.server.name, outage.times["duration_seconds"])
        self._failed = 0

    def _check(self) -> tuple[str | None, bool]:
        """One check: why the server does not serve (None while it does), and whether that is its
        loss at once (its process or container ended) and not a failed check to count."""
        try:
            ended = self.server.exited()
            if ended is not None:
                return ended, True
            return self.server.lost(), False
        except Exception as exc:  # a check that could not be made did not pass
            return f"it could not be checked ({type(exc).__name__}: {exc})", False

    def _watch(self) -> None:
        wait = self.interval
        while not self._stop.wait(wait):
            started = time.monotonic()
            why, ended = self._check()
            if self._stop.is_set():  # the workload ended meanwhile: what the check found is dropped
                return
            wait = max(0.0, started + self.interval - time.monotonic())
            with self._lock:
                if why is None:
                    self._passed()
                    continue
                if self._failed:
                    self._outages[-1].failed(why)
                else:
                    self._outages.append(Outage.begin(why))
                failed = self._failed = self._failed + 1
                if ended:
                    self.lost = why
                elif failed >= self.failures:
                    self.lost = f"{why}; {failed} checks in a row failed, {self.interval:g}s apart"
            if ended:  # the loss at once, not a failed check to count
                log.info("server '%s' is lost: %s", self.server.name, why)
            else:
                log.info("server '%s' failed a check (%d of %d): %s", self.server.name, failed, self.failures, why)
            if self.lost is not None:
                self._say_lost(self.lost)
                return

    def _say_lost(self, why: str) -> None:
        if self._on_lost is None:
            return
        try:
            self._on_lost(why)
        except Exception as exc:
            self.cancel_error = f"{type(exc).__name__}: {exc}"
            log.exception("server '%s' is lost, and saying so failed", self.server.name)
