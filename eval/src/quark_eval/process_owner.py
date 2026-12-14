# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Who started a process, and what a process is: the identity a later quark-eval run uses to tell a
server a dead quark-eval left running from one that is still in use.

A pid alone is not an identity (the system reuses them, and each PID namespace numbers its own), so
an owner also carries the start time the system recorded for the process and the PID namespace it
ran in (:py:class:`.Host` asks for both). Where the OS has no start time it is empty,
and a live pid counts as the owner.
"""

from __future__ import annotations

import os
import socket
from dataclasses import dataclass, field
from enum import Enum

from .host import Host, ProcessStatus

MAX_PID = 2**22
"""One past the largest pid Linux hands out (``pid_max`` is at most 2**22), the bound of the ids a
label or a record may carry: a larger one is no pid of ours, and would overflow ``os.kill``."""


def valid_pid(number: int) -> bool:
    """Whether ``number`` can name a process (or a process group) of ours: not 0 or 1, which a
    signal would send to the caller's own group or to ``init`` (and ``-1`` to everything), and not
    beyond what the system hands out."""
    return 1 < number < MAX_PID


class ProcessState(Enum):
    """What a pid is, compared with the process it was recorded for."""

    RUNNING = "running"
    """The recorded process, running."""
    ENDED = "ended"
    """The recorded process has ended: no process has the pid, or it is a zombie (ended, not yet
    reaped by its parent), which holds nothing."""
    REUSED = "reused"
    """The pid belongs to another process now (or this machine cannot tell: no start time to compare
    start times), so nothing may be signalled by it."""


@dataclass(frozen=True)
class Process:
    """A process on this machine, by pid: what the system says of it (through
    :py:class:`.Host`), which a pid alone cannot be trusted to name, since the system
    reuses pids."""

    pid: int

    def start_time(self) -> str | None:
        """When the process started (:py:meth:`Host.process_start_time`); None when there is no such
        process, and "" where the OS has no start time to ask."""
        return Host.current().process_start_time(self.pid)

    def state(self, started: str) -> ProcessState:
        """What the pid is now, for the process that started at ``started``: ended
        (:py:attr:`ProcessState.ENDED`: gone, or a zombie), still it, or another process's
        (:py:attr:`ProcessState.REUSED`)."""
        host = Host.current()
        current = host.process_start_time(self.pid)
        if current is None:
            return ProcessState.ENDED
        if current != started:
            return ProcessState.REUSED
        if current == "":
            # No start time to compare: only whether the pid runs is known.
            return (
                ProcessState.RUNNING if host.process_status(self.pid) is ProcessStatus.RUNNING else ProcessState.ENDED
            )
        return ProcessState.RUNNING if host.process_is_zombie(self.pid) is False else ProcessState.ENDED

    def is_running(self, started: str) -> bool:
        """Whether the process that started at ``started`` still runs: it exists with that start
        time and has not ended (a process that ended but was not yet reaped by its parent is a
        zombie, which holds nothing)."""
        return self.state(started) is ProcessState.RUNNING

    def command_line(self) -> list[str] | None:
        """The arguments the process was started with (:py:meth:`Host.process_command_line`); None
        when they cannot be read: no such process, not allowed to, or the OS cannot tell."""
        return Host.current().process_command_line(self.pid)


@dataclass(frozen=True)
class ProcessOwner:
    """The quark-eval process that started something (a container, a server process), as a label
    or a record names it: ``<host>:<pid>:<start time>:<pid namespace>``."""

    host: str
    pid: int
    started: str
    namespace: str = field(default_factory=lambda: Host.current().pid_namespace())
    """The PID namespace ``pid`` is in (:py:meth:`Host.pid_namespace`; "" where there is none). Hosts
    in a container share a name with their node, and number their processes alone, so the pid names
    a process only in this namespace; an owner made here is in the namespace of this process."""

    @classmethod
    def current(cls) -> ProcessOwner:
        """This process."""
        return cls(socket.gethostname(), os.getpid(), Process(os.getpid()).start_time() or "")

    @classmethod
    def parse(cls, label: str) -> ProcessOwner | None:
        """The owner a label names, or None for a label this version did not write, or that names
        no pid of ours (a label is another user's input on a shared docker daemon)."""
        parts = label.rsplit(":", 3)
        if len(parts) != 4:
            return None
        host, pid, started, namespace = parts
        if not (pid.isascii() and pid.isdigit() and valid_pid(int(pid))):
            return None
        if namespace and not (namespace.isascii() and namespace.isdigit()):
            return None
        return cls(host, int(pid), started, namespace)

    def __str__(self) -> str:
        return f"{self.host}:{self.pid}:{self.started}:{self.namespace}"

    def gone(self) -> bool:
        """True when the owner ran on this machine, in this PID namespace, and no longer runs. An
        owner on another machine (a daemon shared through ``DOCKER_HOST``, a cache on a shared
        home) or in another namespace (a container on this node: its pids are not ours to look up)
        is never taken for gone from here."""
        if self.host != socket.gethostname() or self.namespace != Host.current().pid_namespace():
            return False
        status = Host.current().process_status(self.pid)
        if status is ProcessStatus.GONE:
            return True
        if status is ProcessStatus.DENIED:
            # Another user's process: it runs. Its start time may be unreadable (/proc mounted
            # with hidepid), so it is not compared: something is only removed on evidence.
            return False
        if not self.started:
            return False
        current = Process(self.pid).start_time()
        if current is None or current not in ("", self.started):
            return True
        # The pid has the owner's start time (or this machine cannot tell): gone if it has ended
        # without being reaped, a zombie, which signal 0 still reaches.
        return current != "" and Process(self.pid).state(self.started) is ProcessState.ENDED
