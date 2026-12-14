# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The operating system quark-eval runs on.

quark-eval runs on Linux and Windows. Everything that differs between them sits behind
``Host`` and ``FileLock``, with one implementation per OS chosen once, here, so no other
module asks which OS it is on: ``Host.current()`` is the one for this machine.
"""

from __future__ import annotations

import functools
import io
import os
import signal
import subprocess
import sys
import time
import weakref
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager, suppress
from enum import Enum
from pathlib import Path
from typing import IO, Any, ClassVar

from .machine import LinuxMachine, MachineReader, WindowsMachine

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl


class ProcessStatus(Enum):
    """What :py:meth:`Host.process_status` can tell about a process id."""

    RUNNING = "running"
    GONE = "gone"
    DENIED = "denied"
    """There is such a process but the system will not say more to this user (another user's):
    not evidence that it is gone."""


class FileLock(ABC):
    """An exclusive, advisory lock on the file at ``path``, which every process sharing the
    lock opens by that path. The OS releases it when its holder dies (Windows within moments,
    not at once), so it never goes stale."""

    def __init__(self, path: Path) -> None:
        self.path = path

    @contextmanager
    def hold(self, *, wait: bool) -> Iterator[bool]:
        """Hold the lock, waiting for it or, with ``wait=False``, yielding False if someone
        else holds it."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        while True:
            with open(self.path, "a", encoding="utf-8") as f:
                if not self._acquire(f, wait=wait):
                    yield False
                    return
                try:
                    # A holder may delete the file (``discard``) while we wait on it: if ours is
                    # gone or replaced, we locked a file no one else will see, so lock the current one.
                    if self._is_current(f):
                        yield True
                        return
                finally:
                    self._release(f)

    @property
    def is_held(self) -> bool:
        """True while some process holds the lock."""
        try:
            with open(self.path, encoding="utf-8") as f:
                if not self._acquire(f, wait=False, shared=True):
                    return True
                self._release(f)
        except FileNotFoundError:
            return False
        return False

    @abstractmethod
    def discard(self) -> None:
        """Delete the lock file, called while holding the lock; whoever waits on it then locks
        a new one."""

    @abstractmethod
    def _acquire(self, f: IO[Any], *, wait: bool, shared: bool = False) -> bool:
        """Lock ``f``; False if someone else holds it and ``wait`` is False. ``shared`` only
        asks whether anyone holds it, so it may share the lock with other such probes."""

    @abstractmethod
    def _release(self, f: IO[Any]) -> None: ...

    def _is_current(self, f: IO[Any]) -> bool:
        try:
            current = os.stat(self.path)
        except FileNotFoundError:
            return False
        mine = os.fstat(f.fileno())
        return (current.st_dev, current.st_ino) == (mine.st_dev, mine.st_ino)


class HostSupport:
    """The hosts a pluggable part of quark-eval does not run on.

    Every pluggable part declares it this way: a backend and a service runtime today, and an
    engine adapter as it joins (their own class sets ``host_support_kind`` and
    ``unsupported_hosts``). ``check_all`` checks every part of a workload's combination in one
    place, before any work, dry runs included, so an unsupported combination fails before
    anything is built or loaded; ``quark-eval <backend> info`` shows a backend's.
    """

    host_support_kind: ClassVar[str] = "component"
    """What the part is, as its error names it (``backend``, ``runtime``, ...)."""
    unsupported_hosts: ClassVar[dict[str, str]] = {}
    """The hosts (``Host.names``) the part does not run on, each with the reason. The default: it
    runs everywhere quark-eval does."""

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Reject a host name quark-eval does not know (``"windows"`` for ``"Windows"``, say):
        it would never match, and the part would be let through where it does not run."""
        super().__init_subclass__(**kwargs)
        unknown = sorted(set(cls.unsupported_hosts) - Host.names)
        if unknown:
            raise TypeError(
                f"{cls.__name__}.unsupported_hosts names {unknown}, not a host quark-eval knows: {sorted(Host.names)}"
            )

    @property
    def host_support_name(self) -> str:
        """The part's name, as its error names it: its ``name``, else its class."""
        return str(getattr(self, "name", type(self).__name__))

    def check_host(self, host: Host | None = None) -> None:
        """Reject running on ``host`` (this machine by default) when the part does not run there."""
        here = (host or Host.current()).name
        reason = self.unsupported_hosts.get(here)
        if reason is not None:
            raise ValueError(f"{self.host_support_kind} '{self.host_support_name}' does not run on {here}: {reason}")

    @staticmethod
    def check_all(parts: Iterable[object], host: Host | None = None) -> None:
        """Check every part of a combination that declares its hosts, in order; the first part
        that does not run on ``host`` (this machine by default) fails the combination."""
        for part in parts:
            if isinstance(part, HostSupport):
                part.check_host(host)


class Host(ABC):
    """The operating system quark-eval runs on: how a virtualenv is laid out, how files are
    locked and linked, which GPU driver is loaded, how the machine is read for a result's
    provenance, and what its console can print."""

    names: ClassVar[frozenset[str]] = frozenset({"POSIX", "Windows"})
    """Every host's ``name``, this machine's or not: what ``HostSupport.unsupported_hosts`` may name."""
    name: ClassVar[str]
    """The OS family, as a user reads it and as ``HostSupport.unsupported_hosts`` names it."""
    venv_python: ClassVar[str]
    """A virtualenv's interpreter, relative to the virtualenv."""
    drivers: ClassVar[dict[str, Path]]
    """The file each GPU driver leaves while it is loaded, by accelerator (``rocm``, ``cuda``),
    in the order detection tries them."""
    file_lock: ClassVar[type[FileLock]]
    """The ``FileLock`` this OS provides."""
    machine: ClassVar[type[MachineReader]]
    """How this OS's machine is read: its GPUs, drivers, CPU and OS, for ``provenance.machine``."""
    max_pool_processes: ClassVar[int | None]
    """The most worker processes a Python ``multiprocessing`` pool can run here; None for no limit."""
    stop_signals: ClassVar[tuple[signal.Signals, ...]]
    """The signals that end a run here like a Ctrl-C, unwinding it so its servers are stopped:
    SIGTERM everywhere, and on POSIX SIGHUP too (a closed terminal or a dropped SSH session)."""

    @staticmethod
    def current() -> Host:
        """The host quark-eval runs on now."""
        return _Native()

    @abstractmethod
    def configure_console(self) -> None:
        """Make quark-eval's own output printable whatever it holds."""

    @abstractmethod
    def is_terminal(self, stream: IO[Any]) -> bool:
        """Whether a user types into ``stream`` (stdin): a terminal, not a file, a pipe or a device. A
        command asks a question only then; without one (CI, a script, ``< /dev/null``) it refuses."""

    @abstractmethod
    def build_environ(self, environ: dict[str, str]) -> dict[str, str]:
        """``environ`` as the tools that build a backend's venv need it: uv, and the git it runs
        to fetch a package pinned to a commit."""

    @abstractmethod
    def group_popen_kwargs(self) -> dict[str, Any]:
        """``subprocess.Popen`` options that start a process in a group of its own, which
        :py:meth:`stop_group` then reaches whole (its children too), and which a terminal's Ctrl-C
        does not reach."""

    def popen_group(self, args: Sequence[str], **kwargs: Any) -> subprocess.Popen[Any]:
        """``subprocess.Popen(args, **kwargs)`` in a group of its own (:py:meth:`group_popen_kwargs`),
        which :py:meth:`stop_group` reaches whole, children included, even once ``proc`` has exited."""
        proc = subprocess.Popen(args, **kwargs, **self.group_popen_kwargs())
        self._adopt(proc)
        return proc

    @abstractmethod
    def _adopt(self, proc: subprocess.Popen[Any]) -> None:
        """What a host does to a group :py:meth:`popen_group` just started, so a forced stop reaches all
        of it."""

    @abstractmethod
    def stop_group(self, proc: subprocess.Popen[Any], *, force: bool) -> None:
        """Ask the group ``proc`` was started in (:py:meth:`popen_group`) to stop; with ``force``, end it
        at once, children included, even once ``proc`` itself has exited. A group already gone is fine."""

    def terminate_group(self, proc: subprocess.Popen[Any], *, term_timeout: float, kill_timeout: float) -> None:
        """Stop the group ``proc`` was started in: ask it to stop and wait ``term_timeout`` seconds,
        then end it and wait ``kill_timeout``. Always finishes by ending it, since children left
        behind can keep holding what they use (GPU memory), even when a wait was interrupted
        (Ctrl-C). Safe to call twice, and on a group already gone."""
        try:
            for force, wait in ((False, term_timeout), (True, kill_timeout)):
                self.stop_group(proc, force=force)
                try:
                    proc.wait(timeout=wait)
                    break
                except subprocess.TimeoutExpired:
                    continue
        finally:
            self.stop_group(proc, force=True)

    @abstractmethod
    def process_status(self, pid: int) -> ProcessStatus:
        """Whether process ``pid`` runs, without signalling it: ``os.kill(pid, 0)`` is a probe on
        POSIX but sends Ctrl-C on Windows, to a console group that may be this very process."""

    @abstractmethod
    def process_start_time(self, pid: int) -> str | None:
        """When process ``pid`` started, as the system records it, an opaque string that is equal
        for the same process and differs for one that reused the pid; None when there is no such
        process, and "" where this OS has no start time to ask."""

    @abstractmethod
    def pid_namespace(self) -> str:
        """The id of the PID namespace this process is in, an opaque string equal for the processes
        that share their pids: a pid means the same process only within one namespace (two
        containers on a node, both with the host's name, number their processes alone). "" where
        this OS has none, or cannot tell."""

    @abstractmethod
    def process_is_zombie(self, pid: int) -> bool | None:
        """Whether process ``pid`` has ended but not been reaped by its parent, which holds
        nothing; None when this OS cannot tell, or there is no such process."""

    @abstractmethod
    def process_command_line(self, pid: int) -> list[str] | None:
        """The arguments process ``pid`` was started with; None when they cannot be read: no such
        process, not allowed to, or this OS cannot tell."""

    @abstractmethod
    def group_of(self, pid: int) -> int | None:
        """The process group process ``pid`` belongs to; None when there is no such process or
        this OS has no process groups to ask about."""

    @abstractmethod
    def group_has_members(self, group: int) -> bool | None:
        """Whether any process is left in process group ``group`` (a leader that ended leaves its
        workers in it); None where this OS cannot tell."""

    @abstractmethod
    def stop_process_group(self, group: int, *, force: bool) -> None:
        """Ask the group ``group`` (led by the process of that id, as :py:meth:`group_popen_kwargs`
        makes it) to stop, for a group no ``Popen`` of this process started: one a quark-eval
        that is gone left. With ``force``, end it at once. A group already gone is fine."""

    @abstractmethod
    def is_executable(self, path: Path) -> bool:
        """Whether this OS would start ``path``, an existing file, as a program."""


if sys.platform == "win32":

    class WindowsFileLock(FileLock):
        """A lock on the file's first byte. Windows cannot delete an open file, so ``discard``
        deletes it once released, and leaves it if another process has it open to lock it."""

        POLL_SECONDS: ClassVar[float] = 0.2
        """How often a waiting ``hold`` retries: msvcrt's own blocking mode gives up after 10 seconds."""

        def __init__(self, path: Path) -> None:
            super().__init__(path)
            self._discarded = False

        def discard(self) -> None:
            self._discarded = True

        def _acquire(self, f: IO[Any], *, wait: bool, shared: bool = False) -> bool:
            # msvcrt has no shared lock: a probe takes the exclusive one for an instant.
            while True:
                os.lseek(f.fileno(), 0, os.SEEK_SET)
                try:
                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                    return True
                except PermissionError:  # another open file holds it
                    if not wait:
                        return False
                time.sleep(self.POLL_SECONDS)

        def _release(self, f: IO[Any]) -> None:
            os.lseek(f.fileno(), 0, os.SEEK_SET)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            if self._discarded:
                f.close()
                with suppress(PermissionError):  # someone opened it meanwhile, to lock it next
                    self.path.unlink(missing_ok=True)

    _PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    _PROCESS_SET_QUOTA = 0x0100
    _PROCESS_TERMINATE = 0x0001
    _ERROR_INVALID_PARAMETER = 87
    _STILL_ACTIVE = 259

    @functools.cache
    def _console_api() -> Any:
        """kernel32's GetConsoleMode, typed for ctypes."""
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetConsoleMode.restype = wintypes.BOOL
        kernel32.GetConsoleMode.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        return kernel32

    @functools.cache
    def _job_api() -> Any:
        """kernel32's job object functions, typed for ctypes."""
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        return kernel32

    class WindowsHost(Host):
        """Windows. ROCm is detected by the HIP 7 runtime AMD's driver installs, which AMD's Windows
        ROCm build of PyTorch runs on. CUDA is not detected: which build a GPU needs (``cuda``, CUDA
        13, for Turing and newer; ``cuda12`` for older ones) is chosen with ``QUARK_EVAL_ACCELERATOR``."""

        name = "Windows"
        venv_python = "Scripts/python.exe"
        max_pool_processes = 61
        """Windows waits on at most 64 handles at once, so a larger pool deadlocks when it shuts down."""
        stop_signals = (signal.SIGTERM,)
        """Windows has no SIGHUP."""
        drivers = {"rocm": Path(os.environ.get("SYSTEMROOT", r"C:\Windows")) / "System32" / "amdhip64_7.dll"}
        file_lock = WindowsFileLock
        machine = WindowsMachine

        def configure_console(self) -> None:
            """Python writes to a pipe or a file in the ANSI code page (cp1252 and the like), which
            cannot encode much of what quark-eval prints; make it UTF-8. A console takes Unicode
            either way."""
            for stream in (sys.stdout, sys.stderr):
                if isinstance(stream, io.TextIOWrapper):
                    stream.reconfigure(encoding="utf-8")

        def is_terminal(self, stream: IO[Any]) -> bool:
            """A console only: ``isatty()`` is also true for any character device, ``NUL`` included,
            which is what a CI job, a scheduled task or ``< NUL`` gives as stdin. GetConsoleMode fails
            for every handle but a console's (click's own check does the same)."""
            import ctypes
            from ctypes import wintypes

            try:
                handle = msvcrt.get_osfhandle(stream.fileno())
            except (AttributeError, OSError, ValueError):  # no file descriptor: a StringIO, a closed stream
                return False
            return bool(_console_api().GetConsoleMode(handle, ctypes.byref(wintypes.DWORD())))

        def build_environ(self, environ: dict[str, str]) -> dict[str, str]:
            """Git for Windows writes no path longer than 260 characters unless core.longpaths is
            on, and a package's files can nest that deep in uv's checkout (lm-eval's tasks do):
            turn it on, after any git settings the environment already passes this way."""
            count = int(environ.get("GIT_CONFIG_COUNT") or 0)
            return {
                **environ,
                "GIT_CONFIG_COUNT": str(count + 1),
                f"GIT_CONFIG_KEY_{count}": "core.longpaths",
                f"GIT_CONFIG_VALUE_{count}": "true",
            }

        # The job object each group started by popen_group is in, while its Popen lives.
        _jobs: ClassVar[weakref.WeakKeyDictionary[subprocess.Popen[Any], int]] = weakref.WeakKeyDictionary()

        def group_popen_kwargs(self) -> dict[str, Any]:
            return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}

        def _adopt(self, proc: subprocess.Popen[Any]) -> None:
            """Put the process in a job object of its own, which every process it starts joins: a
            forced stop ends the job, which reaches them all even once ``proc`` has exited (``taskkill
            /T`` finds a process's children through it, so it misses them then). A process that starts
            a child before it is in the job (in the moment ``Popen`` returns) keeps it out. When the
            job cannot be made, :py:meth:`stop_group` falls back to ``taskkill``."""
            kernel32 = _job_api()
            job = kernel32.CreateJobObjectW(None, None)
            if not job:
                return
            handle = kernel32.OpenProcess(_PROCESS_SET_QUOTA | _PROCESS_TERMINATE, False, proc.pid)
            try:
                if not handle or not kernel32.AssignProcessToJobObject(job, handle):
                    kernel32.CloseHandle(job)
                    return
            finally:
                if handle:
                    kernel32.CloseHandle(handle)
            self._jobs[proc] = job
            # Closing the handle leaves the job's processes running, as a POSIX group outlives its leader.
            weakref.finalize(proc, kernel32.CloseHandle, job)

        def stop_group(self, proc: subprocess.Popen[Any], *, force: bool) -> None:
            """Ctrl-Break to the group, which a console process takes as a request to stop; with
            ``force``, end the job :py:meth:`popen_group` put it in, every process in it; for a group
            started otherwise, ``taskkill /T /F``, which ends the process and every process it started."""
            if force:
                job = self._jobs.get(proc)
                if job is None or not _job_api().TerminateJobObject(job, 1):
                    subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
            else:
                with suppress(OSError):  # gone already
                    proc.send_signal(signal.CTRL_BREAK_EVENT)

        def process_status(self, pid: int) -> ProcessStatus:
            """``OpenProcess`` and the exit code: a process that ended but is still held open by
            someone has a handle and an exit code, which is not ``STILL_ACTIVE``."""
            import ctypes
            from ctypes import wintypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.OpenProcess.restype = wintypes.HANDLE
            kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
            kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
            handle = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
            if not handle:
                # ERROR_INVALID_PARAMETER: no such process. Access denied, or anything else we cannot
                # read: there may be one, so it is not taken for gone.
                return (
                    ProcessStatus.GONE if ctypes.get_last_error() == _ERROR_INVALID_PARAMETER else ProcessStatus.DENIED
                )
            try:
                code = wintypes.DWORD()
                if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                    return ProcessStatus.DENIED
                return ProcessStatus.RUNNING if code.value == _STILL_ACTIVE else ProcessStatus.GONE
            finally:
                kernel32.CloseHandle(handle)

        def process_start_time(self, pid: int) -> str | None:
            """No start time to compare here: a live pid counts as the process."""
            return ""

        def pid_namespace(self) -> str:
            """Windows has no PID namespaces."""
            return ""

        def process_is_zombie(self, pid: int) -> bool | None:
            return None

        def process_command_line(self, pid: int) -> list[str] | None:
            return None

        def group_of(self, pid: int) -> int | None:
            """Windows has no process groups to ask about."""
            return None

        def group_has_members(self, group: int) -> bool | None:
            return None

        def stop_process_group(self, group: int, *, force: bool) -> None:
            """As :py:meth:`stop_group`, for a group led by process ``group``."""
            if force:
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(group)], capture_output=True)
            else:
                with suppress(OSError):  # gone already
                    os.kill(group, signal.CTRL_BREAK_EVENT)

        def is_executable(self, path: Path) -> bool:
            """Windows has no executable bit: it starts a file whose extension ``PATHEXT`` lists."""
            extensions = os.environ.get("PATHEXT") or ".COM;.EXE;.BAT;.CMD"
            return path.suffix.upper() in {ext.strip().upper() for ext in extensions.split(";") if ext.strip()}

    _Native: type[Host] = WindowsHost

else:

    class PosixFileLock(FileLock):
        """An ``flock``. ``discard`` deletes the file at once: whoever then locks the deleted
        file sees it is no longer the one at ``path``, and locks the new one instead."""

        def discard(self) -> None:
            self.path.unlink(missing_ok=True)

        def _acquire(self, f: IO[Any], *, wait: bool, shared: bool = False) -> bool:
            mode = (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | (0 if wait else fcntl.LOCK_NB)
            try:
                fcntl.flock(f, mode)
            except BlockingIOError:
                return False
            return True

        def _release(self, f: IO[Any]) -> None:
            fcntl.flock(f, fcntl.LOCK_UN)

    class PosixHost(Host):
        """Linux (and other POSIX systems)."""

        name = "POSIX"
        venv_python = "bin/python"
        max_pool_processes = None
        stop_signals = (signal.SIGTERM, signal.SIGHUP)
        drivers = {"rocm": Path("/dev/kfd"), "cuda": Path("/proc/driver/nvidia/version")}
        file_lock = PosixFileLock
        machine = LinuxMachine

        def configure_console(self) -> None:
            """Nothing to do: output goes out in the locale's encoding, UTF-8 nearly everywhere
            (and in a C locale too, which Python coerces to UTF-8)."""

        def is_terminal(self, stream: IO[Any]) -> bool:
            try:
                return stream.isatty()
            except (AttributeError, ValueError):  # no file behind it, or closed
                return False

        def build_environ(self, environ: dict[str, str]) -> dict[str, str]:
            return dict(environ)

        def group_popen_kwargs(self) -> dict[str, Any]:
            return {"start_new_session": True}

        def _adopt(self, proc: subprocess.Popen[Any]) -> None:
            """Nothing to do: a process group outlives its leader, so ``killpg`` reaches what is left."""

        def stop_group(self, proc: subprocess.Popen[Any], *, force: bool) -> None:
            """SIGTERM to the session's process group; with ``force``, SIGKILL."""
            self.stop_process_group(proc.pid, force=force)

        def process_status(self, pid: int) -> ProcessStatus:
            """Signal 0: the check without the signal."""
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return ProcessStatus.GONE
            except PermissionError:
                return ProcessStatus.DENIED
            return ProcessStatus.RUNNING

        def _proc_stat(self, pid: int) -> list[str] | None:
            """The fields of ``/proc/<pid>/stat`` after the command name (which may hold spaces
            and parentheses, so it is split off at the last parenthesis), the first being field 3;
            None when it cannot be read, or is not shaped as the kernel writes it."""
            try:
                text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
            except OSError:
                return None
            _, found, rest = text.rpartition(")")
            fields = rest.split()
            return fields if found and len(fields) > 19 else None

        def process_start_time(self, pid: int) -> str | None:
            """Field 22 of ``/proc/<pid>/stat``; "" where there is no ``/proc``."""
            if not os.path.exists("/proc/self/stat"):
                return ""
            fields = self._proc_stat(pid)
            return None if fields is None else fields[19]

        def pid_namespace(self) -> str:
            """The inode in ``/proc/self/ns/pid`` (``pid:[4026531836]``); "" where there is none."""
            try:
                link = os.readlink("/proc/self/ns/pid")
            except OSError:
                return ""
            return link.partition("[")[2].rstrip("]") if "[" in link else ""

        def process_is_zombie(self, pid: int) -> bool | None:
            """State ``Z`` in ``/proc/<pid>/stat``."""
            fields = self._proc_stat(pid)
            return None if fields is None else fields[0] == "Z"

        def process_command_line(self, pid: int) -> list[str] | None:
            """``/proc/<pid>/cmdline``."""
            try:
                raw = Path(f"/proc/{pid}/cmdline").read_bytes()
            except OSError:
                return None
            return [part.decode("utf-8", "replace") for part in raw.split(b"\0") if part]

        def group_of(self, pid: int) -> int | None:
            try:
                return os.getpgid(pid)
            except ProcessLookupError:
                return None

        def group_has_members(self, group: int) -> bool | None:
            """Whether a live process is left in the group. Signal 0 to the group finds every
            member, a zombie too (a worker that ended and that nobody reaped yet); a zombie holds no
            memory and cannot be signalled, and once its parent, the server, is gone, it waits for
            ``init`` or a subreaper to reap it, which on a loaded machine takes a while. So on Linux
            the members signal 0 found are read from ``/proc`` (:py:meth:`_member_states`), and a
            group whose every member is dead is empty. Where ``/proc`` shows none of them (there is
            none, or it hides them), signal 0 answers."""
            try:
                os.killpg(group, 0)
            except ProcessLookupError:
                return False
            except PermissionError:  # it exists, and is another user's
                return True
            members = self._member_states(group)
            return not members or any(not self._dead(state, threads) for state, threads in members)

        @staticmethod
        def _dead(state: str, threads: int) -> bool:
            """Whether a process in state ``state`` with ``threads`` threads has ended: a zombie
            (``Z``) or dead (``X``) with one thread. A process whose main thread exited while
            another one runs also shows ``Z``, with the others counted: it still runs."""
            return state in ("Z", "X") and threads <= 1

        def _member_states(self, group: int) -> list[tuple[str, int]]:
            """The state and thread count of each process of group ``group`` in ``/proc`` (fields
            3, 20 and 5 of ``/proc/<pid>/stat``); empty where there is no ``/proc``. A process that
            ends while it is read, or whose ``stat`` cannot be read, is skipped."""
            if not os.path.exists("/proc/self/stat"):
                return []
            try:
                entries = os.listdir("/proc")
            except OSError:
                return []
            members = []
            for entry in entries:
                if not entry.isdigit():
                    continue
                fields = self._proc_stat(int(entry))
                if fields is not None and fields[2] == str(group):
                    members.append((fields[0], int(fields[17])))
            return members

        def stop_process_group(self, group: int, *, force: bool) -> None:
            """SIGTERM to the process group ``group``; with ``force``, SIGKILL."""
            with suppress(ProcessLookupError):
                os.killpg(group, signal.SIGKILL if force else signal.SIGTERM)

        def is_executable(self, path: Path) -> bool:
            return os.access(path, os.X_OK)

    _Native = PosixHost
