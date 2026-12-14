# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""``runtime.kind: subprocess``: a model server run as a child process of the broker, from a
virtualenv quark-eval builds from the engine's lock.

The engine's own class (``EngineServer``) says what it serves and how; this runtime says where
it comes from: the environment ``<cache>/<engine>-<lock digest>-<accelerator>`` built from the
lock the engine's package ships (``uv sync --frozen``, like a backend's), or the interpreter
``QUARK_EVAL_<ENGINE>_PYTHON`` names. Building happens in :py:meth:`SubprocessRuntime._prepare`,
which ``engine.startup_timeout`` does not count. See :py:class:`SubprocessRuntime`.
"""

from __future__ import annotations

import logging
import os
import platform
import subprocess
import time
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .command import Command
from .config import SubprocessRuntimeSpec
from .envs import (
    ACCELERATOR_VAR,
    Accelerator,
    InterpreterOverride,
    ProcessEnvironment,
    Venv,
    VenvCache,
    override_var,
)
from .errors import InterpreterOverrideError, QuarkEvalWarning, ServerWarning, UnmanagedInterpreterWarning
from .glibc_floor import GlibcFloor
from .host import Host
from .orphans import Orphan, Reclaim
from .process_owner import Process, ProcessOwner, ProcessState
from .provenance import RanFrom
from .runtime import ServiceRuntime
from .server_registry import ServerRecord, ServerRegistry
from .servers import ServerRuntime

if TYPE_CHECKING:
    from .config import ServiceConfig

_CHECK_TIMEOUT = 60.0
log = logging.getLogger("quark_eval")


@dataclass(frozen=True)
class _Unverified:
    """Why a recorded server was not verified as the one that was launched, and whether its record
    can go: only when it certainly names nothing of ours any more. A record that merely cannot be
    checked (no ``/proc``, a command line that cannot be read, workers that may remain) is kept,
    since it is what lets a later run find the server."""

    reason: str
    drop_record: bool


class _Stopped(Enum):
    """How stopping a verified server ended."""

    STOPPED = "stopped"
    REUSED = "reused"
    FAILED = "failed"


class _RecordedServer(Orphan):
    """A server the registry has a record of (:py:class:`ServerRecord`): the leftover of its owner, if
    that is gone. A file that is not a record this version can read is one too, reported on every
    run until it is removed, for it may name a server that still holds GPUs."""

    def __init__(
        self,
        registry: ServerRegistry,
        path: Path,
        record: ServerRecord | None,
        term_timeout: float,
        kill_timeout: float,
    ) -> None:
        super().__init__(record.owner if record is not None else None)
        self.registry, self.path, self.record = registry, path, record
        self._term_timeout, self._kill_timeout = term_timeout, kill_timeout

    def abandoned(self) -> bool:
        return self.record is None or super().abandoned()

    def describe(self) -> str:
        return f"the server record {self.path}"

    def forget(self) -> None:
        self.registry.remove(self.path)

    def reclaim(self) -> Reclaim:
        """The server is stopped only when it is verifiably the recorded one: the process has the
        recorded start time, leads the recorded process group and its command line names the
        recorded command; a pid the system has reused fails that. What cannot be verified is left
        running, and said so, with the commands to stop it by hand, and its record stays."""
        record = self.record
        if record is None:
            return Reclaim(
                f"{self.path} is not a server record this quark-eval can read; if no server it names is "
                "running, remove it."
            )
        what = (
            f"server '{record.service}' (pid {record.pid}, process group {record.pgid}, log {record.log}) "
            f"of quark-eval process {record.owner.pid}, which is gone (killed or crashed before it could stop it)"
        )
        by_hand = (
            f"find it with `ps -eo pid,pgid,cmd | grep {record.command}`, then `kill -TERM -- -<pgid>` and, if it is "
            "still alive, `kill -KILL -- -<pgid>`"
        )
        problem = self._unverified(record)
        if problem is not None:
            if problem.drop_record:
                return Reclaim(
                    f"{what}: nothing was stopped, because {problem.reason}; its record is removed.", forget=True
                )
            return Reclaim(
                f"{what}: nothing was stopped, because {problem.reason}. If it still runs and holds GPUs, "
                f"{by_hand}. Its record stays in {self.path} and every run that starts a server says so again "
                "until the server is stopped (the record then goes by itself) or the file is removed."
            )
        outcome, detail = self._stop_recorded(record)
        if outcome is _Stopped.STOPPED:
            return Reclaim(f"stopped {what}.", forget=True)
        if outcome is _Stopped.REUSED:
            return Reclaim(
                f"{what}: stopped nothing more, because {detail}, so no further signal was sent; its record is "
                f"removed. If workers of the server still run and hold GPUs, {by_hand}.",
                forget=True,
            )
        return Reclaim(
            f"could not stop {what}: {detail}. Stop it by hand: `kill -TERM -- -{record.pgid}` and, if it is "
            f"still alive, `kill -KILL -- -{record.pgid}`; its record stays in {self.path} and is tried again "
            "by the next run."
        )

    @staticmethod
    def _unverified(record: ServerRecord) -> _Unverified | None:
        """Why the process recorded is not verifiably the server that was launched, or None when it
        is: it is a process of that start time, leading that group, whose command line names the
        command. Nothing is stopped otherwise: a pid is reused by the system, and a group kill
        must not hit another user's job. The record is dropped only where it certainly names
        nothing of ours: the pid is another process's now, or the leader is gone and so is its whole
        group."""
        host = Host.current()
        leader = Process(record.pid)
        if leader.start_time() == "" or not record.started:
            return _Unverified("this machine has no /proc to check that the process is still that server", False)
        state = leader.state(record.started)
        if state is ProcessState.REUSED:
            return _Unverified(f"pid {record.pid} now belongs to another process (it started at another time)", True)
        if state is ProcessState.ENDED:
            members = host.group_has_members(record.pgid)
            if members is False:
                return _Unverified("its process has ended and no process of its group is left", True)
            if members is None:
                return _Unverified("its process has ended and this machine cannot tell if a worker of it runs", False)
            return _Unverified("its process has ended but its process group still has members (workers)", False)
        if host.group_of(record.pid) != record.pgid:
            return _Unverified(f"process {record.pid} no longer leads process group {record.pgid}", False)
        arguments = leader.command_line()
        if arguments is None:
            return _Unverified(
                f"the command line of process {record.pid} cannot be read (another user's process, or /proc mounted "
                f"with hidepid); read it as that user or as root with `tr '\\0' ' ' < /proc/{record.pid}/cmdline`",
                False,
            )
        if not any(Path(argument).name == record.command for argument in arguments):
            return _Unverified(f"the command line of process {record.pid} does not name {record.command}", False)
        return None

    def _stop_recorded(self, record: ServerRecord) -> tuple[_Stopped, str]:
        """Stop the verified process group, as :py:meth:`ServerRuntime.stop` does a server of this
        run: SIGTERM, then SIGKILL, and a last SIGKILL for what the leader left behind. Signals go
        out only while the pid is still the recorded process: once its leader has ended and the
        system has given the pid to another process, the group id may be that one's, so nothing
        more is sent (:py:attr:`_Stopped.REUSED`). A group that still has members keeps its id, so
        the last SIGKILL, after the leader ended, reaches only the workers."""
        host = Host.current()
        leader = Process(record.pid)
        for force, wait in ((False, self._term_timeout), (True, self._kill_timeout)):
            try:
                host.stop_process_group(record.pgid, force=force)
            except OSError as exc:  # another user's server: not ours to signal
                return _Stopped.FAILED, str(exc)
            deadline = time.monotonic() + wait
            while leader.state(record.started) is ProcessState.RUNNING and time.monotonic() < deadline:
                time.sleep(0.05)
            state = leader.state(record.started)
            if state is ProcessState.REUSED:
                return _Stopped.REUSED, f"pid {record.pid} now belongs to another process"
            if state is ProcessState.ENDED:
                host.stop_process_group(record.pgid, force=True)  # workers the leader left
                return _Stopped.STOPPED, ""
        return (
            _Stopped.FAILED,
            f"it is still running {self._term_timeout + self._kill_timeout:g}s after SIGTERM and SIGKILL",
        )


@ServiceRuntime.register
class SubprocessRuntime(ServerRuntime):
    """A server run as a child process of the broker, in a process group of its own (the host's:
    ``Host.group_popen_kwargs``), from the engine's locked environment. The command, for vLLM:

    .. code-block:: text

        <venv>/bin/vllm serve <model> --host 127.0.0.1 --port <port> <engine.args…>

    - **Environment**: quark-eval's own without the settings that point at another Python, with
      the managed venv's own ROCm libraries first (``ProcessEnvironment``), then the variables that
      select ``runtime.gpus`` (``HIP_VISIBLE_DEVICES`` and ``CUDA_VISIBLE_DEVICES`` on ROCm,
      ``CUDA_VISIBLE_DEVICES`` on NVIDIA), counted among the GPUs the inherited ones leave, then
      the engine's own (its key, in ``VLLM_API_KEY``, so no value appears on the command line),
      then ``runtime.env`` (``ServerRuntime.layered_env``, the same order for every runtime).
    - **The venv**: built on the first run from the lock (about 20 GB for vLLM) and reused, so a
      first run takes a while before the server starts; its output is in the server log.
      ``quark-eval envs build`` builds it ahead of a run. A machine the lock has no build for (no
      GPU, a glibc older than its wheels need) is a warning in a dry run and an error in a run.
    - **An interpreter of your own**: ``QUARK_EVAL_<ENGINE>_PYTHON`` (``QUARK_EVAL_VLLM_PYTHON``)
      names the python of a venv that has the engine installed. Nothing is built, the run warns
      that it is outside the pinned environment, and its snapshot and result record it.
    - **Teardown**: SIGTERM to the process group, then SIGKILL (the base's ``stop()``). A server
      left by a quark-eval that was itself killed is recorded in ``<cache>/servers/`` (and named in
      ``logs/server-<name>.pid``), both of which a clean stop removes; the next run stops it
      (:py:meth:`recover_orphans`).
    """

    spec_type = SubprocessRuntimeSpec
    unsupported_hosts = {"Windows": "vLLM has no Windows build; its lock is Linux x86_64 only"}
    spec: SubprocessRuntimeSpec

    def __init__(self, name: str, svc: ServiceConfig, log_dir: Path, **kwargs: Any) -> None:
        super().__init__(name, svc, log_dir, **kwargs)
        assert isinstance(svc.runtime, SubprocessRuntimeSpec)  # ServiceRuntime checked spec_type
        self.spec = svc.runtime
        self.var = override_var(self.engine.type)
        self.pid_path = log_dir / f"server-{name}.pid"
        self._record: Path | None = None
        # The cache current when the server is planned (an Evaluator's cache_dir), not whichever is current when
        # it is asked later, outside that Evaluator (``plan.installs`` after ``plan()`` returns).
        self._cache = VenvCache.default()
        self.interpreter = self._interpreter()

    def _interpreter(self) -> Path | None:
        """The server's Python by the rules of a backend's (``VenvCache.interpreter``): the
        override if ``QUARK_EVAL_<ENGINE>_PYTHON`` is set, else the managed venv's; None on a
        machine the lock has no build for. Nothing is built or checked."""
        accelerator = Accelerator.detect()
        if accelerator not in self.server.accelerators:
            override = os.environ.get(self.var)
            return Path(override).absolute() if override else None
        assert self.server.lock is not None
        return self._cache.interpreter(self.engine.type, self.server.lock, accelerator)

    @property
    def unmanaged_interpreter(self) -> Path | None:
        return self.interpreter if os.environ.get(self.var) else None

    @property
    def managed_venv(self) -> Venv | None:
        """quark-eval's venv the server runs from; None for an interpreter of the user's own, or on a
        machine the lock has no build for."""
        accelerator = Accelerator.detect()
        if self.unmanaged_interpreter is not None or accelerator not in self.server.accelerators:
            return None
        assert self.server.lock is not None
        return self._cache.venv(self.engine.type, self.server.lock, accelerator)

    @property
    def needs_install(self) -> bool:
        venv, lock = self.managed_venv, self.server.lock
        return venv is not None and lock is not None and not venv.is_ready and Venv.installs_packages(lock)

    @property
    def env(self) -> dict[str, str]:
        return self.layered_env(ProcessEnvironment(venv=self.managed_venv).environ())

    @property
    def executable(self) -> Path:
        """The server's command, next to the interpreter; a placeholder on a machine with none."""
        python = self.interpreter or Path("<engine venv>") / Host.current().venv_python
        return python.parent / self.server.command_name

    def command(self, port: int | str) -> list[str]:
        return [str(self.executable), *self.server.server_args(self.engine, self.address.bind_host, port)]

    def describe(self) -> dict[str, str]:
        described = {"python": str(self.interpreter) if self.interpreter else "(none on this machine)"}
        if self.unmanaged_interpreter is not None:
            described["interpreter"] = f"{self.var} (outside the pinned environment)"
        return described

    def ran_from(self) -> RanFrom | None:
        if self.interpreter is None:
            return None
        packages = (self.engine.type,)
        return RanFrom(self.interpreter, self.managed_venv, packages, user_env=dict(self.spec.env))

    def problem(self) -> str | None:
        """Why the locked environment cannot run on this machine, or None: no build for its
        accelerator, or a glibc older than its wheels need. Says nothing about an interpreter of
        the user's own (:py:meth:`check_static`)."""
        if self.unmanaged_interpreter is not None:
            return None
        accelerator = Accelerator.detect()
        engine = self.engine.type
        if accelerator not in self.server.accelerators:
            wanted = ", ".join(sorted(self.server.accelerators))
            return (
                f"engine.type {engine!r} needs a GPU ({wanted}), but this machine is detected as {accelerator}; "
                f"set {ACCELERATOR_VAR} if that is wrong."
            )
        assert self.server.lock is not None
        need = GlibcFloor(self.server.lock, str(accelerator)).floor()
        lib, version = platform.libc_ver()
        if need and lib == "glibc" and tuple(int(x) for x in version.split(".")[:2]) < need:
            return (
                f"engine.type {engine!r}: its {accelerator} wheels need glibc >= {need[0]}.{need[1]}, but this "
                f"machine has {version}; build it on a newer system, or set {self.var} to the python of a venv "
                f"with {engine} installed."
            )
        return None

    def check_static(self) -> list[QuarkEvalWarning]:
        """An interpreter override a real run would reject, from what the file system says alone
        (``InterpreterOverride.check_static``, and the engine's command next to it), is an error;
        a machine the locked environment cannot run on (:py:meth:`problem`) and an interpreter
        outside the pinned environment are warnings."""
        python = self.unmanaged_interpreter
        if python is None:
            problem = self.problem()
            return [ServerWarning(f"server '{self.name}': {problem}")] if problem else []
        InterpreterOverride(self.var, python, packages=(self.engine.type,)).check_static()
        command = python.parent / self.server.command_name
        if not command.exists():
            raise InterpreterOverrideError(
                f"{self.var}={python} has no {self.server.command_name} command next to it; point {self.var} "
                f"at the python of the venv {self.engine.type} is installed in."
            )
        return [
            UnmanagedInterpreterWarning(
                f"server '{self.name}' (engine.type {self.engine.type}) runs in {self.var}={python}, not its "
                "pinned quark-eval venv; this run may not be reproducible."
            )
        ]

    def _prepare(self) -> None:
        """Fail on a machine the locked environment cannot run on; build the venv from the lock if
        it is not ready (its output goes to the server log), or check the interpreter the user
        named; then check that the engine imports and torch is this machine's build. All before
        the launch, so none of it counts against ``startup_timeout``."""
        problem = self.problem()
        if problem:
            raise RuntimeError(f"server '{self.name}': {problem}")
        python = self.interpreter
        assert python is not None, "problem() says why a machine with no interpreter cannot run it"
        assert self.server.lock is not None
        if self.unmanaged_interpreter is None:
            log.info(
                "server '%s': checking the %s venv (a first build is in %s)", self.name, self.engine.type, self.log_path
            )
        with self._open_log() as out:
            self._cache.ensure(
                self.engine.type, python, self.server.lock, Accelerator.detect(), (self.engine.type,), output=out
            )
        self._check_installed(python)

    def _check_installed(self, python: Path) -> None:
        """Fail with a clear message when the engine does not import in the server's interpreter or
        its torch is not this machine's build (an override can point at a CUDA venv on a ROCm
        machine); otherwise this surfaces as an ImportError deep in the server log. The engine is
        imported before torch, as its server does, since the engine may load libraries first."""
        command = python.parent / self.server.command_name
        if not command.exists():
            raise RuntimeError(
                f"server '{self.name}': there is no {self.server.command_name} command next to {python}; "
                f"{self._fix_hint()}."
            )
        accelerator = Accelerator.detect()
        torch_attr = {Accelerator.ROCM: "hip", Accelerator.CUDA: "cuda"}.get(accelerator)
        probe = (
            "import importlib.util, sys\n"
            f"if not importlib.util.find_spec({self.engine.type!r}): sys.exit(3)\n"
            "try:\n"
            f"    import {self.engine.type}, torch\n"
            "except Exception as exc:\n"
            "    print(f'{type(exc).__name__}: {exc}', file=sys.stderr)\n"
            "    sys.exit(2)\n" + (f"sys.exit(0 if torch.version.{torch_attr} else 1)\n" if torch_attr else "")
        )
        try:
            done = subprocess.run(
                [str(python), "-c", probe],
                env=self.env,
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=_CHECK_TIMEOUT,
            )
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"{python} did not answer a one-line check within {_CHECK_TIMEOUT:g}s.") from None
        engine = self.engine.type
        problems = {
            3: f"{engine} is not importable by {python}",
            2: f"{engine} and torch cannot be imported by {python}{self._why(done.stderr)}",
            1: f"the torch in {python} is not a {accelerator} build",
        }
        if done.returncode in problems:
            raise RuntimeError(f"server '{self.name}': {problems[done.returncode]}; {self._fix_hint()}.")
        if done.returncode != 0:
            raise RuntimeError(f"server '{self.name}': checking {python} failed{self._why(done.stderr)}.")

    @staticmethod
    def _why(stderr: str) -> str:
        """The end of a probe's stderr, as ``: <reason>`` for an error message; empty when it said
        nothing."""
        lines = [line for line in stderr.strip().splitlines() if line.strip()]
        return f": {' | '.join(lines[-3:])[-500:]}" if lines else ""

    def _fix_hint(self) -> str:
        """What to do about an environment that fails its checks: the managed one is rebuilt (and a
        pinned release that cannot serve the model can be replaced by the user's own); an override
        is the user's own to fix."""
        engine = self.engine.type
        if self.unmanaged_interpreter is not None:
            return f"fix that environment, or unset {self.var} to use quark-eval's own venv"
        clean = Command.of(f"envs clean {engine} --all")
        return (
            f"to rebuild quark-eval's venv, run `{clean}` and run again. If the "
            f"pinned {engine} does not support your model, point {self.var} at the python of a venv whose "
            f"{engine} does; the run then warns it is outside the pinned environment"
        )

    def _launch(self, port: int) -> None:
        """Launch the server directly (the base's ``_launch``: its own process group, its output in
        the log), then record it: ``logs/server-<name>.pid``, the pid and the process group it
        leads, for a user to find a server a killed quark-eval left running, and a record in the
        machine-wide registry (:py:class:`ServerRegistry`), for the next run to find it and stop it
        (:py:meth:`recover_orphans`). Here, inside the ``try`` of the base's ``start()``, so a failure
        to write either still stops the server."""
        super()._launch(port)
        assert self._proc is not None
        pid = self._proc.pid
        self.pid_path.write_text(f"pid={pid}\npgid={pid}\n", encoding="utf-8")
        record = ServerRecord(
            owner=ProcessOwner.current(),
            pid=pid,
            pgid=pid,
            started=Process(pid).start_time() or "",
            command=Path(self.command(port)[0]).name,
            service=self.name,
            log=str(self.log_path),
            launched=time.time(),
        )
        registry = ServerRegistry.default()
        try:
            self._record = registry.add(record)
        except OSError as exc:
            raise RuntimeError(
                f"server '{self.name}': cannot record the server in {registry.root}: {exc}; "
                "set QUARK_EVAL_CACHE to a directory you can write."
            ) from exc

    def _cleanup(self) -> None:
        """The server is down: its pid file and its record go, so one that is still there names an
        orphan."""
        self.pid_path.unlink(missing_ok=True)
        if self._record is not None:
            ServerRegistry.remove(self._record)
            self._record = None

    def orphans(self) -> Iterable[Orphan]:
        """The servers the registry (:py:class:`ServerRegistry`, ``servers/`` in the cache) has a
        record of: a quark-eval killed by SIGKILL, or one that crashed, never ran its teardown, so
        its server and workers still hold the GPUs. Another quark-eval run's server, and records of
        other machines (a cache on a shared home), are never touched (:py:meth:`Orphan.abandoned`)."""
        registry = ServerRegistry.default()
        for path, record in registry.entries():
            yield _RecordedServer(registry, path, record, self._term_timeout, self._kill_timeout)
