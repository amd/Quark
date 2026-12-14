#
# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

"""The machine quark-cli runs on (QUARK-681 D4, D18).

* :py:class:`Host` — what differs between operating systems: a venv's layout, the cache
  directory, how files are locked and where lock takeovers meet, whether a process is
  alive, the exit code of an interrupted process, the console's encoding. One implementation per OS
  (:py:class:`PosixHost`, :py:class:`WindowsHost`), chosen once at import, so this is the only
  module that asks which OS it is on: everything else calls ``Host.current()``. mypy
  checks each side on its own OS (``mypy --platform win32``).
* :py:class:`HostProbe` — facts the environment planner needs (accelerator, uv, the amd-quark
  install), so tests substitute a fake instead of patching ``subprocess`` or ``/opt/rocm``.
  Values are computed once per probe.
"""

from __future__ import annotations

import errno
import importlib.metadata
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import sysconfig
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Mapping
from functools import cached_property
from pathlib import Path
from typing import IO, ClassVar
from urllib.parse import urlparse
from urllib.request import url2pathname

from quark.experimental.cli.core.errors import EnvironmentBuildError, ValidationError

HOST_PYTHON_VARS = ("PYTHONPATH", "PYTHONHOME")
"""The host's settings for its own Python: a venv's interpreter must not inherit them."""

# The Windows side is measured by the Windows CI job, which runs the same tests.
if sys.platform == "win32":  # pragma: no cover
    import ctypes
    import msvcrt
else:
    import fcntl

ACCELERATOR_VAR = "QUARK_CLI_ACCELERATOR"

_UV_HINT = (
    "The 'uv' package manager is required for per-recipe environments but was not found.\n"
    "Install it with `pip install amd-quark[cli]`, or run in the current environment with --no-venv."
)


class Host(ABC):
    """The operating system quark-cli runs on: everything that differs between Linux and Windows
    (paths, locks, processes, the console), so no other module checks the OS.
    :py:meth:`current` is the one for this machine.

    >>> Host.current().name in ("POSIX", "Windows")
    True
    """

    name: ClassVar[str]
    """The OS family as a user reads it: ``POSIX`` or ``Windows``."""
    venv_python: ClassVar[str]
    """A venv's interpreter, relative to the venv."""
    interrupted_exit_codes: ClassVar[frozenset[int]]
    """Exit codes of a child process that Ctrl-C ended."""

    @staticmethod
    def current() -> Host:
        """This machine's :py:class:`Host`, chosen once when the module is imported."""
        return _NATIVE

    @abstractmethod
    def cache_root(self) -> Path:
        """The per-user cache directory quark-cli's own directory goes in."""

    @abstractmethod
    def rocm_runtime(self) -> str | None:
        """The ROCm (HIP) runtime installed on this machine, or ``None``."""

    @abstractmethod
    def try_lock(self, f: IO[str]) -> bool:
        """Lock ``f`` exclusively without waiting: False if another process holds it. Raises
        ``OSError`` when the filesystem cannot lock at all."""

    @abstractmethod
    def unlock(self, f: IO[str]) -> None: ...

    @abstractmethod
    def pid_alive(self, pid: int) -> bool:
        """Whether a process with this id runs on this machine; never signals it."""

    @abstractmethod
    def configure_console(self) -> None:
        """Make quark-cli's own output printable whatever it holds."""

    @abstractmethod
    def build_environ(self, environ: Mapping[str, str]) -> dict[str, str]:
        """``environ`` as uv (and the git it runs for git-pinned packages) needs it."""

    @abstractmethod
    def takeover_dir(self) -> Path:
        """One directory for every process of this machine, where lock takeovers are serialized."""


if sys.platform == "win32":  # pragma: no cover
    _PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    _STILL_ACTIVE = 259
    _ERROR_ACCESS_DENIED = 5
    _LOCK_OFFSET = 1 << 20

    class WindowsHost(Host):
        """Windows. Its file locks are mandatory: a locked byte cannot even be read by another
        process, so the lock sits on a byte far past the holder's details, which stay readable."""

        name = "Windows"
        venv_python = "Scripts/python.exe"
        interrupted_exit_codes = frozenset({130, 0xC000013A})  # STATUS_CONTROL_C_EXIT

        def cache_root(self) -> Path:
            local = os.environ.get("LOCALAPPDATA")
            return Path(local) if local else Path.home() / "AppData" / "Local"

        def rocm_runtime(self) -> str | None:
            """AMD's driver installs the HIP 7 runtime that AMD's Windows ROCm build of torch runs on."""
            system32 = Path(os.environ.get("SYSTEMROOT", r"C:\Windows")) / "System32"
            return "hip7" if (system32 / "amdhip64_7.dll").is_file() else None

        def try_lock(self, f: IO[str]) -> bool:
            f.flush()
            os.lseek(f.fileno(), _LOCK_OFFSET, os.SEEK_SET)
            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as e:
                if e.errno in (errno.EACCES, errno.EDEADLOCK):  # held by another process
                    return False
                raise  # e.g. a filesystem that cannot lock: FileLock falls back
            return True

        def unlock(self, f: IO[str]) -> None:
            f.flush()
            os.lseek(f.fileno(), _LOCK_OFFSET, os.SEEK_SET)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)

        def pid_alive(self, pid: int) -> bool:
            # Not os.kill(pid, 0): on Windows signal 0 is CTRL_C_EVENT.
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            handle = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
            if not handle:
                return ctypes.get_last_error() == _ERROR_ACCESS_DENIED  # exists, owned by someone else
            try:
                code = ctypes.c_ulong()
                return not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)) or code.value == _STILL_ACTIVE
            finally:
                kernel32.CloseHandle(handle)

        def configure_console(self) -> None:
            """A pipe or file gets the ANSI code page (cp1252 and the like), which cannot encode
            much of what a path or a model name holds; make it UTF-8."""
            for stream in (sys.stdout, sys.stderr):
                if isinstance(stream, io.TextIOWrapper):
                    stream.reconfigure(encoding="utf-8")

        def build_environ(self, environ: Mapping[str, str]) -> dict[str, str]:
            """Git for Windows writes no path longer than 260 characters without core.longpaths,
            and uv runs git for git-pinned packages: turn it on, after any git settings already
            passed this way."""
            count = int(environ.get("GIT_CONFIG_COUNT") or 0)
            return {
                **environ,
                "GIT_CONFIG_COUNT": str(count + 1),
                f"GIT_CONFIG_KEY_{count}": "core.longpaths",
                f"GIT_CONFIG_VALUE_{count}": "true",
            }

        def takeover_dir(self) -> Path:
            return Path(tempfile.gettempdir())

    _NATIVE: Host = WindowsHost()

else:
    _BUSY = {errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES}

    class PosixHost(Host):
        """Linux and other POSIX systems; macOS keeps caches in its own place."""

        name = "POSIX"
        venv_python = "bin/python"
        interrupted_exit_codes = frozenset({130, -signal.SIGINT})

        def cache_root(self) -> Path:
            """``$XDG_CACHE_HOME``, else ``~/Library/Caches`` on macOS and ``~/.cache`` elsewhere."""
            xdg = os.environ.get("XDG_CACHE_HOME")
            if xdg:
                return Path(xdg)
            return Path.home() / ("Library/Caches" if sys.platform == "darwin" else ".cache")

        def rocm_runtime(self) -> str | None:
            version = Path(os.environ.get("ROCM_PATH", "/opt/rocm")) / ".info" / "version"
            return version.read_text(encoding="utf-8").strip() if version.is_file() else None

        def try_lock(self, f: IO[str]) -> bool:
            try:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as e:
                if e.errno in _BUSY:
                    return False
                raise
            return True

        def unlock(self, f: IO[str]) -> None:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)

        def pid_alive(self, pid: int) -> bool:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return False
            except OSError:
                return True  # exists but owned by someone else
            return True

        def configure_console(self) -> None:
            """Nothing to do: output goes out in the locale's encoding, UTF-8 nearly everywhere."""

        def build_environ(self, environ: Mapping[str, str]) -> dict[str, str]:
            return dict(environ)

        def takeover_dir(self) -> Path:
            """``/tmp``, not ``TMPDIR``, which jobs sharing a cache on NFS may each set differently."""
            return Path("/tmp")

    _NATIVE = PosixHost()


class HostProbe:
    """Facts about this machine the environment planner needs: the interpreter, the accelerator,
    uv and how amd-quark is installed. Each is computed once, when first read. ``api.QuarkCLI``
    takes one, so tests pass a fake instead of patching ``subprocess`` or ``/opt/rocm``.

    >>> HostProbe().accelerator_extra in ("cpu", "cuda", "rocm")
    True
    """

    @cached_property
    def python(self) -> Path:
        """This interpreter."""
        return Path(sys.executable)

    @cached_property
    def python_version(self) -> str:
        """``major.minor`` of this interpreter."""
        return f"{sys.version_info.major}.{sys.version_info.minor}"

    @cached_property
    def interpreter(self) -> str:
        """What a venv made from this Python depends on: the implementation, the platform (OS and
        CPU) and the base interpreter it links to. Part of the venv key, so machines sharing a
        cache never reuse a venv made for another CPU or from another Python installation."""
        base = Path(getattr(sys, "_base_executable", sys.executable)).resolve()
        return f"{sys.implementation.name} {sysconfig.get_platform()} {base}"

    @cached_property
    def uv(self) -> str:
        """uv on ``PATH``, else next to this Python (``amd-quark[cli]`` in a venv that is not activated)."""
        here = dict.fromkeys([sysconfig.get_path("scripts"), str(Path(sys.executable).parent)])
        uv = shutil.which("uv") or shutil.which("uv", path=os.pathsep.join(here))
        if uv is None:
            raise EnvironmentBuildError(_UV_HINT)
        return uv

    @cached_property
    def accelerator(self) -> str:
        """``rocm-<version>``, ``cuda-driver-<version>`` or ``cpu``, or what ``$QUARK_CLI_ACCELERATOR``
        names. Part of the venv cache key so a home directory shared by ROCm and CUDA nodes never
        reuses the wrong venv."""
        from quark.experimental.cli.core.recipe import ACCELERATOR_EXTRAS

        override = os.environ.get(ACCELERATOR_VAR)
        if override:
            if override not in ACCELERATOR_EXTRAS:
                raise ValidationError(f"{ACCELERATOR_VAR}={override}: expected one of {', '.join(ACCELERATOR_EXTRAS)}.")
            return override
        rocm = Host.current().rocm_runtime()
        if rocm:
            return "rocm-" + rocm
        if shutil.which("nvidia-smi"):
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                    capture_output=True,
                    text=True,
                    timeout=10,
                ).stdout.split()
                return "cuda-driver-" + (out[0] if out else "unknown")
            except (OSError, subprocess.TimeoutExpired):
                return "cuda"
        return "cpu"

    @cached_property
    def accelerator_extra(self) -> str:
        """The extra of a recipe's project for this machine: ``cpu``, ``cuda`` or ``rocm``."""
        return self.accelerator.split("-", 1)[0]

    @cached_property
    def quark_install_spec(self) -> tuple[str, ...]:
        """``uv pip install`` arguments that reproduce this interpreter's Quark install: its
        directory or file, its VCS commit or URL, else its version from an index. The
        distribution is the one that installed ``quark`` (``amd-quark-nightly`` for a nightly)."""
        names = importlib.metadata.packages_distributions().get("quark", [])
        name = next((n for n in names if n.startswith("amd-quark")), "amd-quark")
        try:
            dist = importlib.metadata.distribution(name)
        except importlib.metadata.PackageNotFoundError as e:
            raise EnvironmentBuildError("amd-quark is not installed in the current environment.") from e
        direct_url = dist.read_text("direct_url.json")
        if not direct_url:
            return (f"{name}=={dist.version}",)
        info = json.loads(direct_url)
        url = str(info.get("url", ""))
        if "vcs_info" in info:  # PEP 610: reinstall the same commit
            url = f"{info['vcs_info']['vcs']}+{url}@{info['vcs_info']['commit_id']}"
        elif url.startswith("file://"):
            path = url2pathname(urlparse(url).path)
            return ("-e", path) if info.get("dir_info", {}).get("editable") else (path,)
        subdirectory = f"#subdirectory={info['subdirectory']}" if info.get("subdirectory") else ""
        return (f"{name} @ {url}{subdirectory}",)
