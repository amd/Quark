# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Per-backend environment management (uv-backed).

Each backend runs in its own venv in a ``VenvCache`` (``~/.cache/quark-eval/envs/`` by default),
which quark-eval builds and installs the backend into on first use with the uv that ships as a
quark-eval dependency, so users never install a backend themselves. Conflicting backend
dependencies never meet, and never touch quark-eval's own interpreter.
A backend's environment is a locked uv project (a ``pyproject.toml`` plus ``uv.lock``)
shipped with the backend; a ``Venv`` is built from it with ``uv sync --frozen``, so every
package in it, transitive ones included, is pinned. The venv directory is keyed by a digest
of those two files, so a changed lock builds a fresh venv instead of reusing a stale one.
A lock that runs models itself carries one torch build per ``Accelerator`` as mutually
exclusive ``cpu`` / ``cuda`` / ``rocm`` extras, and the venv gets the one ``Accelerator.detect``
picks, plus the lock's optional extras for that accelerator (:py:class:`OptionalExtra`) whose index this
machine reaches. ``QUARK_EVAL_<BACKEND>_PYTHON`` points a backend at an interpreter the user prepared
(pre-baked / air-gapped); quark-eval then uses it as-is.

Resolving the interpreter path has no side effects; ``VenvCache.ensure`` builds the venv, and
the orchestrator calls it only for a real run, never for a dry run.
"""

from __future__ import annotations

import functools
import hashlib
import itertools
import logging
import os
import re
import shutil
import ssl
import subprocess
import sys
import tomllib
import urllib.error
import urllib.request
import warnings
from collections import deque
from collections.abc import Iterable, Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from enum import Enum
from fnmatch import fnmatchcase
from pathlib import Path
from typing import IO, Any, ClassVar
from urllib.parse import urlsplit

from uv import find_uv_bin

from .command import Command
from .errors import (
    BackendInstallWarning,
    ConfigError,
    EnvironmentBuildError,
    InterpreterOverrideError,
    ReducedBuildWarning,
)
from .host import Host

ACCELERATOR_VAR = "QUARK_EVAL_ACCELERATOR"
CACHE_VAR = "QUARK_EVAL_CACHE"
ACCEPT_INSTALL_VAR = "QUARK_EVAL_ACCEPT_BACKEND_INSTALL"

# Settings that would point a backend's venv or process at another Python: UV_PYTHON overrides
# the lock's requires-python, PYTHONPATH/PYTHONHOME pull in another interpreter's packages.
_OTHER_PYTHON = ("UV_PYTHON", "PYTHONPATH", "PYTHONHOME")


class _StrEnum(str, Enum):
    """A str enum that formats as its value on every Python (``enum.StrEnum`` is 3.11+)."""

    def __str__(self) -> str:
        return str(self.value)


class Accelerator(_StrEnum):
    """Which torch build a backend that runs models gets: one extra of its lock each."""

    CPU = "cpu"
    CUDA = "cuda"
    """CUDA 13, for Turing and newer NVIDIA GPUs."""
    CUDA12 = "cuda12"
    """CUDA 12, for the NVIDIA GPUs CUDA 13 dropped (Volta, such as the V100, and older) and for
    drivers too old for CUDA 13; chosen with ``QUARK_EVAL_ACCELERATOR=cuda12``, never detected."""
    ROCM = "rocm"

    @property
    def nvidia(self) -> bool:
        """A CUDA build, of either CUDA version."""
        return self in (Accelerator.CUDA, Accelerator.CUDA12)

    @classmethod
    def detect(cls) -> Accelerator:
        """``QUARK_EVAL_ACCELERATOR`` if set, else ``rocm`` when the AMD GPU driver is loaded,
        ``cuda`` when the NVIDIA one is (as far as the host can tell, see ``Host.drivers``), and
        ``cpu`` otherwise."""
        chosen = os.environ.get(ACCELERATOR_VAR)
        if chosen:
            try:
                return cls(chosen)
            except ValueError:
                raise ValueError(f"{ACCELERATOR_VAR}={chosen!r}; use one of {', '.join(cls)}.") from None
        for accelerator, driver in Host.current().drivers.items():
            if driver.exists():
                return cls(accelerator)
        return cls.CPU


class EnvStatus(_StrEnum):
    """Where a cached venv stands, as ``quark-eval envs list`` shows it."""

    CURRENT = "current"
    """Built from the backend's lock as it is today."""
    STALE = "stale"
    """Built from an older lock; no run uses it any more."""
    INCOMPLETE = "incomplete"
    """An interrupted or failed build; the next run rebuilds it."""
    BUILDING = "building"
    """A run is building it right now; never removed."""
    UNKNOWN = "unknown"
    """Belongs to a backend that is not installed (a plugin that is gone or failed to load)."""

    @classmethod
    def removable(cls, *, everything: bool = False) -> frozenset[EnvStatus]:
        """What ``envs clean`` removes: stale and incomplete venvs, and with ``everything``
        (``--all``) also current and unknown ones. Never one being built."""
        extra = {cls.CURRENT, cls.UNKNOWN} if everything else set()
        return frozenset({cls.STALE, cls.INCOMPLETE} | extra)


_PROBE_TIMEOUT = 60.0
log = logging.getLogger("quark_eval")


class ProcessEnvironment:
    """The environment quark-eval gives a backend's uv or process (design §4.2 rule 7), and what
    it changed in it: the one place that shapes it, so a run's result can record every choice.

    It drops the settings that point at another Python (``UV_PYTHON``, ``PYTHONPATH``,
    ``PYTHONHOME``) and runs Python in UTF-8 mode with UTF-8 standard streams, so a backend reads,
    writes and prints UTF-8 on every OS (Windows would otherwise use its ANSI code page).
    ``PYTHONIOENCODING`` is set too: it outranks UTF-8 mode for the standard streams, so an
    inherited one would make the backend print in another encoding than quark-eval reads. A
    workload's own ``env`` can still set any of them.

    A process run from quark-eval's venv also gets that venv's own libraries first (:py:meth:`libraries`).

    Args:
        base: The environment it starts from; quark-eval's own by default.
        venv: quark-eval's venv the process runs from; None for an interpreter of the user's own,
            whose libraries are theirs to set up.
    """

    REMOVED: ClassVar[tuple[str, ...]] = _OTHER_PYTHON
    """Removed when set: they would point the process at another Python."""
    SET: ClassVar[dict[str, str]] = {"PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    """Set, whatever ``base`` has."""

    def __init__(self, base: Mapping[str, str] | None = None, venv: Venv | None = None) -> None:
        self.base = dict(os.environ if base is None else base)
        self.venv = venv

    def environ(self) -> dict[str, str]:
        """The environment the process gets, before what its runner adds (a phase's ``env``)."""
        kept = {key: value for key, value in self.base.items() if key not in self.REMOVED}
        return {**kept, **self.SET, **self.libraries()}

    def libraries(self) -> dict[str, str]:
        """``LD_LIBRARY_PATH`` with the venv's own ROCm runtime first, as its ``rocm_sdk`` locates
        it, ahead of what ``base`` has; empty for a venv with none (a CUDA build), one that cannot
        say or is not built yet, and off Linux. A venv built from AMD's ``rocm-sdk`` wheels loads
        ``libamdhip64.so.7`` by name (vLLM loads ``libtorch_cpu.so`` by path before torch sets up
        its ROCm libraries), so on a machine with a system ROCm in the loader's path or cache, that
        one and its ``libhsa-runtime64`` would be found, which the venv's own HIP then fails to link
        against (``undefined symbol: hsa_amd_...``)."""
        if self.venv is None or not sys.platform.startswith("linux"):
            return {}
        found = _rocm_libraries(self.venv.python)
        if found is None:
            return {}
        inherited = self.base.get("LD_LIBRARY_PATH")
        return {"LD_LIBRARY_PATH": os.pathsep.join([found, *([inherited] if inherited else [])])}

    def changes(self, kept: Mapping[str, str] | None = None) -> dict[str, dict[str, str]]:
        """What :py:meth:`environ` changed in ``base`` that the process still sees, ``kept`` being
        what the user set for it on top (a workload's ``env``, which wins): ``set`` (name -> value,
        only where the value differs from ``base``) and ``removed`` (name -> the value it had).
        Empty sections are left out. Values are as they are; the caller masks secrets."""
        kept = kept or {}
        chosen = {**self.SET, **self.libraries()}
        found = {
            "set": {k: v for k, v in chosen.items() if k not in kept and self.base.get(k) != v},
            "removed": {k: self.base[k] for k in self.REMOVED if k in self.base and k not in kept},
        }
        return {section: values for section, values in found.items() if values}


_ROCM_LIBRARIES: dict[Path, str | None] = {}


def _rocm_libraries(python: Path) -> str | None:
    """The directory of the ROCm runtime ``python``'s venv brings (``rocm_sdk``), or None; asked
    once per interpreter, and logged when found. Not kept while the interpreter does not exist
    yet (a venv not built), so asking again after the build finds it."""
    if python in _ROCM_LIBRARIES:
        return _ROCM_LIBRARIES[python]
    if not python.exists():
        return None
    probe = "import rocm_sdk; print(rocm_sdk.find_libraries('amdhip64')[0].parent)"
    try:
        done = subprocess.run(
            [str(python), "-I", "-c", probe],
            env=ProcessEnvironment().environ(),
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=_PROBE_TIMEOUT,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    found = done.stdout.strip()
    _ROCM_LIBRARIES[python] = found if done.returncode == 0 and found and Path(found).is_dir() else None
    if _ROCM_LIBRARIES[python]:
        log.info("%s: its own ROCm libraries first in LD_LIBRARY_PATH (%s)", python, found)
    return _ROCM_LIBRARIES[python]


def backend_environ() -> dict[str, str]:
    """quark-eval's environment for a backend's uv or process: ``ProcessEnvironment().environ()``."""
    return ProcessEnvironment().environ()


@dataclass(frozen=True)
class InstalledPackages:
    """What an interpreter's environment has installed, as ``uv pip freeze`` lists it: one
    requirement per line (``name==version``, ``name @ <url>``, ``-e <path>``)."""

    text: str

    _LINE: ClassVar[re.Pattern[str]] = re.compile(
        r"^(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)\s*(?:==\s*(?P<version>\S+)|@\s*(?P<url>\S+))"
    )

    @classmethod
    def of(cls, python: Path) -> InstalledPackages:
        """The packages ``python``'s environment has, listed by the uv quark-eval builds venvs with.

        Raises:
            RuntimeError: when uv cannot list them, with uv's reason.
        """
        try:
            proc = subprocess.run(
                [find_uv_bin(), "pip", "freeze", "--python", str(python)],
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                env=backend_environ(),
                timeout=120,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError(f"uv pip freeze --python {python}: {exc}") from exc
        if proc.returncode != 0:
            tail = " | ".join(proc.stderr.strip().splitlines()[-3:]) or f"exit {proc.returncode}"
            raise RuntimeError(f"uv pip freeze --python {python}: {tail}")
        return cls(proc.stdout)

    @staticmethod
    def canonical(name: str) -> str:
        """A distribution name as installers compare it (PEP 503)."""
        return re.sub(r"[-_.]+", "-", name).lower()

    def versions(self) -> dict[str, str]:
        """Each installed distribution's version, by canonical name; the source URL for one
        installed from a URL (``lm-eval @ git+https://…@<sha>``)."""
        found = {}
        for line in self.text.splitlines():
            match = self._LINE.match(line.strip())
            if match:
                found[self.canonical(match["name"])] = match["version"] or match["url"]
        return found

    def version(self, name: str) -> str | None:
        """The installed version of ``name``, or None when it is not installed."""
        return self.versions().get(self.canonical(name))


def override_var(name: str) -> str:
    """The variable that points a backend, or an engine quark-eval starts a server for, at an
    interpreter the user prepared: ``QUARK_EVAL_<NAME>_PYTHON``, ``name`` uppercased and ``-`` as ``_``."""
    return f"QUARK_EVAL_{name.upper().replace('-', '_')}_PYTHON"


class QuarkEvalEnv:
    """quark-eval's own environment variables, declared once: what it reads from this machine's
    environment (:py:attr:`READ`). A result records the ones that are set
    (``provenance.quark_eval_env``), so a variable another tool shares the prefix with (a test
    harness's ``QUARK_EVAL_E2E_*``) is not recorded; the one that changes results, the
    accelerator, is also compared on a re-run (``ComparedEnv.CORE``). A test keeps the list
    whole: every ``QUARK_EVAL_*`` name the source spells must be in it."""

    READ: ClassVar[tuple[str, ...]] = (ACCELERATOR_VAR, CACHE_VAR, ACCEPT_INSTALL_VAR, override_var("*"))
    """The accelerator, the cache, the consent to install backends (:py:class:`InstallConsent`), and an
    interpreter override per backend or engine (``QUARK_EVAL_<NAME>_PYTHON``), as ``fnmatch`` patterns."""

    @classmethod
    def read(cls, environ: Mapping[str, str]) -> dict[str, str]:
        """The variables of ``environ`` quark-eval reads, sorted by name."""
        return {key: value for key, value in sorted(environ.items()) if any(fnmatchcase(key, p) for p in cls.READ)}


@dataclass(frozen=True)
class InterpreterOverride:
    """An interpreter a ``QUARK_EVAL_<NAME>_PYTHON`` override names, and what it must pass.

    quark-eval never builds or changes it, so a wrong one is reported here, naming ``var``,
    rather than as an import error deep in the evaluator's log. ``check_static`` reads only the
    file system, so a dry run runs it too; ``check`` adds what needs the interpreter run, when
    a run starts.
    """

    var: str
    """The variable that names it, as errors show it."""
    python: Path
    packages: tuple[str, ...] = ()
    """The distributions it must have installed (the backend's evaluators), when known."""

    def check(self) -> None:
        """Fail unless it can run: ``check_static``, then it runs as Python 3 and has every one of
        ``packages`` installed."""
        self.check_static()
        code = "import sys; print(sys.version_info[0])"
        try:
            # In the environment the workload gets, so another Python's PYTHONHOME or PYTHONPATH
            # neither breaks a good interpreter here nor lends a bad one a package.
            proc = subprocess.run(
                [str(self.python), "-c", code],
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=60,
                env=backend_environ(),
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise self._error(f"cannot be run: {exc}.") from exc
        if proc.returncode != 0 or proc.stdout.strip() != "3":  # exit status 0 alone is what `true` has
            detail = proc.stderr.strip().splitlines()[-1:] or [f"it printed {proc.stdout.strip()!r} for its version"]
            raise self._error(f"is not a working Python 3 interpreter: {detail[0]}")
        missing = [package for package in self.packages if dist_version(self.python, package) == "?"]
        if missing:
            raise self._error(
                f"does not have {' and '.join(missing)} installed; install the backend's locked packages into "
                "that environment."
            )

    def check_static(self) -> None:
        """Fail unless what the file system shows is right, without running anything: it exists,
        is an executable file and, in a virtualenv, its ``pyvenv.cfg`` says Python 3."""
        if not self.python.exists():
            raise self._error("does not exist.")
        host = Host.current()
        if not self.python.is_file() or not host.is_executable(self.python):
            raise self._error(f"is not an executable file; point it at an environment's {Path(host.venv_python)}.")
        version = self._venv_version()
        if version is not None and version.split(".")[0] != "3":
            raise self._error(f"is not a working Python 3 interpreter: its pyvenv.cfg says Python {version}")

    def _venv_version(self) -> str | None:
        """The Python version the ``pyvenv.cfg`` of its virtualenv records (``bin/`` next to it,
        or the interpreter's own directory); None outside a virtualenv."""
        for cfg in (self.python.parent.parent / "pyvenv.cfg", self.python.parent / "pyvenv.cfg"):
            if cfg.is_file():
                for line in cfg.read_text(encoding="utf-8", errors="replace").splitlines():
                    key, _, value = line.partition("=")
                    if key.strip() in ("version", "version_info") and value.strip():
                        return value.strip()
                return None
        return None

    def _error(self, problem: str) -> InterpreterOverrideError:
        return InterpreterOverrideError(f"{self.var}={self.python} {problem}")


@dataclass(frozen=True)
class LockedPackage:
    """One package as a backend's ``uv.lock`` pins it: its version and where it comes from."""

    name: str
    version: str
    source: str
    """``PyPI``, another index's URL, or ``git <repo> @ <commit>``."""

    @classmethod
    def find(cls, lock: Path, name: str) -> LockedPackage | None:
        """``name`` in ``<lock>/uv.lock``; None when the lock or the package is not there."""
        path = lock / "uv.lock"
        if not path.is_file():
            return None
        for package in tomllib.loads(path.read_text(encoding="utf-8")).get("package", []):
            if package.get("name") == name:
                return cls(name, str(package.get("version", "?")), cls._describe(package.get("source", {})))
        return None

    @staticmethod
    def _describe(source: dict[str, Any]) -> str:
        if "git" in source:
            url = urlsplit(source["git"])
            return f"git {url.scheme}://{url.netloc}{url.path} @ {url.fragment[:12]}"
        registry = source.get("registry", "")
        return "PyPI" if registry.rstrip("/") == "https://pypi.org/simple" else registry or "?"

    @property
    def pin(self) -> str:
        """What tells two locks of this package apart: its version, and the commit of a git source."""
        _, _, commit = self.source.partition(" @ ")
        return f"{self.version} @ {commit}" if self.source.startswith("git ") else self.version

    def __str__(self) -> str:
        return f"{self.name} {self.version} from {self.source}"


def dist_version(python: Path, dist: str) -> str:
    """Version of distribution ``dist`` installed for ``python``; ``?`` if it is not there."""
    code = "import importlib.metadata as m, sys; print(m.version(sys.argv[1]))"
    try:
        proc = subprocess.run(
            [str(python), "-c", code, dist],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            env=backend_environ(),
        )
    except OSError:
        return "?"
    return proc.stdout.strip() if proc.returncode == 0 else "?"


_EXTRA_NAME = r"[a-z0-9][a-z0-9-]*"
"""An optional extra's name, as a venv's name carries it (``OptionalExtra``)."""
_VENV_NAME = re.compile(
    rf"^(?P<backend>.+)-(?P<digest>[0-9a-f]{{12}})"
    rf"(?:-(?P<accelerator>{'|'.join(Accelerator)})(?P<extras>(?:\+{_EXTRA_NAME})*))?$"
)


@functools.cache
def _unreachable(index: str) -> str | None:
    """Why the package index at ``index`` does not answer from this machine, or None when it does. Asked once per
    process.

    An HTTP status below 500 counts as an answer, an error one too: the server is there. So does a certificate this
    Python does not trust: the host is reachable, so the build goes ahead with the extra, and uv, which reads the
    system's certificates, either trusts it or fails, saying how to fix that (``SSL_CERT_FILE``). A 5xx (the index or
    a gateway in front of it failing), no route or name, or a timeout is no answer."""
    try:
        urllib.request.urlopen(urllib.request.Request(index, method="HEAD"), timeout=OptionalExtra.TIMEOUT).close()
    except urllib.error.HTTPError as exc:
        return f"HTTP {exc.code} {exc.reason}" if exc.code >= 500 else None
    except (OSError, ValueError) as exc:
        reason = getattr(exc, "reason", None) or exc
        return None if isinstance(reason, ssl.SSLCertVerificationError) else str(reason)
    return None


@dataclass(frozen=True)
class OptionalExtra:
    """An extra of a lock that quark-eval adds to one accelerator's build when the index its packages come from
    answers, and leaves out, saying so, when it does not: what ``[tool.quark-eval.optional-extras.<extra>]`` in the
    lock's ``pyproject.toml`` declares. lm-eval's ``hip-ep`` (a build of hip-ep only on AMD's own index for now) is
    one: a machine outside AMD gets the ``rocm`` build without it.

    Args:
        name: The extra.
        accelerator: The accelerator whose build it adds to.
        index: The URL of the index its packages come from (its ``[[tool.uv.index]]``).
        packages: Its requirements.
        label: How messages name what it installs (lm-eval's: ``experimental internal-only hip-ep builds``), rather
            than by its packages, which may be internal names.
        without: What a build without it cannot do.
    """

    name: str
    accelerator: Accelerator
    index: str
    packages: tuple[str, ...]
    label: str
    without: str

    TIMEOUT: ClassVar[float] = 5.0
    """Seconds the index has to answer."""

    @classmethod
    def of(cls, lock: Path) -> tuple[OptionalExtra, ...]:
        """The optional extras ``lock`` declares."""
        project = tomllib.loads((lock / "pyproject.toml").read_text(encoding="utf-8"))
        tool = project.get("tool", {})
        indexes = {index["name"]: index["url"] for index in tool.get("uv", {}).get("index", [])}
        requirements = project.get("project", {}).get("optional-dependencies", {})
        declared = tool.get("quark-eval", {}).get("optional-extras", {})
        for name in declared:
            if not re.fullmatch(_EXTRA_NAME, name):
                raise ValueError(
                    f"{lock / 'pyproject.toml'}: [tool.quark-eval.optional-extras.{name}]: an optional extra's name is "
                    "lowercase letters, digits and '-' (not first), as the name of a venv with it carries it."
                )
        return tuple(
            cls(
                name,
                Accelerator(spec["accelerator"]),
                indexes[spec["index"]],
                tuple(requirements[name]),
                spec["label"],
                spec["without"],
            )
            for name, spec in declared.items()
        )

    def unreachable(self) -> str | None:
        """Why its index does not answer from this machine, or None when it does."""
        return _unreachable(self.index)


@dataclass(frozen=True)
class LeftOutExtra:
    """An optional extra a venv is built without, because its index does not answer."""

    extra: OptionalExtra
    reason: str
    """Why the index does not answer."""

    def describe(self) -> str:
        return (
            f"{self.extra.index} does not answer from this machine ({self.reason}), so its {self.extra.accelerator} "
            f"venv is built without the '{self.extra.name}' extra ({self.extra.label})"
        )

    def warning(self, backend: str) -> ReducedBuildWarning:
        return ReducedBuildWarning(
            f"backend '{backend}': {self.describe()}: {self.extra.without}. Where that index answers, the venv is "
            "built with it."
        )


@dataclass(frozen=True)
class OptionalExtras:
    """The optional extras (:py:class:`OptionalExtra`) a venv gets, and the ones it is built without."""

    added: tuple[str, ...] = ()
    left_out: tuple[LeftOutExtra, ...] = ()


@dataclass(frozen=True)
class Venv:
    """One backend virtualenv in the cache, ``<backend>-<lock digest>[-<accelerator>[+<extra>...]]``: the
    ready marker a finished build leaves in it, and the lock file next to it that whoever
    builds or removes it holds."""

    path: Path

    READY: ClassVar[str] = ".quark-eval-ready"

    @property
    def python(self) -> Path:
        return self.path / Host.current().venv_python

    @property
    def backend(self) -> str:
        match = _VENV_NAME.match(self.path.name)
        return match["backend"] if match else self.path.name

    @property
    def accelerator(self) -> Accelerator | None:
        match = _VENV_NAME.match(self.path.name)
        return Accelerator(match["accelerator"]) if match and match["accelerator"] else None

    @property
    def extras(self) -> tuple[str, ...]:
        """The optional extras it was built with (:py:class:`OptionalExtra`), as its name has them."""
        match = _VENV_NAME.match(self.path.name)
        return tuple(match["extras"].split("+")[1:]) if match and match["extras"] else ()

    @property
    def lock_digest(self) -> str | None:
        """The digest of the lock files it was built from (``VenvCache.venv``), as its name has it."""
        match = _VENV_NAME.match(self.path.name)
        return match["digest"] if match else None

    @property
    def lock_file(self) -> Path:
        """Next to the venv, not in it: building and removing both delete the venv."""
        return self.path.with_name(self.path.name + ".lock")

    @property
    def is_built(self) -> bool:
        """A build finished: the ready marker is there."""
        return (self.path / self.READY).exists()

    @property
    def is_ready(self) -> bool:
        """Built, and its interpreter still there. ``exists()`` is False for a dangling link,
        e.g. once the base Python it pointed to is removed."""
        return self.is_built and self.python.exists()

    @property
    def is_being_built(self) -> bool:
        """True while some process holds the lock, i.e. is building (or removing) it right now."""
        return Host.current().file_lock(self.lock_file).is_held

    def size(self) -> int:
        """Bytes on disk, hard links counted once; files removed meanwhile are skipped."""
        seen: set[tuple[int, int]] = set()
        total = 0
        for root, _, files in os.walk(self.path):
            for name in files:
                try:
                    st = os.lstat(os.path.join(root, name))
                except FileNotFoundError:  # removed by a concurrent build or cleanup
                    continue
                if (st.st_dev, st.st_ino) not in seen:
                    seen.add((st.st_dev, st.st_ino))
                    total += st.st_size
        return total

    def lock(self, *, wait: bool) -> AbstractContextManager[bool]:
        """Hold the venv's lock, waiting for it or, with ``wait=False``, yielding False if
        someone else holds it. The OS releases it if the holder dies, so it never goes stale."""
        return Host.current().file_lock(self.lock_file).hold(wait=wait)

    @staticmethod
    def installs_packages(lock: Path) -> bool:
        """Whether a venv built from ``lock`` gets any package: echo's lock, say, requires none."""
        project = tomllib.loads((lock / "pyproject.toml").read_text(encoding="utf-8")).get("project", {})
        return bool(project.get("dependencies") or project.get("optional-dependencies"))

    def build(
        self,
        backend: str,
        lock: Path,
        accelerator: Accelerator | None,
        output: IO[bytes] | None = None,
        extras: tuple[str, ...] = (),
    ) -> None:
        """Build the venv from ``lock`` with ``uv sync --frozen`` (plus ``--extra
        <accelerator>`` and ``--extra`` each of ``extras``) unless it is ready. A lock that
        installs packages says so first with a ``BackendInstallWarning``; whether the user
        accepted the install is checked before a run starts (:py:class:`InstallConsent`), not
        here. Concurrent builds
        run once: the others wait, then find it ready. With ``output``, what the build printed is
        also written to it (a server's log), whether it succeeded or not."""
        if self.is_ready:
            return
        with self.lock(wait=True):
            if self.is_ready:
                return
            if self.installs_packages(lock):
                warnings.warn(
                    BackendInstallWarning(
                        f"installing '{backend}' and its dependencies, as its lock pins them (and the Python it "
                        f"needs, if this machine has none), into {self.path}, as accepted. Later runs reuse it while "
                        f"its lock is unchanged; `{Command.of('envs clean')}` removes what no run uses."
                    ),
                    stacklevel=2,
                )
            # --system-certs: trust what the machine trusts, as pip and curl do. lm-eval's hip-ep
            # extra comes from pypi.quark.amd.com, whose AMD-IAM certificate is in AMD machines'
            # certificate store but not in the roots uv ships with.
            # With ``output`` (a server's log, read while the build runs) uv's progress is not quiet.
            argv = [find_uv_bin(), "sync", "--frozen", *([] if output else ["--quiet"]), "--system-certs"]
            argv += ["--project", str(lock)]
            for extra in (str(accelerator), *extras) if accelerator else ():
                argv += ["--extra", extra]
            shutil.rmtree(self.path, ignore_errors=True)
            environ = Host.current().build_environ({**backend_environ(), "UV_PROJECT_ENVIRONMENT": str(self.path)})
            if output is None:
                proc = subprocess.run(argv, capture_output=True, encoding="utf-8", errors="replace", env=environ)
                returncode, tail = proc.returncode, (proc.stderr.strip() or proc.stdout.strip()).splitlines()[-15:]
            else:
                returncode, tail = self._stream(argv, environ, output)
            if returncode != 0:
                raise EnvironmentBuildError(
                    f"building the '{backend}' venv failed: {' '.join(argv)}\n" + "\n".join(tail)
                )
            (self.path / self.READY).touch()

    @staticmethod
    def _stream(argv: list[str], environ: dict[str, str], output: IO[bytes]) -> tuple[int, list[str]]:
        """Run ``argv``, writing what it prints (stderr with stdout) to ``output`` line by line as it
        comes, so a build of minutes does not leave the log empty. Returns its exit status and the
        last 15 lines."""
        output.write(f"$ {' '.join(argv)}\n".encode())
        output.flush()
        tail: deque[str] = deque(maxlen=15)
        with subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=environ) as proc:
            assert proc.stdout is not None
            for line in proc.stdout:
                output.write(line)
                output.flush()
                tail.append(line.decode("utf-8", "replace").rstrip())
        return proc.returncode, list(tail)

    def remove(self, *, unless_built: bool = False) -> bool:
        """Remove the venv and its lock file unless a build holds it now (or, with
        ``unless_built``, a build finished it meanwhile); the lock makes the check and the
        removal one step. Returns whether it was removed."""
        lock = Host.current().file_lock(self.lock_file)
        with lock.hold(wait=False) as held:
            if not held or (unless_built and self.is_built):
                return False
            shutil.rmtree(self.path, ignore_errors=True)
            lock.discard()
        return True


class InstallConsent:
    """Whether the user accepts that quark-eval installs the backends, and the engines it launches
    servers with, that a run needs and that are not installed yet: no evaluator comes with
    quark-eval, so it installs one only with consent. Given by ``Evaluator(accept_backend_install=)``
    (the CLI's ``--accept-backend-install``, or its prompt), else by ``QUARK_EVAL_ACCEPT_BACKEND_INSTALL``:
    ``1`` accepts, ``0`` or unset does not."""

    VAR: ClassVar[str] = ACCEPT_INSTALL_VAR

    @classmethod
    def from_environ(cls, environ: Mapping[str, str] | None = None) -> bool:
        """What ``QUARK_EVAL_ACCEPT_BACKEND_INSTALL`` says; any value but ``1``, ``0`` or empty is an error,
        never read as one or the other."""
        value = (os.environ if environ is None else environ).get(cls.VAR, "")
        if value not in ("", "0", "1"):
            raise ConfigError(
                f"{cls.VAR}={value!r}: set it to 1 to accept that quark-eval installs the backends a run needs, "
                "or to 0 (or unset it) to be asked."
            )
        return value == "1"


@dataclass(frozen=True)
class CachedVenv:
    """A venv as ``VenvCache.entries`` found it: its status then, and its size."""

    venv: Venv
    status: EnvStatus
    size: int

    @property
    def path(self) -> Path:
        return self.venv.path

    @property
    def backend(self) -> str:
        return self.venv.backend

    @property
    def accelerator(self) -> Accelerator | None:
        return self.venv.accelerator

    def remove(self) -> bool:
        """Remove it unless a run builds it now, or finished building it since it was listed
        as incomplete. Returns whether it was removed."""
        return self.venv.remove(unless_built=self.status is EnvStatus.INCOMPLETE)


@dataclass(frozen=True)
class VenvCache:
    """The directory of backend venvs: which venv each backend's lock gets, building it, and
    what is in it."""

    root: Path

    LOCK_FILES: ClassVar[tuple[str, ...]] = ("pyproject.toml", "uv.lock")

    @classmethod
    def default(cls) -> VenvCache:
        """The cache an ``Evaluator`` made current (``activate``); else ``$QUARK_EVAL_CACHE/envs``,
        or ``~/.cache/quark-eval/envs``."""
        active = _ACTIVE.get()
        if active is not None:
            return active
        return cls.under(Path(os.environ.get(CACHE_VAR, str(Path.home() / ".cache" / "quark-eval"))))

    @classmethod
    def under(cls, cache_dir: str | Path) -> VenvCache:
        """The venvs in quark-eval's cache directory ``cache_dir`` (what ``QUARK_EVAL_CACHE`` names).
        A relative ``cache_dir`` is taken from the current directory now: a backend runs in its
        workload's directory, where a relative interpreter path would name another file."""
        return cls(Path(cache_dir).expanduser().absolute() / "envs")

    @contextmanager
    def activate(self) -> Iterator[VenvCache]:
        """Make this the cache ``default()`` returns, in this thread or task, until the block ends."""
        token = _ACTIVE.set(self)
        try:
            yield self
        finally:
            _ACTIVE.reset(token)

    def venv(
        self, backend: str, lock: Path, accelerator: Accelerator | None = None, extras: tuple[str, ...] = ()
    ) -> Venv:
        """The venv ``backend`` gets from ``lock`` (and ``accelerator``, with its optional ``extras``), ignoring
        overrides."""
        digest = hashlib.sha256()
        for name in self.LOCK_FILES:
            digest.update((lock / name).read_bytes())
        suffix = f"-{accelerator}{''.join(f'+{extra}' for extra in extras)}" if accelerator else ""
        return Venv(self.root / f"{backend}-{digest.hexdigest()[:12]}{suffix}")

    def interpreter(
        self, backend: str, lock: Path, accelerator: Accelerator | None = None, extras: tuple[str, ...] = ()
    ) -> Path:
        """The interpreter ``backend`` runs in: the one ``pin_interpreters`` fixes, else the
        override if set, else its venv's. Nothing is built here; see ``ensure``."""
        pinned = (_PINNED.get() or {}).get(backend)
        if pinned is not None:
            return pinned
        override = os.environ.get(override_var(backend))
        # Absolute, from where quark-eval was started: a backend's phases run in their own
        # working directory, where a relative path would name another file or none.
        return Path(override).absolute() if override else self.venv(backend, lock, accelerator, extras).python

    def optional_extras(self, backend: str, lock: Path, accelerator: Accelerator | None) -> OptionalExtras:
        """The optional extras (:py:class:`OptionalExtra`) of ``lock`` that ``backend``'s venv for ``accelerator``
        gets: each whose venv is built already, or whose index answers. Each other is left out, which the plan
        says with a ``ReducedBuildWarning``. None for an interpreter the user set
        (``QUARK_EVAL_<BACKEND>_PYTHON``): quark-eval builds nothing for it. For an interpreter
        ``pin_interpreters`` fixes (the one a plan recorded, an image's ``python``), the extras its venv was built
        with, as its name says, and none for any other: what it has is settled, so no index is asked."""
        pinned = (_PINNED.get() or {}).get(backend)
        if pinned is not None and accelerator is not None:
            built = next((venv for venv in self.builds(backend, lock, [accelerator]) if venv.python == pinned), None)
            return OptionalExtras(built.extras if built is not None else ())
        if accelerator is None or os.environ.get(override_var(backend)):
            return OptionalExtras()
        added: list[str] = []
        left_out: list[LeftOutExtra] = []
        for extra in OptionalExtra.of(lock):
            if extra.accelerator is not accelerator:
                continue
            reason = (
                None if self.venv(backend, lock, accelerator, (*added, extra.name)).is_ready else extra.unreachable()
            )
            if reason is None:
                added.append(extra.name)
            else:
                left_out.append(LeftOutExtra(extra, reason))
        return OptionalExtras(tuple(added), tuple(left_out))

    def builds(self, backend: str, lock: Path, accelerators: Iterable[Accelerator | None]) -> set[Venv]:
        """Every venv ``lock`` builds today for ``backend`` on one of ``accelerators``: with and without each
        combination of its optional extras, since which it gets depends on the machine."""
        optional = OptionalExtra.of(lock)
        found = set()
        for accelerator in accelerators:
            names = [extra.name for extra in optional if extra.accelerator is accelerator]
            for count in range(len(names) + 1):
                found |= {self.venv(backend, lock, accelerator, c) for c in itertools.combinations(names, count)}
        return found

    def ensure(
        self,
        backend: str,
        python: Path,
        lock: Path | None,
        accelerator: Accelerator | None = None,
        packages: tuple[str, ...] = (),
        output: IO[bytes] | None = None,
        extras: tuple[str, ...] = (),
    ) -> Path:
        """Make ``python`` usable for ``backend`` and return it. ``output`` takes what a build prints
        (``Venv.build``).

        Any interpreter other than the venv ``lock`` builds (an override, wherever it lives)
        is used as-is, nothing is built, and it must pass ``InterpreterOverride.check`` (with
        ``packages``, the evaluators' distributions, when known). That venv is built if it is not ready:
        one half-built by an interrupted or failed sync, or whose interpreter is gone, is rebuilt.
        """
        if lock is None or python != self.venv(backend, lock, accelerator, extras).python:
            InterpreterOverride(override_var(backend), python, packages).check()
            return python
        self.venv(backend, lock, accelerator, extras).build(backend, lock, accelerator, output, extras)
        return python

    def entries(self, current: dict[str, set[Venv]]) -> list[CachedVenv]:
        """Every venv in the cache, classified against ``current``: each installed backend's
        name mapped to the venvs its lock builds today."""
        if not self.root.is_dir():
            return []
        found = []
        for path in sorted(p for p in self.root.iterdir() if p.is_dir()):
            venv = Venv(path)
            found.append(CachedVenv(venv, self._status(venv, current), venv.size()))
        return found

    @staticmethod
    def _status(venv: Venv, current: dict[str, set[Venv]]) -> EnvStatus:
        if venv.is_being_built:  # first: a live build is never removable, whoever's backend it is
            return EnvStatus.BUILDING
        if venv.backend not in current:
            return EnvStatus.UNKNOWN
        if not venv.is_built:
            return EnvStatus.INCOMPLETE
        return EnvStatus.CURRENT if venv in current[venv.backend] else EnvStatus.STALE


_ACTIVE: ContextVar[VenvCache | None] = ContextVar("quark_eval_venv_cache", default=None)
_PINNED: ContextVar[Mapping[str, Path] | None] = ContextVar("quark_eval_pinned_interpreters", default=None)


@contextmanager
def pin_interpreters(pins: Mapping[str, Path]) -> Iterator[None]:
    """Make ``VenvCache.interpreter`` return ``pins[backend]`` for each backend in ``pins``, in this
    thread or task, until the block ends, whatever ``QUARK_EVAL_<BACKEND>_PYTHON`` says by then.
    A plan runs its workloads on the interpreters it recorded, so a build repeated at run time
    uses those and not the environment's current ones."""
    token = _PINNED.set({**(_PINNED.get() or {}), **pins})
    try:
        yield
    finally:
        _PINNED.reset(token)
