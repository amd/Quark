#
# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

"""Where a recipe runs: one small strategy class per mode (QUARK-681 D4).

Two kinds of use, two kinds of environment:

* production, everything pinned: :py:class:`ManagedVenv`, an isolated venv under ``<cache>/venvs``
  (:py:func:`default_cache_root`) with the packages of the recipe's project (the deepest
  ``pyproject.toml`` + ``uv.lock`` on its path, usually its family's: the accelerator's extra
  ``cpu``, ``cuda`` or ``rocm`` plus the recipe's own ``extras``) and amd-quark: the release the
  project pins (a frozen recipe), else the release or nightly this quark-cli belongs to, from an
  index (see ``core/installer.py``). Keyed by the project + extras +
  Python (version, platform, base interpreter) + that amd-quark + accelerator; recipes of one family
  that need no extra of their own share it.
* development and CI, the user's own environment as it is: :py:class:`CurrentInterpreter`, this
  Python in-process (``--no-venv``, tests, notebooks), or :py:class:`ExistingVenv`, a venv the user
  prepared (``--venv PATH``). quark-cli installs nothing into either, so a Quark checkout or a
  build of one runs there, never in a managed venv.

``plan()`` is pure: it describes what would happen and never touches the environment.
``prepare()`` makes it so through an :py:class:`Installer`, under a :py:class:`FileLock` so concurrent
runs never install into the same venv at once; ``session()`` also keeps it so while the caller
runs in it. Nothing here prompts or prints: right before installing, under the lock, an
environment calls the caller's ``approve`` callback, which raises to refuse
(``EnvPlan.needs_confirmation`` tells the caller in advance). A container strategy (QUARK-1594)
would be one more subclass.

``api.plan()`` picks the strategy from its ``environment`` argument and puts its
:py:class:`EnvPlan` in the plan:

>>> plan = CurrentInterpreter(HostProbe()).plan()
>>> plan.kind, plan.in_process, plan.needs_confirmation
('current', True, False)
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import sys
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

from quark.experimental.cli.core.errors import EnvironmentBuildError, ValidationError
from quark.experimental.cli.core.host import Host, HostProbe
from quark.experimental.cli.core.installer import Installer, off_pypi_release, quark_pin
from quark.experimental.cli.core.lock import FileLock
from quark.experimental.cli.core.output import RunOutput
from quark.experimental.cli.core.runner import InProcessRunner, Runner, SubprocessRunner

READY_MARKER = ".quark-cli-ready"

Approve = Callable[[], None]
"""Called right before anything is installed; raises (``ConfirmationRequired``) to refuse."""


def approved() -> None:
    """The ``approve`` of a caller that approved in advance (``yes=True``)."""


CACHE_VAR = "QUARK_CLI_CACHE"


def default_cache_root() -> Path:
    """``$QUARK_CLI_CACHE``, else ``quark-cli`` in the user's cache directory (``$XDG_CACHE_HOME``
    or ``~/.cache`` on Linux, ``~/Library/Caches`` on macOS, ``%LOCALAPPDATA%`` on Windows). A
    short ``$QUARK_CLI_CACHE`` keeps torch's deepest files under Windows' 260-character path limit
    when long paths are off."""
    override = os.environ.get(CACHE_VAR)
    return Path(override) if override else Host.current().cache_root() / "quark-cli"


def venv_python(venv_dir: Path) -> Path:
    """The interpreter of a venv: ``bin/python`` on POSIX, ``Scripts/python.exe`` on Windows."""
    return venv_dir / Host.current().venv_python


def remove_tree(path: Path) -> None:
    """``shutil.rmtree`` that also removes read-only files (git objects in a venv on Windows)."""

    def make_writable_and_retry(function: Callable[..., Any], target: str, *_: Any) -> None:
        os.chmod(target, stat.S_IWRITE)
        function(target)

    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=make_writable_and_retry)
    else:  # pragma: no cover - Python 3.11
        shutil.rmtree(path, onerror=make_writable_and_retry)


def project_sha256(project: Path) -> str:
    """Hash of what decides a venv's packages: the project's ``pyproject.toml`` and ``uv.lock``."""
    digest = hashlib.sha256()
    for name in ("pyproject.toml", "uv.lock"):
        digest.update((project / name).read_bytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class EnvPlan:
    """What running in this environment implies: ``Plan.environment``, shown by ``--dry-run``
    (``data.environment``) so the user sees, before approving, where the recipe runs and whether
    something must be installed first."""

    kind: Literal["current", "existing", "managed"]
    """``managed`` (the recipe's pinned venv), ``current`` (``--no-venv``) or ``existing`` (``--venv PATH``)."""
    python: Path
    """The interpreter the recipe runs with."""
    in_process: bool
    """Whether it runs in this process (only ``current``)."""
    reuse: bool = True
    """Whether the environment is ready as it is; ``False`` for a managed venv that must be built."""
    venv_dir: Path | None = None
    """The venv's directory (``managed`` and ``existing``)."""
    project: Path | None = None
    """The directory of the ``pyproject.toml`` + ``uv.lock`` a managed venv is built from."""
    extras: tuple[str, ...] = ()
    """The project extras a managed venv installs: the accelerator's, then the recipe's own."""
    quark: tuple[str, ...] = ()
    """How amd-quark is installed into a managed venv (``amd-quark==0.14``): the project's pinned
    release, or this quark-cli's own."""
    accelerator: str | None = None
    """The accelerator detected (``cuda``, ``rocm``, ``cpu``), or ``QUARK_CLI_ACCELERATOR``."""
    key_inputs: Mapping[str, str] = field(default_factory=dict)
    """What names a managed venv: a change to any of these builds another one."""

    @property
    def needs_confirmation(self) -> bool:
        """Anything that installs packages needs approval (a prompt, ``--yes`` or ``yes=True``)."""
        return not self.reuse

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable form, with ``needs_confirmation``."""
        data = asdict(self)
        for name in ("python", "venv_dir", "project"):
            data[name] = str(data[name]) if data[name] is not None else None
        data["key_inputs"] = dict(self.key_inputs)
        data["needs_confirmation"] = self.needs_confirmation
        return data


class Environment(ABC):
    """One way to run a recipe; see the module's docstring for the three strategies."""

    @abstractmethod
    def plan(self) -> EnvPlan:
        """Describe the environment without changing anything."""

    @abstractmethod
    def prepare(self, installer: Installer, approve: Approve = approved) -> Path:
        """Make the environment ready and return its Python interpreter."""

    @contextmanager
    def session(self, installer: Installer, approve: Approve = approved) -> Iterator[Path]:
        """:py:meth:`prepare`, then keep the environment as it is until the caller's run ends."""
        yield self.prepare(installer, approve)

    def runner(self, python: Path, output: RunOutput) -> Runner:
        """What runs the recipe here: a process with the environment's interpreter, ``python``."""
        return SubprocessRunner(python, output)


class CurrentInterpreter(Environment):
    """This Python, as it is, in this process (``--no-venv``): for development, CI that tests its
    own build of Quark, notebooks and tests. Installs nothing."""

    def __init__(self, probe: HostProbe) -> None:
        self.probe = probe

    def plan(self) -> EnvPlan:
        return EnvPlan(kind="current", python=self.probe.python, in_process=True)

    def prepare(self, installer: Installer, approve: Approve = approved) -> Path:
        return self.probe.python

    def runner(self, python: Path, output: RunOutput) -> Runner:
        """This process: no interpreter to start, nothing to install."""
        return InProcessRunner(output)


class ExistingVenv(Environment):
    """A venv the user prepared (``--venv PATH``), used as it is: quark-cli installs nothing into it,
    so its packages and its Quark are the user's. The recipe runs there in a child process."""

    def __init__(self, venv_dir: Path, probe: HostProbe) -> None:
        self.venv_dir = Path(os.path.abspath(venv_dir))
        self.probe = probe

    def plan(self) -> EnvPlan:
        if not venv_python(self.venv_dir).exists():
            raise ValidationError(f"--venv {self.venv_dir}: no Python interpreter found in this directory.")
        return EnvPlan(kind="existing", python=venv_python(self.venv_dir), in_process=False, venv_dir=self.venv_dir)

    def prepare(self, installer: Installer, approve: Approve = approved) -> Path:
        python = venv_python(self.venv_dir)
        try:
            installer.check_import(python, "quark.experimental.cli.core.child")
        except EnvironmentBuildError as e:
            raise EnvironmentBuildError(
                f"--venv {self.venv_dir}: its Python cannot run quark-cli recipes. Install amd-quark there, "
                "the version this quark-cli belongs to, or run in this environment with --no-venv.",
                **e.details,
            ) from None
        return python


def index_release(quark: Sequence[str]) -> bool:
    """Whether ``quark`` (``uv pip install`` arguments) names a release on an index: ``name==version``."""
    return len(quark) == 1 and "==" in quark[0] and " @ " not in quark[0] and not quark[0].startswith("-")


class ManagedVenv(Environment):
    """Isolated venv, reused while its key inputs are unchanged. amd-quark comes from an index only:
    the release a pinned project names, or this quark-cli's own release or nightly. A checkout, a
    local build or a URL is never built into it (run those with ``--no-venv`` or ``--venv``); a
    pinned project's recipe runs from a checkout too, as it does not use the host's Quark."""

    def __init__(
        self,
        cache_root: Path,
        subcommand: str,
        project: Path | None,
        extras: Sequence[str],
        probe: HostProbe,
        lock_timeout: float = 3600.0,
    ) -> None:
        self.project = project
        self.recipe_extras = tuple(extras)
        self.probe = probe
        self.lock_timeout = lock_timeout
        self.planned = self.key_inputs()
        key = hashlib.sha256(json.dumps(self.planned, sort_keys=True).encode()).hexdigest()[:16]
        self.venv_dir = Path(os.path.abspath(cache_root)) / "venvs" / subcommand / key

    @property
    def extras(self) -> tuple[str, ...]:
        """The accelerator's extra, then the recipe's own."""
        return (self.probe.accelerator_extra, *self.recipe_extras)

    def key_inputs(self) -> dict[str, str]:
        return {
            "project_sha256": project_sha256(self._locked_project()),
            "extras": ",".join(self.extras),
            "python": self.probe.python_version,
            "interpreter": self.probe.interpreter,
            "quark": " ".join(self.quark),
            "accelerator": self.probe.accelerator,
        }

    @property
    def pinned(self) -> str | None:
        """The ``amd-quark==<release>`` the project pins (a frozen recipe), else ``None``."""
        return quark_pin(self._locked_project())

    @property
    def quark(self) -> tuple[str, ...]:
        """The amd-quark the venv holds: the project's pin, else this quark-cli's own."""
        return (self.pinned,) if self.pinned else self.probe.quark_install_spec

    @property
    def ready(self) -> bool:
        """Built completely, and its interpreter is still there."""
        return (self.venv_dir / READY_MARKER).is_file() and venv_python(self.venv_dir).exists()

    def plan(self) -> EnvPlan:
        return replace(self._install_plan(reuse=self.ready), key_inputs=self.planned)

    def prepare(self, installer: Installer, approve: Approve = approved) -> Path:
        python = venv_python(self.venv_dir)
        with FileLock(self.venv_dir.with_name(self.venv_dir.name + ".lock"), timeout=self.lock_timeout):
            if self.ready:  # built by another process while we waited
                return python
            if self.key_inputs() != self.planned:
                raise EnvironmentBuildError(
                    f"The recipe's environment changed since it was planned ({self.project}); plan the run again."
                )
            approve()
            if self.venv_dir.exists():
                remove_tree(self.venv_dir)  # half-built by an interrupted or failed run
            installer.create_venv(self.venv_dir, self.probe.python)
            self._install(installer, python)
            installer.check_import(python, "quark")
            marker = json.dumps(self.planned, indent=2) + "\n"
            (self.venv_dir / READY_MARKER).write_text(marker, encoding="utf-8")
        return python

    @contextmanager
    def session(self, installer: Installer, approve: Approve = approved) -> Iterator[Path]:
        """A ready managed venv never changes, so nothing is held while the caller runs."""
        yield self.prepare(installer, approve)

    def _locked_project(self) -> Path:
        if self.project is None:
            raise ValidationError(
                "This recipe declares no environment (pyproject.toml + uv.lock in its family directory); "
                "run it in the current environment with --no-venv."
            )
        if not (self.project / "uv.lock").is_file():
            raise ValidationError(f"{self.project}/pyproject.toml has no uv.lock next to it; run `uv lock` there.")
        return self.project

    @staticmethod
    def _check_host_quark(quark: tuple[str, ...], reuse: bool) -> None:
        if not index_release(quark):
            raise EnvironmentBuildError(
                f"This Python's Quark is {' '.join(quark)}, not a release from an index, and a managed venv "
                "installs amd-quark from an index only (PyPI, or the nightly index with UV_INDEX). Run a Quark "
                "checkout or build in this environment with --no-venv, or in a venv you prepared with --venv PATH.",
                quark=list(quark),
            )
        unreachable = None if reuse else off_pypi_release(quark)
        if unreachable:
            raise EnvironmentBuildError(
                f"This Python has {unreachable}, which is not on PyPI, and uv is told of no other index, so it "
                "cannot be installed into the recipe's venv. Set UV_INDEX to the index it came from, or run in "
                "this environment with --no-venv."
            )

    def _install(self, installer: Installer, python: Path) -> None:
        project = self._locked_project()
        installer.sync(self.venv_dir, python, project, self.extras, exact=True)
        if not self.pinned:  # a pinned project's lock holds its amd-quark: sync installed it
            installer.install_quark(python, self.quark)

    def _install_plan(self, reuse: bool) -> EnvPlan:
        quark = self.quark
        if not self.pinned:  # the host's Quark goes in, so it must be a release on a reachable index
            self._check_host_quark(quark, reuse)
        return EnvPlan(
            kind="managed",
            python=venv_python(self.venv_dir),
            in_process=False,
            reuse=reuse,
            venv_dir=self.venv_dir,
            project=self._locked_project(),
            extras=self.extras,
            quark=quark,
            accelerator=self.probe.accelerator,
        )
