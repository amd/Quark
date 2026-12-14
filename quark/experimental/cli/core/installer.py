#
# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

"""The only code that changes environments on disk (QUARK-681 D4).

:py:class:`Installer` is the port; :py:class:`UvInstaller` is the uv implementation. Tests use a
fake that records calls. A recipe's packages come from its project's ``uv.lock``
(``uv sync --frozen``), so every venv built from the same lock holds the same versions,
with torch from the index its accelerator extra names. The project decides amd-quark too
(:py:func:`quark_pin`):

* a *pinned* project (a frozen recipe) requires ``amd-quark==<release>``, so the lock holds that
  release and ``sync`` installs it like any other package: the recipe keeps running on the Quark it
  was validated with, whatever Quark the host has;
* a *current* project (the default) lists Quark's own requirements instead, the
  ``requirements.txt`` of the Quark it ships in, so the lock holds exactly what that Quark needs.
  :py:meth:`Installer.install_quark` then adds the host's amd-quark, the release or nightly this
  quark-cli belongs to, without dependencies, and checks that the lock met them. A current project
  cannot pin its own release: it does not exist yet while the release is developed.

Quark is never built here: a checkout runs with ``--no-venv`` or ``--venv``.
"""

from __future__ import annotations

import os
import subprocess
import tomllib
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Protocol

from packaging.requirements import InvalidRequirement, Requirement
from packaging.version import InvalidVersion, Version

from quark.experimental.cli.core.errors import EnvironmentBuildError
from quark.experimental.cli.core.host import HOST_PYTHON_VARS, Host
from quark.experimental.cli.core.output import RunOutput

LOCKED_QUARK = "amd-quark"

_INDEX_HINT = (
    " If amd-quark came from another index than PyPI (AMD's wheels, a nightly), set UV_INDEX to that"
    " index (https://docs.astral.sh/uv/reference/environment/#uv_index) and run again, or run in"
    " this environment with --no-venv."
)
_INDEX_VARS = ("UV_INDEX", "UV_DEFAULT_INDEX", "UV_INDEX_URL", "UV_EXTRA_INDEX_URL")


def quark_pin(project: Path) -> str | None:
    """The ``amd-quark==<release>`` a pinned project requires (a frozen recipe), else ``None``: a
    current project, whose venv gets the host's amd-quark (see the module's docstring)."""
    data = tomllib.loads((project / "pyproject.toml").read_text(encoding="utf-8"))
    for line in data.get("project", {}).get("dependencies", []):
        try:
            requirement = Requirement(line)
        except InvalidRequirement:
            continue
        if requirement.name.lower().replace("_", "-") == LOCKED_QUARK:
            return str(requirement)
    return None


def off_pypi_release(quark: Sequence[str]) -> str | None:
    """The ``name==version`` of an index release PyPI cannot have, a nightly or a dev or local
    version, when uv is told of no other index; ``None`` otherwise. The index it was installed
    from is not recorded anywhere, so such a request is refused before anything is installed."""
    if len(quark) != 1 or "==" not in quark[0] or " @ " in quark[0] or any(os.environ.get(v) for v in _INDEX_VARS):
        return None
    name, version = quark[0].split("==", 1)
    try:
        parsed = Version(version)
    except InvalidVersion:
        return None
    return quark[0] if name != LOCKED_QUARK or parsed.is_devrelease or parsed.local else None


class Installer(Protocol):
    """What builds a managed venv; :py:class:`UvInstaller` in quark-cli, a fake in tests. Every step
    raises :py:class:`~quark.experimental.cli.core.errors.EnvironmentBuildError` when it fails."""

    def create_venv(self, venv_dir: Path, base_python: Path) -> None:
        """Create an empty venv at ``venv_dir`` from ``base_python``."""
        ...

    def sync(self, venv_dir: Path, python: Path, project: Path, extras: Sequence[str], *, exact: bool) -> None:
        """Install the locked packages of ``project`` (its ``uv.lock``) with ``extras``: amd-quark too
        when the project pins it."""
        ...

    def install_quark(self, python: Path, quark: Sequence[str]) -> None:
        """Install the host's amd-quark (``quark``: ``uv pip install`` arguments) into a current
        project's venv without its dependencies, then check that the lock installed all of them."""
        ...

    def check_import(self, python: Path, module: str) -> None:
        """Check that ``python`` can import ``module``."""
        ...


class UvInstaller:
    """``uv`` is the path to uv, or a function that finds it: then uv is looked up only when
    something is installed, so running in the current environment or a ready venv needs no uv.
    ``output`` is where uv's own output goes (see :py:mod:`~quark.experimental.cli.core.output`)."""

    def __init__(self, uv: str | Callable[[], str], output: RunOutput | None = None) -> None:
        self._uv = uv
        self.output = output or RunOutput()

    @property
    def uv(self) -> str:
        if callable(self._uv):
            self._uv = self._uv()
        return self._uv

    def create_venv(self, venv_dir: Path, base_python: Path) -> None:
        cmd = [self.uv, "venv", "--no-python-downloads", "--python", str(base_python), str(venv_dir)]
        self._run(cmd, "create the venv")

    def sync(self, venv_dir: Path, python: Path, project: Path, extras: Sequence[str], *, exact: bool) -> None:
        """Install the locked packages. ``--python`` makes uv fail on an interpreter the project
        does not support, instead of replacing the venv; ``exact=False`` keeps packages the lock
        does not list (a user's own venv)."""
        cmd = [self.uv, "sync", "--project", str(project), "--frozen", "--no-install-project", "--no-python-downloads"]
        cmd += ["--python", str(python)]
        cmd += [arg for extra in extras for arg in ("--extra", extra)]
        if not exact:
            cmd.append("--inexact")
        self._run(cmd, "install the locked packages", env={**os.environ, "UV_PROJECT_ENVIRONMENT": str(venv_dir)})

    def install_quark(self, python: Path, quark: Sequence[str]) -> None:
        # The lock already holds Quark's requirements (the project lists them), so nothing but
        # amd-quark is installed here; a wheel only, as a build would compile Quark's kernels
        # against whatever torch it fetched.
        pip = [self.uv, "pip", "install", "--python", str(python), "--no-deps"]
        pip += ["--only-binary", quark[0].split("==", 1)[0]]
        self._run([*pip, *quark], "install amd-quark", hint=_INDEX_HINT)
        self._run(
            [self.uv, "pip", "check", "--python", str(python)],
            "find every requirement of this amd-quark in the locked packages",
            hint=" The project's pyproject.toml must list the requirements.txt of the Quark it ships in; "
            "run `uv lock` there after changing it.",
        )

    def check_import(self, python: Path, module: str) -> None:
        """Neither the working directory (``-P``; a Quark checkout, say) nor the host's
        ``PYTHONPATH`` may stand in for the venv's packages."""
        environ = {k: v for k, v in os.environ.items() if k not in HOST_PYTHON_VARS}
        self._run([str(python), "-P", "-c", f"import {module}"], f"import {module} in the new environment", environ)

    def _run(self, cmd: list[str], what: str, env: Mapping[str, str] | None = None, hint: str = "") -> None:
        environ = Host.current().build_environ(os.environ if env is None else env)
        if subprocess.run(cmd, env=environ, **self.output.streams()).returncode != 0:
            if self.output.mode == "log":  # the API: the failure's own output is in the run's log
                raise EnvironmentBuildError(
                    f"Failed to {what}. Its output is in {self.output.log}.{hint}",
                    command=cmd,
                    log=str(self.output.log),
                )
            raise EnvironmentBuildError(f"Failed to {what}.{hint}", command=cmd)
