# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""What a backend is, as ``quark-eval ls`` and ``quark-eval <backend> info`` show it.

``BackendDescription`` is the typed form of ``BackendAdapter.describe()``: ``str()`` is the
``info`` text and ``to_dict()`` the ``info --json`` object.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from .backend import BackendAdapter
from .envs import override_var


@dataclass(frozen=True)
class ArgDescription:
    """One key of a backend's ``args``: its native name, its type in words, what it does."""

    name: str
    type: str
    description: str


@dataclass(frozen=True)
class PackageDescription:
    """One evaluator package of a backend: as its ``uv.lock`` pins it, and as installed in its
    interpreter, once that exists."""

    name: str
    pinned: str | None = None
    installed: str | None = None


@dataclass(frozen=True)
class InterpreterDescription:
    """The interpreter a backend runs in. ``source`` is ``managed`` (quark-eval's venv),
    ``override`` (``QUARK_EVAL_<BACKEND>_PYTHON``) or ``adapter`` (the adapter's own);
    ``ready`` says whether it exists (for a managed venv: whether its build finished)."""

    path: str
    source: str
    ready: bool

    _STATES = MappingProxyType(
        {
            ("managed", True): "quark-eval's venv, ready",
            ("managed", False): "quark-eval's venv, built on the first real run",
            ("override", True): "set by {var}, not quark-eval's venv",
            ("override", False): "set by {var}, which does not exist",
            ("adapter", True): "the adapter's own interpreter",
            ("adapter", False): "the adapter's own interpreter, which does not exist",
        }
    )

    def describe(self, backend: str) -> str:
        state = self._STATES[self.source, self.ready].format(var=override_var(backend))
        return f"{self.path} ({state})"


@dataclass(frozen=True)
class BackendDescription:
    """Everything quark-eval knows about one backend. A backend that failed to load (a broken
    plugin) has only its ``name`` and the ``error``."""

    name: str
    summary: str = ""
    homepage: str | None = None
    docs: str | None = None
    license: str | None = None
    pinned: str | None = None
    """The evaluator's package as the backend's ``uv.lock`` pins it (the main one, with several)."""
    installed: str | None = None
    """Its version in the backend's interpreter, once that exists."""
    packages: tuple[PackageDescription, ...] = ()
    """Every evaluator package the backend runs from its venv (``BackendInfo.packages``)."""
    checked_against: str | None = None
    """The evaluator's pin the backend's ``args`` were checked against (``BackendArgs.checked_against``)."""
    command: str | None = None
    needs_url: bool = False
    accelerated: bool = False
    unsupported_hosts: Mapping[str, str] = field(default_factory=dict)
    """The hosts the evaluator does not run on (``Host.name``), each with the reason."""
    unsupported_runtimes: Mapping[str, str] = field(default_factory=dict)
    """The ``workloads[].runtime`` kinds the backend cannot run in, each with the reason."""
    python: InterpreterDescription | None = None
    notes: tuple[str, ...] = ()
    args: tuple[ArgDescription, ...] = ()
    refused: Mapping[str, str] = field(default_factory=dict)
    error: str | None = None

    @classmethod
    def of(cls, adapter: BackendAdapter) -> BackendDescription:
        d = adapter.describe()
        return cls(
            name=d["name"],
            summary=d["summary"],
            homepage=d["homepage"],
            docs=d["docs"],
            license=d["license"],
            pinned=d["pinned"],
            installed=d["installed"],
            packages=tuple(PackageDescription(**package) for package in d["packages"]),
            checked_against=d["checked_against"],
            command=d["command"],
            needs_url=d["needs_url"],
            accelerated=d["accelerated"],
            unsupported_hosts=dict(d["unsupported_hosts"]),
            unsupported_runtimes=dict(d.get("unsupported_runtimes", {})),
            python=InterpreterDescription(**d["python"]),
            notes=tuple(d["notes"]),
            args=tuple(ArgDescription(**arg) for arg in d["args"]),
            refused=dict(d["refused"]),
        )

    @classmethod
    def unloadable(cls, name: str, error: BaseException | str) -> BackendDescription:
        return cls(name=name, error=str(error))

    @property
    def headline(self) -> str:
        """The one line ``ls`` shows."""
        return f"(failed to load: {self.error})" if self.error is not None else self.summary

    def to_dict(self) -> dict[str, Any]:
        """The ``info --json`` object (``BackendAdapter.describe()``); a backend that failed to
        load is its name and error."""
        if self.error is not None:
            return {"name": self.name, "error": self.error}
        assert self.python is not None
        return {
            "name": self.name,
            "summary": self.summary,
            "homepage": self.homepage,
            "docs": self.docs,
            "license": self.license,
            "pinned": self.pinned,
            "installed": self.installed,
            "packages": [{"name": p.name, "pinned": p.pinned, "installed": p.installed} for p in self.packages],
            "checked_against": self.checked_against,
            "command": self.command,
            "needs_url": self.needs_url,
            "accelerated": self.accelerated,
            "unsupported_hosts": dict(self.unsupported_hosts),
            "unsupported_runtimes": dict(self.unsupported_runtimes),
            "python": {"path": self.python.path, "source": self.python.source, "ready": self.python.ready},
            "notes": list(self.notes),
            "args": [{"name": a.name, "type": a.type, "description": a.description} for a in self.args],
            "refused": dict(self.refused),
        }

    def _pinned(self) -> str | None:
        """Each package as the lock pins it: ``swebench 5.0.2 from PyPI; mini-swe-agent ... (uv.lock)``.
        A package the lock misses shows as ``<name>: not pinned``, never dropped."""
        if not any(p.pinned for p in self.packages):
            return f"{self.pinned} (uv.lock)" if self.pinned else None
        return f"{'; '.join(p.pinned or f'{p.name}: not pinned' for p in self.packages)} (uv.lock)"

    def _installed(self) -> str | None:
        """The installed version: alone for one package, after each package's name for several."""
        if len(self.packages) <= 1:
            return self.installed
        if not any(p.installed for p in self.packages):
            return None
        return "; ".join(f"{p.name} {p.installed or '(not installed)'}" for p in self.packages)

    def __str__(self) -> str:
        """The ``info`` text."""
        if self.error is not None:
            return f"{self.name} {self.headline}"
        assert self.python is not None
        facts = {
            "homepage": self.homepage,
            "docs": self.docs,
            "license": self.license,
            "pinned": self._pinned(),
            "installed": self._installed(),
            "args checked": f"against {self.checked_against}" if self.checked_against else None,
            "command": self.command,
            "needs url": "yes: an api service or a server quark-eval launches" if self.needs_url else "no",
            "accelerated": "yes: its torch build matches the machine (cpu, cuda, cuda12 or rocm)"
            if self.accelerated
            else None,
            "python": self.python.describe(self.name),
            "not on": "; ".join(f"{host}: {why}" for host, why in self.unsupported_hosts.items()),
            "not in": "; ".join(f"runtime {kind}: {why}" for kind, why in self.unsupported_runtimes.items()),
        }
        lines = [f"{self.name} — {self.summary}" if self.summary else self.name, ""]
        lines += [f"  {key:<12} {value}" for key, value in facts.items() if value]
        if self.notes:
            lines += ["", "notes"] + [f"  - {note}" for note in self.notes]
        lines += ["", f"args (workloads[].args){'' if self.args else ': none'}"]
        if self.args:
            name_w = max(len(arg.name) for arg in self.args)
            type_w = max(len(arg.type) for arg in self.args)
            lines += [f"  {a.name:<{name_w}}  {a.type:<{type_w}}  {a.description}" for a in self.args]
        if self.refused:
            width = max(len(name) for name in self.refused)
            lines += ["", "refused"] + [f"  {name:<{width}}  {why}" for name, why in self.refused.items()]
        return "\n".join(lines)
