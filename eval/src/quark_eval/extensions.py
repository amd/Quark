# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Custom extensions — the ``quark_ext/`` bundle and its per-backend registration.

A ``quark_ext/`` bundle hosts custom models / metrics / tasks / scorers and registers
them into a backend at run time, WITHOUT forking the backend. It is laid out per backend
plus a ``shared/`` area for code that targets more than one backend::

    quark_ext/
      shared/          # code registered into >1 backend
      lm-eval/         # lm-eval-only extensions (+ lm-eval/tasks/*.yaml)
      nemo/            # nemo-only extensions
      manifest.yaml    # single registry; each entry declares backends[]

The ``manifest.yaml`` is the single source of truth; each entry names the backends it
targets, its ``kind``, and how to reach the implementing code. Both lm-eval and nemo
discover an *installed* bundle automatically through their own entry-point plugin systems
(``lm_eval.*`` and ``nemo_evaluator.*``); the manifest additionally drives the explicit
in-process escape hatches (lm-eval ``--include_path``/``--plugins``; nemo ``--bench``).
"""

from __future__ import annotations

import hashlib
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

import yaml
from uv import find_uv_bin

from .host import Host

# Extension kinds, grouped by the registration surface they map to.
_LMEVAL_KINDS = frozenset({"model", "filter", "metric", "aggregation", "task"})
_NEMO_KINDS = frozenset({"scorer", "environment", "benchmark"})
_KINDS = _LMEVAL_KINDS | _NEMO_KINDS

# A metric is lm-eval's vocabulary; nemo's equivalent is a scorer. A manifest may declare
# ``kind: metric`` targeting nemo — normalize it so backends see their own term.
_KIND_ALIASES = {("metric", "nemo"): "scorer"}
# The kinds a backend finds through entry points of an installed distribution, so the bundle must be
# installed into the backend's environment; the others (task YAMLs, --bench files) are files it reads.
_INSTALLED_KINDS = {
    "lm-eval": frozenset({"model", "filter", "metric", "aggregation"}),
    "nemo": frozenset({"scorer", "environment"}),
}


@dataclass
class ExtensionEntry:
    """One custom extension declared in a quark_ext manifest.

    :param name: Registration name inside the target backend.
    :param kind: One of {model, filter, metric, aggregation, task, scorer, environment,
        benchmark}. ``metric`` on nemo is normalized to ``scorer`` (see ``for_backend``).
    :param backends: Backends this entry targets. A single-backend entry lives under that
        backend's subdir; a multi-backend entry lives under ``shared/``.
    :param module: Import path of the implementing module (for plugin/import kinds).
    :param attr: Attribute within the module (the decorated callable/class), if any.
    :param path: Filesystem path (task-YAML dirs or nemo ``--bench`` files), relative to
        the bundle root.
    """

    name: str
    kind: str
    backends: list[str] = field(default_factory=list)
    module: str | None = None
    attr: str | None = None
    path: str | None = None


class ExtensionManifest:
    """Parsed ``quark_ext/manifest.yaml`` — what custom code exists and which backends it
    targets. Organized as ``shared/`` + one subdir per backend."""

    def __init__(self, root: Path, entries: list[ExtensionEntry]) -> None:
        self.root = root
        self.entries = entries

    @classmethod
    def load(cls, ext_dir: str | Path) -> ExtensionManifest:
        """Parse ``<ext_dir>/manifest.yaml`` into a validated manifest.

        Raises a clear error for a missing manifest, an unknown ``kind``, or an entry
        with no target backends. Paths are validated to exist under the bundle root.
        """
        root = Path(ext_dir)
        manifest_path = root / "manifest.yaml"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"No manifest.yaml under quark_ext dir {root!r}.")
        data = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
        raw_entries = data.get("extensions", [])
        if not isinstance(raw_entries, list):
            raise ValueError(f"{manifest_path}: 'extensions' must be a list.")

        entries: list[ExtensionEntry] = []
        for i, raw in enumerate(raw_entries):
            if not isinstance(raw, dict):
                raise ValueError(f"{manifest_path}: extension #{i} must be a mapping.")
            kind = raw.get("kind")
            if kind not in _KINDS:
                raise ValueError(
                    f"{manifest_path}: extension {raw.get('name', i)!r} has unknown kind "
                    f"{kind!r}; valid kinds: {sorted(_KINDS)}."
                )
            backends = raw.get("backends") or []
            if not backends:
                raise ValueError(f"{manifest_path}: extension {raw.get('name', i)!r} must target at least one backend.")
            entry = ExtensionEntry(
                name=raw["name"],
                kind=kind,
                backends=list(backends),
                module=raw.get("module"),
                attr=raw.get("attr"),
                path=raw.get("path"),
            )
            if entry.path is not None and not (root / entry.path).exists():
                raise FileNotFoundError(
                    f"{manifest_path}: extension {entry.name!r} path {entry.path!r} not found under {root}."
                )
            # Inside the bundle, symlinks followed: the bundle's digest covers its files and no other,
            # so a file outside it would change the run without changing the digest.
            if entry.path is not None and not (root / entry.path).resolve().is_relative_to(root.resolve()):
                raise ValueError(
                    f"{manifest_path}: extension {entry.name!r} path {entry.path!r} is outside the bundle {root}; "
                    "a bundle's files are the ones under its root."
                )
            entries.append(entry)
        return cls(root=root, entries=entries)

    IGNORED: ClassVar[frozenset[str]] = frozenset(
        {"__pycache__", ".git", ".venv", "venv", ".mypy_cache", ".pytest_cache", ".ruff_cache", ".tox", ".nox", ".eggs"}
    )
    """Directories (and, with ``.pyc`` files and ``*.egg-info`` directories, what a build leaves) that
    are not part of the bundle, so its digest does not change when Python, pip or a linter ran in it.
    Anything else under the root is part of the bundle."""

    def digest(self) -> str:
        """The SHA-256 of the bundle: every file under its root, by relative path and content, in a
        fixed order, so it is the same on any host and changes when any file does. Each path and
        each content is written with its length first, so two bundles never read the same (a file
        whose content holds a path and another file's content is not two files)."""
        found = hashlib.sha256()
        for path in sorted(self.root.rglob("*")):
            relative = path.relative_to(self.root)
            if not path.is_file() or self._ignored(relative):
                continue
            for part in (relative.as_posix().encode("utf-8"), path.read_bytes()):
                found.update(len(part).to_bytes(8, "big") + part)
        return found.hexdigest()

    @classmethod
    def _ignored(cls, relative: Path) -> bool:
        return relative.suffix == ".pyc" or any(
            part in cls.IGNORED or part.endswith(".egg-info") for part in relative.parts
        )

    def installed_for(self, backend: str) -> list[ExtensionEntry]:
        """The entries ``backend`` finds through entry points of an installed distribution: the
        bundle must be installed into its environment for them. The rest are files it reads.

        Args:
            backend: The backend's name (``lm-eval``, ``nemo``, ...).

        Returns:
            Its lm-eval model, filter, metric and aggregation entries, or its nemo scorer and
            environment entries; none for a backend with no such kinds.
        """
        kinds = _INSTALLED_KINDS.get(backend, frozenset())
        return [entry for entry in self.for_backend(backend) if entry.kind in kinds]

    def for_backend(self, backend: str) -> list[ExtensionEntry]:
        """Return the entries targeting ``backend`` (its own subdir plus ``shared/``).

        A ``kind`` is normalized to the backend's own vocabulary (e.g. ``metric`` → nemo
        ``scorer``). Kinds that a backend cannot express are dropped with the entry kept
        out of that backend's list — callers only ever see kinds the backend understands.
        """
        out: list[ExtensionEntry] = []
        for entry in self.entries:
            if backend not in entry.backends:
                continue
            kind = _KIND_ALIASES.get((entry.kind, backend), entry.kind)
            if kind not in self.kinds(backend):
                continue
            out.append(ExtensionEntry(entry.name, kind, entry.backends, entry.module, entry.attr, entry.path))
        return out

    def unusable(self, backend: str) -> list[ExtensionEntry]:
        """The entries that name ``backend`` with a ``kind`` it cannot load: ``for_backend`` leaves
        them out, so a run would go ahead without them. The planner refuses them instead."""
        return [
            entry
            for entry in self.entries
            if backend in entry.backends
            and _KIND_ALIASES.get((entry.kind, backend), entry.kind) not in self.kinds(backend)
        ]

    @staticmethod
    def kinds(backend: str) -> frozenset[str]:
        """The extension kinds ``backend`` loads: lm-eval's and nemo's; no other backend loads any."""
        return _LMEVAL_KINDS if backend == "lm-eval" else _NEMO_KINDS if backend == "nemo" else frozenset()


class ExtensionInstaller:
    """Installs a quark_ext bundle into a backend's venv so its entry points register
    inside the subprocess interpreter. Only the backend's own subdir and ``shared/`` are
    installed — a backend never sees another backend's private extensions.
    """

    def install(self, manifest: ExtensionManifest, python: Path, backend: str) -> bool:
        """Editable-install the bundle into ``python``'s environment so its entry points
        register. Returns True if an install ran, False if there was nothing to install.

        Registration for kinds that rely on entry-point discovery (lm-eval
        model/filter/metric/aggregation; nemo scorer/environment) requires the bundle to
        be an installed distribution declaring the matching ``lm_eval.*`` /
        ``nemo_evaluator.*`` entry points. If the bundle ships a ``pyproject.toml`` we
        ``pip install -e`` it into the target interpreter (idempotent — pip is a no-op when
        already current). Bundles that only provide ``--include_path`` task YAMLs or
        ``--bench`` files need no install and this is skipped.
        """
        if not (manifest.root / "pyproject.toml").is_file():
            return False
        # Only install when this backend actually has an entry-point-registered kind;
        # a bundle whose nemo side is purely --bench, say, needs no install for nemo.
        if not manifest.installed_for(backend):
            return False
        # uv-built venvs have no pip; quark-eval's own uv installs into any interpreter.
        subprocess.run(
            [find_uv_bin(), "pip", "install", "--python", str(python), "-q", "-e", str(manifest.root)],
            env=Host.current().build_environ(dict(os.environ)),
            check=True,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
        )
        return True
