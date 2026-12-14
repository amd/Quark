#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Import a kernel's editable sources from the serving baseline and from the candidate, side by side.

Quant-Perf copies this module and its manifest next to the harness a Claude Code session writes,
so the harness imports it as ``kernel_views`` without importing Quark. ``baseline(name)`` imports
an editable module from a pristine copy of the editable files and ``candidate(name)`` from the
candidate repository. While a side loads, every editable module that the loaded code imports
comes from the same side. All other modules, and packages, whose ``__init__`` would re-run the
registrations of everything they import, are shared by both sides. A module runs exactly the bytes
it was read with, and the editable files each side loaded are listed with the SHA-256 of those
bytes in the receipt that ``QUARK_QUANT_PERF_VIEW_RECEIPT`` names.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import json
import linecache
import os
import sys
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path, PurePosixPath
from types import ModuleType

MANIFEST = "kernel_views.json"
RECEIPT_ENV = "QUARK_QUANT_PERF_VIEW_RECEIPT"
SIDES = ("baseline", "candidate")
# Recorded for a file whose content differed between two loads, so it matches no expected digest.
CHANGED = "changed while loaded"


def module_name(relative: str) -> str:
    """Dotted name of a repository-relative Python file imported from the repository root, else ""."""
    path = PurePosixPath(relative)
    if path.suffix != ".py":
        return ""
    parts = path.with_suffix("").parts
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts) if parts and all(part.isidentifier() for part in parts) else ""


class KernelViews:
    """The baseline and candidate versions of one kernel's editable files."""

    def __init__(self, roots: Mapping[str, str], files: Sequence[str], receipt: str = "") -> None:
        self._roots = {side: Path(roots[side]) for side in SIDES}
        self._files = frozenset(files)
        self._modules = {
            name: relative
            for relative in sorted(self._files)
            if (name := module_name(relative)) and PurePosixPath(relative).name != "__init__.py"
        }
        self._receipt = receipt
        self._loaded: dict[str, dict[str, str]] = {side: {} for side in SIDES}
        self._cache: dict[str, dict[str, ModuleType]] = {side: {} for side in SIDES}

    @property
    def modules(self) -> dict[str, str]:
        """Editable module names and their repository-relative files."""
        return dict(self._modules)

    def load(self, side: str, name: str) -> ModuleType:
        if side not in SIDES:
            raise ValueError(f"unknown side {side!r}; expected one of {SIDES}")
        if name not in self._modules:
            raise ModuleNotFoundError(f"{name} is not an editable module", name=name)
        cached = self._cache[side].get(name)
        if cached is not None:
            return cached
        # Shared dependencies are imported outside both sides first, so that they bind the
        # regular editable modules instead of whichever side happened to load first.
        with contextlib.suppress(ImportError):
            importlib.import_module(name)
        with self._side(side):
            return importlib.import_module(name)

    def path(self, side: str, relative: str) -> str:
        if side not in SIDES:
            raise ValueError(f"unknown side {side!r}; expected one of {SIDES}")
        if relative not in self._files:
            raise FileNotFoundError(f"{relative} is not an editable file")
        location = self._roots[side] / relative
        self._record(side, relative, hashlib.sha256(location.read_bytes()).hexdigest() if location.is_file() else "")
        return str(location)

    @contextlib.contextmanager
    def _side(self, side: str) -> Iterator[None]:
        regular = {name: sys.modules.pop(name) for name in list(sys.modules) if name in self._modules}
        sys.modules.update(self._cache[side])
        finder = _SideFinder(self, side)
        sys.meta_path.insert(0, finder)
        try:
            yield
        finally:
            sys.meta_path.remove(finder)
            loaded = {name: sys.modules.pop(name) for name in list(sys.modules) if name in self._modules}
            self._cache[side].update(loaded)
            sys.modules.update(regular)
            for name, module in loaded.items():
                parent_name, _, child = name.rpartition(".")
                parent = sys.modules.get(parent_name)
                if parent is None or parent_name in self._modules or getattr(parent, child, None) is not module:
                    continue
                if name in regular:
                    setattr(parent, child, regular[name])
                else:
                    delattr(parent, child)

    def _spec(self, side: str, name: str) -> importlib.machinery.ModuleSpec | None:
        relative = self._modules.get(name)
        if relative is None:
            return None
        origin = self._roots[side] / relative
        try:
            data = origin.read_bytes()
        except OSError:
            return None
        self._record(side, relative, hashlib.sha256(data).hexdigest())
        return importlib.util.spec_from_file_location(name, str(origin), loader=_PinnedLoader(str(origin), data))

    def _record(self, side: str, relative: str, digest: str) -> None:
        recorded = self._loaded[side].get(relative)
        if recorded in (digest, CHANGED):
            return
        self._loaded[side][relative] = digest if recorded is None else CHANGED
        if self._receipt:
            receipt = Path(self._receipt)
            staged = receipt.with_name(f"{receipt.name}.tmp")
            staged.write_text(json.dumps(self._loaded, sort_keys=True), encoding="utf-8")
            staged.replace(receipt)


class _PinnedLoader(importlib.abc.Loader):
    """Runs the bytes a module was read with, and serves the same source to inspect and tracebacks."""

    def __init__(self, path: str, data: bytes) -> None:
        self._path = path
        self._data = data

    def exec_module(self, module: ModuleType) -> None:
        source = importlib.util.decode_source(self._data)
        # Triton reads a kernel's source through linecache when it compiles; an entry without an
        # mtime is never reloaded from the file, which may have changed since it was read.
        linecache.cache[self._path] = (len(source), None, source.splitlines(keepends=True), self._path)
        exec(compile(source, self._path, "exec", dont_inherit=True), module.__dict__)

    def get_source(self, fullname: str) -> str:
        return importlib.util.decode_source(self._data)


class _SideFinder(importlib.abc.MetaPathFinder):
    def __init__(self, views: KernelViews, side: str) -> None:
        self._views = views
        self._side = side

    def find_spec(
        self, fullname: str, path: Sequence[str] | None, target: ModuleType | None = None
    ) -> importlib.machinery.ModuleSpec | None:
        return self._views._spec(self._side, fullname)


_VIEWS: list[KernelViews] = []


def _views() -> KernelViews:
    if not _VIEWS:
        manifest = json.loads(Path(__file__).with_name(MANIFEST).read_text(encoding="utf-8"))
        _VIEWS.append(KernelViews(manifest["roots"], manifest["files"], os.environ.get(RECEIPT_ENV, "")))
    return _VIEWS[0]


def modules() -> dict[str, str]:
    """Editable module names and their repository-relative files."""
    return _views().modules


def baseline(name: str) -> ModuleType:
    """Import editable module ``name`` as it is at the serving baseline."""
    return _views().load("baseline", name)


def candidate(name: str) -> ModuleType:
    """Import editable module ``name`` as it is in the candidate repository."""
    return _views().load("candidate", name)


def baseline_path(relative: str) -> str:
    """Location of editable file ``relative`` as it is at the serving baseline."""
    return _views().path("baseline", relative)


def candidate_path(relative: str) -> str:
    """Location of editable file ``relative`` in the candidate repository."""
    return _views().path("candidate", relative)
