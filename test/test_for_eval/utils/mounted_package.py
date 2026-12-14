# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Run the test suite against quark-eval as a host project mounts it (Quark: ``quark.experimental.eval``),
unchanged.

The tests say ``import quark_eval`` and name modules by string (``monkeypatch.setattr("quark_eval.x.y", ...)``,
``-W ignore::quark_eval.errors.SomeWarning``). With ``QUARK_EVAL_TEST_PACKAGE=quark.experimental.eval`` every
``quark_eval[.x]`` resolves to the very same module object as ``quark.experimental.eval[.x]``, so patches and warning
filters land on the code the host ships.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.util
import sys
from importlib.machinery import ModuleSpec
from types import ModuleType

import pytest

STANDALONE = "quark_eval"
VARIABLE = "QUARK_EVAL_TEST_PACKAGE"


class MountedPackage(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Makes ``quark_eval`` and ``quark_eval.<module>`` the modules of the package the host mounted it as."""

    def __init__(self, package: str) -> None:
        self.package = package
        self._real_specs: dict[str, ModuleSpec | None] = {}

    @classmethod
    def install(cls, package: str) -> MountedPackage:
        """Start answering ``import quark_eval...`` with ``package``'s modules. Must run before anything imports
        quark_eval: a copy of it already imported would be a second, different one."""
        try:
            mounted = importlib.import_module(package)
        except ImportError as exc:
            raise pytest.UsageError(f"{VARIABLE}={package!r} names a package that cannot be imported: {exc}") from exc
        already = sys.modules.get(STANDALONE)
        if already is not None and already is not mounted:
            raise pytest.UsageError(
                f"{VARIABLE}={package!r}, but {STANDALONE} is already imported as a different module "
                f"({getattr(already, '__file__', '?')}); install the aliasing before anything imports it."
            )
        finder = cls(package)
        sys.meta_path.insert(0, finder)
        return finder

    def _target(self, name: str) -> str | None:
        if name == STANDALONE or name.startswith(STANDALONE + "."):
            return self.package + name[len(STANDALONE) :]
        return None

    def find_spec(self, fullname: str, path: object = None, target: object = None) -> ModuleSpec | None:
        # find_spec(mounted) imports the mounted package's parents as a side effect: fine for a test hook, not for
        # one that runs in a program.
        mounted = self._target(fullname)
        if mounted is None or importlib.util.find_spec(mounted) is None:
            return None
        return importlib.util.spec_from_loader(fullname, self)

    def create_module(self, spec: ModuleSpec) -> ModuleType:
        mounted = self._target(spec.name)
        assert mounted is not None
        module = importlib.import_module(mounted)
        self._real_specs[spec.name] = module.__spec__
        return module

    def exec_module(self, module: ModuleType) -> None:
        # Importing sets the module's __spec__ to the alias's; give it back the real one.
        alias = module.__spec__
        assert alias is not None
        module.__spec__ = self._real_specs.pop(alias.name)
