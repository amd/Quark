# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Where quark-eval's own files are, for the tests that read them.

The suite runs from two places. Standalone, it is ``tests/`` in quark-eval's checkout, next to ``src/``,
``examples/``, ``docs/`` and ``pyproject.toml``. AMD Quark publishes it at ``test/test_for_eval/`` and those files
at ``eval/`` (github.com/amd/Quark), where quark-eval is ``quark.experimental.eval``. A test names a file through
``TREE``, never through its own path, so it reads the same file in both. ``tests/test_for_ci/`` checks quark-eval's
CI and infrastructure (its workflows, ``tools/``, how a host packages it), which only the standalone checkout has.
"""

from __future__ import annotations

import importlib
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class QuarkEvalTree:
    """quark-eval's files and this suite's, wherever the suite runs from."""

    root: Path
    """Where ``src/``, ``examples/``, ``docs/`` and ``pyproject.toml`` are."""
    tests: Path
    """This suite's directory: ``data/``, ``fixtures/`` and ``e2e/`` are in it."""
    host_package: str | None = None
    """The package the host that publishes the suite ships quark-eval as (``quark.experimental.eval``), which the
    suite runs against there; None standalone."""

    QUARK_LAYOUT = ("test", "eval", "quark.experimental.eval")
    """AMD Quark's: the suite in ``test/<this directory>``, quark-eval's files in ``eval/``, the package as named."""

    @classmethod
    def here(cls) -> QuarkEvalTree:
        tests = Path(__file__).resolve().parents[1]  # utils/ is in it
        if (tests.parent / "src" / "quark_eval").is_dir():
            return cls(tests.parent, tests)
        test_dir, files, package = cls.QUARK_LAYOUT
        host = tests.parents[1]
        if tests.parent.name == test_dir and (host / files / "src" / "quark_eval").is_dir():
            return cls(host / files, tests, package)
        raise RuntimeError(
            f"{tests}: quark-eval's files are neither next to this directory (a quark-eval checkout) nor in "
            f"{files}/ of the project it is published in ({test_dir}/{tests.name} of AMD Quark)"
        )

    @property
    def src(self) -> Path:
        """The package's sources, ``src/quark_eval``."""
        return self.root / "src" / "quark_eval"

    IMPORTED_AS = {"pyyaml": "yaml"}
    """The dependencies imported under a name other than their distribution's."""

    @property
    def dependency_modules(self) -> frozenset[str]:
        """The modules of quark-eval's own dependencies (``pyproject.toml``'s ``[project].dependencies``), which a
        host's eval extra installs, by the name they are imported as."""
        project = tomllib.loads((self.root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
        names = (
            re.split(r"[\s<>=!~;\[]", requirement, maxsplit=1)[0].lower() for requirement in project["dependencies"]
        )
        return frozenset(self.IMPORTED_AS.get(name, name.replace("-", "_")) for name in names)

    def host_unavailable(self) -> str | None:
        """Why the suite cannot run in the host that publishes it, which was installed without quark-eval: built
        without it (no ``host_package``), or without its eval extra (one of ``dependency_modules`` missing). None
        when it can run. Any other ``ImportError`` is raised: it is a bug in quark-eval (a renamed module, a circular
        import, a dependency it imports but does not declare), and skipping the suite would let the host's run pass
        with none of these tests."""
        assert self.host_package is not None
        try:
            importlib.import_module(self.host_package)
        except ImportError as exc:
            parts = self.host_package.split(".")
            missing = {".".join(parts[:end]) for end in range(1, len(parts) + 1)}  # it, or a package it is in
            if exc.name not in missing | self.dependency_modules:
                raise
            return f"{self.host_package} cannot be imported ({exc}); install the host's eval extra to run them"
        return None


TREE = QuarkEvalTree.here()
