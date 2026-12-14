#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""The examples in quark-cli's docstrings run, and give what they show.

They are what the API reference shows, so a change that breaks one breaks the docs. Each module of
the framework, the Python API and the recipes is run with ``doctest``; the public modules must
have examples.
"""

from __future__ import annotations

import doctest
import importlib
import pkgutil
from pathlib import Path

import pytest

from quark.experimental.cli import api

PACKAGES = ("quark.experimental.cli.core", "quark.experimental.cli.subcommands")
MODULES = sorted(
    {"quark.experimental.cli.api"}
    | {
        info.name
        for package in PACKAGES
        for info in pkgutil.walk_packages(importlib.import_module(package).__path__, package + ".")
        if not info.ispkg
    }
)
# The modules a user or a recipe author reads first: each shows how it is used.
WITH_EXAMPLES = {
    "quark.experimental.cli.api",
    "quark.experimental.cli.core.errors",
    "quark.experimental.cli.core.params",
    "quark.experimental.cli.core.recipe",
    "quark.experimental.cli.core.registry",
    "quark.experimental.cli.core.runner",
    "quark.experimental.cli.core.support_matrix",
    "quark.experimental.cli.core.validation",
    "quark.experimental.cli.subcommands.torch_llm_ptq.params",
    "quark.experimental.cli.subcommands.torch_llm_ptq.template",
    "quark.experimental.cli.subcommands.torch_llm_ptq.llama.recipe",
}


@pytest.mark.parametrize("name", MODULES)
def test_docstring_examples_run(name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QUARK_CLI_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(api, "_default", None)
    monkeypatch.chdir(tmp_path)
    flags = doctest.ELLIPSIS | doctest.NORMALIZE_WHITESPACE
    results = doctest.testmod(importlib.import_module(name), optionflags=flags, report=True)
    assert results.failed == 0, f"{results.failed} example(s) failed in {name}; see the captured output"
    if name in WITH_EXAMPLES:
        assert results.attempted > 0, f"{name} has no examples"


def test_every_module_with_examples_is_listed() -> None:
    assert set(MODULES) >= WITH_EXAMPLES
