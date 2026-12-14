# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""docs/source/backends.md lists exactly the args each backend accepts and refuses, and where it runs."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from quark_eval.backend import BackendArgs
from quark_eval.backends.bfcl import BfclArgs
from quark_eval.backends.evalscope import EvalScopeArgs
from quark_eval.backends.harbor import HarborArgs
from quark_eval.backends.lmeval import LmEvalArgs
from quark_eval.backends.nemo import NemoArgs
from quark_eval.backends.pier import PierArgs
from quark_eval.backends.swebench import SweBenchArgs
from quark_eval.registry import BackendRegistry

PAGE = (Path(__file__).parent.parent / "docs" / "source" / "backends.md").read_text()


def _keys(heading: str) -> set[str]:
    """Backticked names in the first column of the table under ``### heading``."""
    section = PAGE.split(f"### {heading}\n", 1)[1].split("\n#", 1)[0]
    rows = [line for line in section.splitlines() if line.startswith("| `")]
    return {name for row in rows for name in re.findall(r"`([^`]+)`", row.split("|")[1])}


@pytest.mark.parametrize(
    ("backend", "schema"),
    [
        ("lm-eval", LmEvalArgs),
        ("nemo", NemoArgs),
        ("bfcl", BfclArgs),
        ("evalscope", EvalScopeArgs),
        ("harbor", HarborArgs),
        ("pier", PierArgs),
        ("swe-bench", SweBenchArgs),
    ],
)
def test_reference_page_matches_the_schema(backend: str, schema: type[BackendArgs]) -> None:
    assert _keys(f"{backend} args") == set(schema.native_names())
    assert _keys(f"{backend} refused") == set(schema.refused)


def test_the_platforms_table_says_where_each_backend_runs() -> None:
    section = PAGE.split("## Platforms\n", 1)[1].split("\n#", 1)[0]
    rows = [
        [cell.strip() for cell in line.strip("|").split("|")]
        for line in section.splitlines()[2:]
        if line.startswith("| ")
    ]
    header, *body = rows
    windows = {row[0]: row[header.index("Windows")].strip("*") for row in body}
    registry = BackendRegistry()
    assert set(windows) == set(registry.available())
    for name, cell in windows.items():
        assert cell == ("no" if "Windows" in registry.resolve(name).unsupported_hosts else "yes"), name
