#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Shared fixtures of the recipe tests; the fakes themselves are in ``recipe_kit.py``."""

from __future__ import annotations

from typing import Any

import pytest
from recipe_kit import FAMILIES

from quark.experimental.cli.shared.model_loaders import hf


@pytest.fixture(autouse=True)
def no_hub(monkeypatch: pytest.MonkeyPatch) -> None:
    """plan() reads config.json, from the Hub for an id: never in these tests (``None``: could not tell)."""
    monkeypatch.setattr(hf, "config_model_type", lambda model_dir: None)


@pytest.fixture
def fake_flow(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[Any]]:
    """The ``torch-llm-ptq`` fakes for a Llama recipe; the calls they record."""
    return FAMILIES["torch-llm-ptq"].install(monkeypatch, "llama")
