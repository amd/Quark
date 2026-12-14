# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Every shipped config (examples and e2e cases) loads and passes each backend's checks."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from quark_eval import envs
from quark_eval.config import EvalRequest
from quark_eval.registry import BackendRegistry

ROOT = Path(__file__).parent.parent
CONFIGS = sorted((ROOT / "examples").glob("*.yaml")) + sorted((ROOT / "tests" / "e2e" / "configs").glob("*.yaml"))
PLACEHOLDERS = {"URL": "http://h/v1", "ONNX_PROVIDER": "cpu"}


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: str(p.relative_to(ROOT)))
def test_config_passes_every_backend_check(path, monkeypatch):
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "cpu")
    text = re.sub(r"\$\{(\w+)\}", lambda m: PLACEHOLDERS.get(m.group(1), "x"), path.read_text())
    request = EvalRequest.model_validate(yaml.safe_load(text))
    registry = BackendRegistry()
    for wl in request.workloads:
        registry.resolve(wl.backend).check(wl, request.service_for(wl))
