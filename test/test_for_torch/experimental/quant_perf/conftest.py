#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Opt-in environment isolation for Quant-Perf tests with mocked GPU execution."""

import pytest


@pytest.fixture
def isolated_gpu_visibility(monkeypatch):
    """Keep simulated GPU IDs independent of the runner's device allocation."""
    import torch

    for name in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        monkeypatch.delenv(name, raising=False)
    # These tests simulate GPU allocation; native imports must stay on CPU.
    # NVML enumeration can otherwise disagree with HIP's earlier device mask.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
