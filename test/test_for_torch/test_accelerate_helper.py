#
# Copyright (C) 2025 - 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Tests for ``quark.torch.utils.accelerate_helper.clone_align_devices_hook``.

The helper centralizes the 8-attribute ``AlignDevicesHook`` copy block that
was previously inlined at five call sites.  These tests exercise its three
distinct contracts: default (no override), explicit ``weights_map`` override
(used by the Llama4/Qwen3VLMoE expert paths in
``quark/torch/utils/llm/module_replacement/replacement_utils.py``), and the
``ImportError`` path when ``accelerate`` is missing.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from quark.torch.utils.accelerate_helper import clone_align_devices_hook, has_disk_offload


@pytest.mark.parametrize("map_kind", ["dict", "cpu_loader", "mixed_loader"])
def test_has_disk_offload_checks_backing_storage(tmp_path: Path, map_kind: str) -> None:
    """Allow writable CPU maps but reject mixed loaders whose disk index prevents updates."""
    pytest.importorskip("accelerate")
    from accelerate.hooks import AlignDevicesHook
    from accelerate.utils import OffloadedWeightsLoader, offload_state_dict

    module = torch.nn.Linear(2, 2, bias=False)
    state_dict = {"weight": module.weight.detach().clone()}
    if map_kind == "dict":
        weights_map = state_dict
    elif map_kind == "cpu_loader":
        weights_map = OffloadedWeightsLoader(state_dict=state_dict)
    else:
        offload_state_dict(tmp_path, {"other.weight": torch.ones(2, 2)})
        weights_map = OffloadedWeightsLoader(state_dict=state_dict, save_folder=tmp_path)
    module._hf_hook = AlignDevicesHook(execution_device="cpu", offload=True, weights_map=weights_map)

    assert has_disk_offload(module) == (map_kind == "mixed_loader")
    module._hf_hook.offload = False
    assert not has_disk_offload(module)


def test_has_disk_offload_without_hook_or_accelerate() -> None:
    """Ordinary modules do not require accelerate or an offload map."""
    module = torch.nn.Linear(2, 2)
    assert not has_disk_offload(module)
    with patch("quark.torch.utils.accelerate_helper.is_accelerate_available", return_value=False):
        assert not has_disk_offload(module)


def test_clone_align_devices_hook_no_override() -> None:
    """When ``weights_map`` is omitted, every attribute is copied verbatim."""
    pytest.importorskip("accelerate")
    from accelerate.hooks import AlignDevicesHook

    src_weights_map = {"layer.weight": "data"}
    src = AlignDevicesHook(
        execution_device="cpu",
        offload=True,
        io_same_device=True,
        weights_map=src_weights_map,
        offload_buffers=True,
        place_submodules=True,
        skip_keys="output",
        tied_params_map={},
    )

    cloned = clone_align_devices_hook(src)

    assert cloned is not src
    assert cloned.execution_device == src.execution_device
    assert cloned.offload == src.offload
    assert cloned.io_same_device == src.io_same_device
    assert cloned.weights_map is src.weights_map  # default: copied by reference
    assert cloned.offload_buffers == src.offload_buffers
    assert cloned.place_submodules == src.place_submodules
    assert cloned.skip_keys == src.skip_keys
    assert cloned.tied_params_map == src.tied_params_map


def test_clone_align_devices_hook_weights_map_override() -> None:
    """Passing ``weights_map`` substitutes only that attribute; the rest are copied."""
    pytest.importorskip("accelerate")
    from accelerate.hooks import AlignDevicesHook

    src = AlignDevicesHook(execution_device="cpu", offload=False, weights_map={})
    new_weights_map = {"custom.layer.weight": "override"}

    cloned = clone_align_devices_hook(src, weights_map=new_weights_map)

    assert cloned.weights_map is new_weights_map
    assert cloned.weights_map is not src.weights_map
    # Other attributes are unchanged.
    assert cloned.execution_device == "cpu"
    assert cloned.offload is False


def test_clone_align_devices_hook_requires_accelerate() -> None:
    """``ImportError`` surfaces when ``accelerate`` is unavailable, with an actionable message."""
    with (
        patch("quark.torch.utils.accelerate_helper.is_accelerate_available", return_value=False),
        pytest.raises(ImportError, match="requires the package `accelerate`"),
    ):
        clone_align_devices_hook(hook=object())  # type: ignore[arg-type]
