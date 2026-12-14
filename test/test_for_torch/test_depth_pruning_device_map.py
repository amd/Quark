#
# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from types import SimpleNamespace

import torch
import torch.nn as nn

from quark.torch.algorithm.depth_pruning.layer_importance import LayerImportancePrunerProcessor


def _make_processor(hf_device_map, num_hidden_layers):
    # Bypass __init__: only the attributes used by `_renumber_hf_device_map` are needed.
    processor = LayerImportancePrunerProcessor.__new__(LayerImportancePrunerProcessor)
    processor.model = nn.Module()
    processor.model.hf_device_map = hf_device_map
    processor.model_decoder_layers = "model.decoder.layers"
    processor.num_hidden_layers = num_hidden_layers
    return processor


def test_renumber_hf_device_map_whole_layers():
    processor = _make_processor(
        {
            "model.decoder.embed_tokens": 0,
            "model.decoder.layers.0": 0,
            "model.decoder.layers.1": 0,
            "model.decoder.layers.2": 1,
            "model.decoder.layers.3": 1,
            "lm_head": 0,
        },
        num_hidden_layers=4,
    )
    processor._renumber_hf_device_map([1, 2])
    assert processor.model.hf_device_map == {
        "model.decoder.embed_tokens": 0,
        "model.decoder.layers.0": 0,
        "model.decoder.layers.1": 1,
        "lm_head": 0,
    }


def test_renumber_hf_device_map_submodule_entries():
    processor = _make_processor(
        {
            "model.decoder.layers.0": 0,
            "model.decoder.layers.1.self_attn": 0,
            "model.decoder.layers.1.fc1": 1,
            "model.decoder.layers.2": 1,
            "model.decoder.layers.3.self_attn": 1,
        },
        num_hidden_layers=4,
    )
    processor._renumber_hf_device_map([1])
    assert processor.model.hf_device_map == {
        "model.decoder.layers.0": 0,
        "model.decoder.layers.1": 1,
        "model.decoder.layers.2.self_attn": 1,
    }


class _ModelWithDevice(nn.Module):
    # Transformers models expose ``device``; `get_device_map` reads it.
    device = torch.device("cpu")


class _RenumberingPruner:
    """Stand-in pruner that drops module "1" and renumbers the rest, like depth pruning does."""

    def __init__(self, model, algo_config, dataloader):
        self.model = model

    def apply(self):
        self.model.hf_device_map = {"0": "cuda:0", "1": "cuda:1"}


def _run_apply_advanced_pruning_algo(monkeypatch, is_accelerate, initial_device_map):
    import quark.torch.algorithm.api as algo_api

    applied = {}

    def fake_set_device_map(model, device_map):
        applied["device_map"] = dict(device_map)
        return model

    monkeypatch.setattr(algo_api, "get_processor", lambda name: _RenumberingPruner)
    monkeypatch.setattr(algo_api, "set_device_map", fake_set_device_map)

    model = _ModelWithDevice()
    if is_accelerate:
        model.hf_device_map = initial_device_map
    config = SimpleNamespace(algo_config=SimpleNamespace(name="layer_importance"))
    algo_api.apply_advanced_pruning_algo(model, config, is_accelerate, None)
    return applied["device_map"]


def test_apply_advanced_pruning_algo_uses_device_map_after_pruning(monkeypatch):
    # With accelerate, the device map must be read again after the pruner ran, not reused from before.
    applied = _run_apply_advanced_pruning_algo(
        monkeypatch, is_accelerate=True, initial_device_map={"0": "cuda:0", "1": "cuda:0", "2": "cuda:1"}
    )
    assert applied == {"0": "cuda:0", "1": "cuda:1"}


def test_apply_advanced_pruning_algo_without_accelerate_keeps_single_device(monkeypatch):
    model_device = torch.device("cpu")
    applied = _run_apply_advanced_pruning_algo(monkeypatch, is_accelerate=False, initial_device_map=None)
    assert applied == {"": model_device}
