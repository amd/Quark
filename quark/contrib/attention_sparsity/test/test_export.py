#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Checkpoint export/reload round-trip tests for BLASST calibration config.

Validates the schema contract that ATOM (Phase 5) will eventually consume, without
depending on ATOM itself: calibrate a tiny model (Phase 3) -> export to a real
``config.json`` on disk -> reload it independently of the in-memory objects -> resolve
per-layer config with fnmatch patterns -> assert it matches what was fitted.
"""

import json
from pathlib import Path
from typing import Any

import pytest
import torch

from quark.contrib.attention_sparsity.api import ModelSparseAttentionCalibrator
from quark.contrib.attention_sparsity.config import (
    CalibrationConfig,
    SparseAttentionAttributeConfig,
    ThresholdScaleFactor,
    build_sparse_attention_config_dict,
)
from quark.contrib.attention_sparsity.export import (
    export_sparse_attention_config,
    load_sparse_attention_config_from_checkpoint,
    resolve_layer_sparse_config,
)

transformers = pytest.importorskip("transformers")


@pytest.fixture
def tiny_model() -> Any:
    torch.manual_seed(0)
    config = transformers.LlamaConfig(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=64,
        vocab_size=100,
        max_position_embeddings=256,
        attn_implementation="eager",
        initializer_range=0.2,
    )
    return transformers.AutoModelForCausalLM.from_config(config)


@pytest.fixture
def input_ids_list() -> list[torch.Tensor]:
    torch.manual_seed(0)
    return [torch.randint(0, 100, (2, 256)) for _ in range(3)]


def test_export_writes_sparse_attention_config_onto_model_config(
    tiny_model: Any, input_ids_list: list[torch.Tensor]
) -> None:
    calib_config = CalibrationConfig(
        target_sparse_ratio={"prefill": 0.5, "decode": 0.0}, block_size=8, query_block_size=1
    )
    group = ModelSparseAttentionCalibrator(calib_config).calibrate_model(tiny_model, input_ids_list)

    export_sparse_attention_config(tiny_model, {"group_0": group})

    exported = tiny_model.config.sparse_attention_config
    assert exported["config_groups"]["group_0"]["algorithm"] == "skip_softmax"
    assert "prefill" in exported["config_groups"]["group_0"]["threshold_scale_factor"]


def test_calibrate_export_reload_round_trip(
    tiny_model: Any, input_ids_list: list[torch.Tensor], tmp_path: Path
) -> None:
    calib_config = CalibrationConfig(
        target_sparse_ratio={"prefill": 0.5, "decode": 0.5},
        num_decode_tokens=4,
        block_size=8,
        query_block_size=1,
        kernel_metadata={"gqa_group_size": 2},
    )
    group = ModelSparseAttentionCalibrator(calib_config).calibrate_model(tiny_model, input_ids_list)

    export_sparse_attention_config(tiny_model, {"group_0": group})
    tiny_model.config.save_pretrained(tmp_path)

    reloaded = load_sparse_attention_config_from_checkpoint(tmp_path)
    assert reloaded is not None

    resolved = resolve_layer_sparse_config("model.layers.0.self_attn", reloaded)
    assert resolved is not None
    assert resolved["algorithm"] == "skip_softmax"
    assert resolved["threshold_scale_factor"]["prefill"]["a"] == pytest.approx(
        group.threshold_scale_factor["prefill"].a
    )
    assert resolved["threshold_scale_factor"]["prefill"]["b"] == pytest.approx(
        group.threshold_scale_factor["prefill"].b
    )
    assert resolved["threshold_scale_factor"]["decode"]["a"] == pytest.approx(group.threshold_scale_factor["decode"].a)
    assert resolved["target_sparsity"] == {"prefill": 0.5, "decode": 0.5}
    assert resolved["block_size"] == calib_config.block_size
    assert resolved["query_block_size"] == calib_config.query_block_size
    assert resolved["kernel_metadata"] == {"gqa_group_size": 2}


def test_load_sparse_attention_config_from_checkpoint_returns_none_when_absent(tiny_model: Any, tmp_path: Path) -> None:
    tiny_model.config.save_pretrained(tmp_path)

    assert load_sparse_attention_config_from_checkpoint(tmp_path) is None


def test_resolve_layer_sparse_config_respects_ignore_before_targets() -> None:
    group = SparseAttentionAttributeConfig(
        targets=["*self_attn*"],
        ignore=["*layers.0*"],
        threshold_scale_factor={"prefill": ThresholdScaleFactor(a=1.0, b=2.0)},
        target_sparsity={"prefill": 0.5},
    )
    sparse_attention_config = build_sparse_attention_config_dict({"group_0": group})

    assert resolve_layer_sparse_config("model.layers.0.self_attn", sparse_attention_config) is None
    resolved = resolve_layer_sparse_config("model.layers.1.self_attn", sparse_attention_config)
    assert resolved is not None
    assert resolved["algorithm"] == "skip_softmax"


def test_resolve_layer_sparse_config_returns_none_for_unmatched_layer() -> None:
    group = SparseAttentionAttributeConfig(
        targets=["*self_attn*"],
        threshold_scale_factor={"prefill": ThresholdScaleFactor(a=1.0, b=2.0)},
        target_sparsity={"prefill": 0.5},
    )
    sparse_attention_config = build_sparse_attention_config_dict({"group_0": group})

    assert resolve_layer_sparse_config("model.layers.0.mlp", sparse_attention_config) is None


def test_resolve_layer_sparse_config_first_matching_group_wins() -> None:
    group_a = SparseAttentionAttributeConfig(
        targets=["*self_attn*"],
        threshold_scale_factor={"prefill": ThresholdScaleFactor(a=1.0, b=2.0)},
        target_sparsity={"prefill": 0.5},
    )
    group_b = SparseAttentionAttributeConfig(
        targets=["*self_attn*"],
        threshold_scale_factor={"prefill": ThresholdScaleFactor(a=99.0, b=99.0)},
        target_sparsity={"prefill": 0.9},
    )
    sparse_attention_config = build_sparse_attention_config_dict({"group_a": group_a, "group_b": group_b})

    resolved = resolve_layer_sparse_config("model.layers.0.self_attn", sparse_attention_config)
    assert resolved["threshold_scale_factor"]["prefill"]["a"] == 1.0


def test_resolve_layer_sparse_config_preserves_priority_through_json_round_trip(
    tiny_model: Any, tmp_path: Path
) -> None:
    """Regression test: HF's save_pretrained serializes config.json with sort_keys=True, so
    config_groups' own dict key order does not survive a round trip. Uses group names that
    sort alphabetically in the OPPOSITE order from their intended priority, with overlapping
    targets, so a resolver that relied on post-reload dict order would silently pick the wrong
    group."""
    specific = SparseAttentionAttributeConfig(
        targets=["*self_attn*"],
        threshold_scale_factor={"prefill": ThresholdScaleFactor(a=1.0, b=2.0)},
        target_sparsity={"prefill": 0.5},
    )
    catch_all_default = SparseAttentionAttributeConfig(
        targets=["*self_attn*"],
        threshold_scale_factor={"prefill": ThresholdScaleFactor(a=99.0, b=99.0)},
        target_sparsity={"prefill": 0.9},
    )
    # "zzz_specific" sorts after "aaa_catch_all_default" alphabetically -- the opposite of the
    # intended priority (specific group first) -- so sort_keys=True reordering would silently
    # flip which one wins if resolve_layer_sparse_config relied on dict order.
    export_sparse_attention_config(tiny_model, {"zzz_specific": specific, "aaa_catch_all_default": catch_all_default})
    tiny_model.config.save_pretrained(tmp_path)

    reloaded = load_sparse_attention_config_from_checkpoint(tmp_path)
    assert reloaded is not None
    # Confirm the round trip actually reordered the keys alphabetically -- otherwise this test
    # would not be exercising the bug at all.
    assert list(reloaded["config_groups"].keys()) == ["aaa_catch_all_default", "zzz_specific"]

    resolved = resolve_layer_sparse_config("model.layers.0.self_attn", reloaded)
    assert resolved is not None
    assert resolved["threshold_scale_factor"]["prefill"]["a"] == pytest.approx(1.0)


def test_resolve_layer_sparse_config_breaks_priority_ties_deterministically() -> None:
    """build_sparse_attention_config_dict itself never assigns the same priority to two
    groups, but nothing stops a hand-edited config.json from doing so. Resolution must still
    be deterministic (not fall back to whatever order config_groups happens to iterate in) --
    break ties on the group's name."""
    group_a = SparseAttentionAttributeConfig(
        targets=["*self_attn*"],
        threshold_scale_factor={"prefill": ThresholdScaleFactor(a=1.0, b=2.0)},
        target_sparsity={"prefill": 0.5},
    )
    group_z = SparseAttentionAttributeConfig(
        targets=["*self_attn*"],
        threshold_scale_factor={"prefill": ThresholdScaleFactor(a=99.0, b=99.0)},
        target_sparsity={"prefill": 0.9},
    )
    sparse_attention_config = build_sparse_attention_config_dict({"zzz_group": group_z, "aaa_group": group_a})
    # Force a tie: both groups get the same priority, as a hand-edited config.json might.
    for group in sparse_attention_config["config_groups"].values():
        group["priority"] = 0

    resolved = resolve_layer_sparse_config("model.layers.0.self_attn", sparse_attention_config)
    assert resolved is not None
    assert resolved["threshold_scale_factor"]["prefill"]["a"] == pytest.approx(1.0)  # "aaa_group" wins the tie


def test_resolve_layer_sparse_config_preserves_order_for_groups_missing_priority() -> None:
    """A sparse_attention_config whose groups were never built via
    build_sparse_attention_config_dict (a raw dict constructed by hand, or a checkpoint written
    before the priority field existed) has no priority field on any group at all. Resolution
    must keep such groups in their original relative (dict) order, not reorder them
    alphabetically by name: the specific group here is inserted first (intentionally, to win)
    but its name sorts after the catch-all's, so a resolver that tie-broke on name regardless
    of whether priority was actually present would silently pick the wrong one."""
    config_groups = {
        "zzz_specific": {
            "algorithm": "skip_softmax",
            "targets": ["*self_attn*"],
            "ignore": [],
            "threshold_scale_factor": {"prefill": {"a": 1.0, "b": 2.0}},
            "target_sparsity": {"prefill": 0.2},
        },
        "aaa_default": {
            "algorithm": "skip_softmax",
            "targets": ["*self_attn*"],
            "ignore": [],
            "threshold_scale_factor": {"prefill": {"a": 99.0, "b": 99.0}},
            "target_sparsity": {"prefill": 0.8},
        },
    }
    sparse_attention_config = {"config_groups": config_groups, "producer": {"name": "quark", "version": "test"}}

    resolved = resolve_layer_sparse_config("model.layers.0.self_attn", sparse_attention_config)
    assert resolved is not None
    assert resolved["target_sparsity"]["prefill"] == pytest.approx(0.2)  # "zzz_specific" wins, inserted first


def test_resolve_layer_sparse_config_explicit_priority_wins_over_missing_priority() -> None:
    """A config.json only partially migrated to the priority field (one group has it, another
    doesn't) can tie at the same effective priority (0). The group with an explicit priority
    must win that tie, since it carries real exporter intent, unlike a group that simply has
    no priority information at all."""
    config_groups = {
        "has_explicit_priority": {
            "algorithm": "skip_softmax",
            "targets": ["*self_attn*"],
            "ignore": [],
            "threshold_scale_factor": {"prefill": {"a": 1.0, "b": 2.0}},
            "target_sparsity": {"prefill": 0.2},
            "priority": 0,
        },
        "missing_priority": {
            "algorithm": "skip_softmax",
            "targets": ["*self_attn*"],
            "ignore": [],
            "threshold_scale_factor": {"prefill": {"a": 99.0, "b": 99.0}},
            "target_sparsity": {"prefill": 0.8},
        },
    }
    sparse_attention_config = {"config_groups": config_groups, "producer": {"name": "quark", "version": "test"}}

    resolved = resolve_layer_sparse_config("model.layers.0.self_attn", sparse_attention_config)
    assert resolved is not None
    assert resolved["target_sparsity"]["prefill"] == pytest.approx(0.2)  # explicit priority wins the tie


def test_sparse_attention_config_composes_with_quantization_config(
    tiny_model: Any, input_ids_list: list[torch.Tensor], tmp_path: Path
) -> None:
    """Quark's quantization exporter writes `model.config.update({"quantization_config": ...})`
    (quark/torch/export/api.py); our exporter writes a different top-level key,
    `sparse_attention_config`. Both should round-trip independently from a single
    save_pretrained/reload with no key collision -- this is the evidence for the
    "fold export into quark/torch/export/" review feedback: the two already compose as-is."""
    calib_config = CalibrationConfig(
        target_sparse_ratio={"prefill": 0.5, "decode": 0.0}, block_size=8, query_block_size=1
    )
    group = ModelSparseAttentionCalibrator(calib_config).calibrate_model(tiny_model, input_ids_list)

    export_sparse_attention_config(tiny_model, {"group_0": group})
    fake_quantization_config = {"quant_method": "fake", "bits": 4}
    tiny_model.config.update({"quantization_config": fake_quantization_config})
    tiny_model.config.save_pretrained(tmp_path)

    with open(tmp_path / "config.json") as f:
        raw = json.load(f)

    assert raw["quantization_config"] == fake_quantization_config
    assert raw["sparse_attention_config"]["config_groups"]["group_0"]["algorithm"] == "skip_softmax"

    reloaded = load_sparse_attention_config_from_checkpoint(tmp_path)
    assert reloaded is not None
    assert reloaded["config_groups"]["group_0"]["algorithm"] == "skip_softmax"


def test_exported_config_json_is_plain_json_serializable(
    tiny_model: Any, input_ids_list: list[torch.Tensor], tmp_path: Path
) -> None:
    calib_config = CalibrationConfig(
        target_sparse_ratio={"prefill": 0.5, "decode": 0.0}, block_size=8, query_block_size=1
    )
    group = ModelSparseAttentionCalibrator(calib_config).calibrate_model(tiny_model, input_ids_list)

    export_sparse_attention_config(tiny_model, {"group_0": group})
    tiny_model.config.save_pretrained(tmp_path)

    with open(tmp_path / "config.json") as f:
        raw = json.load(f)
    assert "sparse_attention_config" in raw
