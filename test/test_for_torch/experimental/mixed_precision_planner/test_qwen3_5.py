#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Dense Qwen3.5 (``qwen3_5``): hybrid Gated DeltaNet and full attention, grouped as vLLM fuses the projections."""

from __future__ import annotations

import math

import pytest
import torch

from quark.common.utils.testing_utils import torch_device
from quark.experimental.torch.mixed_precision_planner import MixedPrecisionStrategy
from quark.experimental.torch.mixed_precision_planner.data import TokenDataset, TokenPurpose
from quark.experimental.torch.mixed_precision_planner.decision_space import build_decision_space
from quark.experimental.torch.mixed_precision_planner.qconfig_builder import compile_qconfig
from quark.experimental.torch.mixed_precision_planner.quantizable_modules import ModuleStatus
from quark.experimental.torch.mixed_precision_planner.search_algorithms.linear_programming import search_candidates
from quark.experimental.torch.mixed_precision_planner.sensitivity_profile import build_sensitivity_profile

qwen3_5 = pytest.importorskip("transformers.models.qwen3_5")

NUM_LAYERS = 4
HIDDEN = 64
VOCAB = 128
# Layers 0 and 2 use linear attention (Gated DeltaNet), layers 1 and 3 full attention.
LINEAR_ATTENTION_LAYERS = (0, 2)
FULL_ATTENTION_LAYERS = (1, 3)


def make_model() -> torch.nn.Module:
    torch.manual_seed(0)
    config = qwen3_5.Qwen3_5Config(
        text_config={
            "hidden_size": HIDDEN,
            "num_hidden_layers": NUM_LAYERS,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 32,
            "intermediate_size": 128,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 2,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "full_attention_interval": 2,
            "vocab_size": VOCAB,
            "mtp_num_hidden_layers": 0,
        },
        vision_config={
            "depth": 1,
            "hidden_size": 32,
            "intermediate_size": 32,
            "num_heads": 2,
            "out_hidden_size": HIDDEN,
        },
    )
    model = qwen3_5.Qwen3_5ForConditionalGeneration(config)
    return model.to(device=torch_device, dtype=torch.bfloat16).eval()


def make_strategy(*, method: str = "weight_mse") -> MixedPrecisionStrategy:
    return MixedPrecisionStrategy.from_dict(
        {
            "schema_version": 2,
            "hardware": {"target": "mi355"},
            "deployment_backend": {"name": "vllm"},
            "decision_space": {
                "module_search_spaces": [
                    {
                        "module_name_patterns": ["model.language_model.layers.*"],
                        "quantization_formats": ["mxfp4", "mxfp8_e4m3"],
                        "allow_no_quant": False,
                    }
                ]
            },
            "sensitivity_profile": {"method": method},
            "calibration": {"dataset": "pileval", "num_samples": 2, "max_length": 32, "batch_size": 1},
            "search": {
                "granularity": "fine",
                "algorithm": "linear_programming",
                # Halfway between MXFP4 (4.25 bits) and MXFP8 (8.25 bits) weights.
                "budget": {"metric": "effective_bits", "value": (4.25 + 8.25) / 2, "scope": "searchable"},
                "num_candidates": 1,
            },
            "plan_selection": {
                "evaluator": {"backend": "hf"},
                "eval_tokens": {"dataset": "wikitext2", "num_chunks": 1, "max_length": 2048},
                "quality_metrics": [{"name": "ppl", "max_degradation": 0.02}],
                "selection_policy": "lowest_effective_bits",
            },
            "output": {"dir": "./run"},
            "seed": 42,
        }
    )


def layer(index: int) -> str:
    return f"model.language_model.layers.{index}"


def expected_units() -> dict[str, tuple[str, ...]]:
    units: dict[str, tuple[str, ...]] = {}
    for index in LINEAR_ATTENTION_LAYERS:
        attention = f"{layer(index)}.linear_attn"
        units[f"{attention}.in_proj_qkvz"] = (f"{attention}.in_proj_qkv", f"{attention}.in_proj_z")
        units[f"{attention}.in_proj_ba"] = (f"{attention}.in_proj_a", f"{attention}.in_proj_b")
        units[f"{attention}.out_proj"] = (f"{attention}.out_proj",)
    for index in FULL_ATTENTION_LAYERS:
        attention = f"{layer(index)}.self_attn"
        units[f"{attention}.qkv_proj"] = tuple(f"{attention}.{proj}" for proj in ("k_proj", "q_proj", "v_proj"))
        units[f"{attention}.o_proj"] = (f"{attention}.o_proj",)
    for index in range(NUM_LAYERS):
        mlp = f"{layer(index)}.mlp"
        units[f"{mlp}.gate_up_proj"] = (f"{mlp}.gate_proj", f"{mlp}.up_proj")
        units[f"{mlp}.down_proj"] = (f"{mlp}.down_proj",)
    return units


def test_units_follow_vllm_fusion() -> None:
    model = make_model()
    payload = build_decision_space(model, make_strategy()).payload
    assert payload.model_type == "qwen3_5"

    units = {unit.unit_id: unit for unit in payload.decision_units}
    expected = expected_units()
    assert sorted(units) == sorted(expected)
    for unit_id, members in expected.items():
        unit = units[unit_id]
        assert unit.members == members
        assert unit.fused == (len(members) > 1)
        assert unit.allowed_schemes == ("native", "mxfp4", "mxfp8_e4m3")
        assert not unit.allow_no_quant

    # As in amd/Qwen3.8-27B-Quark-AWQ-MXFP4, only lm_head and the vision tower stay native.
    searchable = {module.name for module in payload.modules if module.status is ModuleStatus.SEARCHABLE}
    assert searchable == {member for members in expected.values() for member in members}
    excluded = {module.name for module in payload.modules if module.status is ModuleStatus.TEMPLATE_EXCLUDED}
    assert "lm_head" in excluded
    assert excluded - {"lm_head"} and all(name.startswith("model.visual.") for name in excluded - {"lm_head"})


@pytest.mark.parametrize("method", ["weight_mse", "output_fisher"])
def test_profile_search_and_qconfig(method: str) -> None:
    model = make_model()
    strategy = make_strategy(method=method)
    space = build_decision_space(model, strategy)
    tokens = None
    if method == "output_fisher":
        generator = torch.Generator().manual_seed(3)
        tokens = TokenDataset.create(
            purpose=TokenPurpose.CALIBRATION,
            dataset="mit-han-lab/pile-val-backup",
            split="validation",
            revision=None,
            tokenizer_id="tiny",
            tokenizer_fingerprint="sha256:test-tokenizer",
            sampling_seed=42,
            sequences=tuple(tuple(torch.randint(0, VOCAB, (32,), generator=generator).tolist()) for _ in range(2)),
        )
    profile = build_sensitivity_profile(model, space, strategy, tokens)
    records = {(record.unit_id, record.scheme): record for record in profile.payload.records}
    for unit_id in expected_units():
        for scheme in ("mxfp4", "mxfp8_e4m3"):
            assert math.isfinite(records[(unit_id, scheme)].loss)

    (candidate,) = search_candidates(space, profile, strategy).payload.candidates
    assert candidate.effective_bits <= (4.25 + 8.25) / 2
    schemes = {entry.module_name: entry.scheme for entry in candidate.assignment}
    searched = {member for members in expected_units().values() for member in members}
    for members in expected_units().values():
        assert len({schemes[member] for member in members}) == 1
    assert {schemes[member] for member in searched} == {"mxfp4", "mxfp8_e4m3"}
    assert {scheme for name, scheme in schemes.items() if name not in searched} <= {"native"}

    qconfig, audit = compile_qconfig(model, space, candidate, sync_moe_expert_input_amax=False)
    assert set(qconfig.layer_quant_config) == searched == set(audit.resolved_quantized)
