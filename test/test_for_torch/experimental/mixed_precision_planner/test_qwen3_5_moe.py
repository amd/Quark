#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Qwen3.5-MoE (``qwen3_5_moe``): routed experts are searched per MoE layer, everything else stays native."""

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

qwen3_5_moe = pytest.importorskip("transformers.models.qwen3_5_moe")

NUM_LAYERS = 4
NUM_EXPERTS = 4
HIDDEN = 64
MOE_INTERMEDIATE = 32
VOCAB = 128


def make_model() -> torch.nn.Module:
    torch.manual_seed(0)
    config = qwen3_5_moe.Qwen3_5MoeConfig(
        text_config={
            "hidden_size": HIDDEN,
            "num_hidden_layers": NUM_LAYERS,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 32,
            "moe_intermediate_size": MOE_INTERMEDIATE,
            "shared_expert_intermediate_size": MOE_INTERMEDIATE,
            "num_experts": NUM_EXPERTS,
            "num_experts_per_tok": 2,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 2,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            # Layers 0 and 2 use linear attention (Gated DeltaNet), layers 1 and 3 full attention.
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
    model = qwen3_5_moe.Qwen3_5MoeForConditionalGeneration(config)
    return model.to(device=torch_device, dtype=torch.bfloat16).eval()


def make_strategy(*, method: str = "weight_mse", schemes: tuple[str, ...] = ("mxfp4_fp8",)) -> MixedPrecisionStrategy:
    return MixedPrecisionStrategy.from_dict(
        {
            "schema_version": 2,
            "hardware": {"target": "mi355"},
            "deployment_backend": {"name": "vllm"},
            "decision_space": {"quantization_formats": list(schemes)},
            "sensitivity_profile": {"method": method},
            "calibration": {
                "dataset": "pileval",
                "num_samples": 2,
                "max_length": 32,
                "batch_size": 1,
                "sync_moe_expert_input_amax": True,
            },
            "search": {
                "granularity": "fine",
                "algorithm": "linear_programming",
                # Halfway between native (16) and MXFP4 weights (4.25 bits) over the routed experts.
                "budget": {"metric": "effective_bits", "value": (16 + 4.25) / 2, "scope": "searchable"},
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


def experts_unit(layer: int) -> str:
    return f"model.language_model.layers.{layer}.mlp.experts"


def test_routed_experts_of_each_layer_form_one_unit() -> None:
    model = make_model()
    space = build_decision_space(model, make_strategy())
    payload = space.payload
    assert payload.model_type == "qwen3_5_moe"

    units = {unit.unit_id: unit for unit in payload.decision_units}
    assert sorted(units) == sorted(experts_unit(layer) for layer in range(NUM_LAYERS))
    for unit in units.values():
        assert not unit.fused
        assert unit.allowed_schemes == ("native", "mxfp4_fp8")
        assert len(unit.members) == NUM_EXPERTS * 3

    # The qwen3_5_moe template keeps attention, linear attention, shared experts, routers and the vision tower native.
    searchable = {module.name for module in payload.modules if module.status is ModuleStatus.SEARCHABLE}
    assert searchable == {member for unit in units.values() for member in unit.members}
    excluded = {module.name for module in payload.modules if module.status is ModuleStatus.TEMPLATE_EXCLUDED}
    for name in (
        "model.language_model.layers.0.linear_attn.in_proj_qkv",
        "model.language_model.layers.1.self_attn.q_proj",
        "model.language_model.layers.0.mlp.shared_expert.gate_proj",
        "model.language_model.layers.0.mlp.shared_expert_gate",
        "lm_head",
    ):
        assert name in excluded
    assert not any(".visual." in module.name for module in payload.modules if module.name in searchable)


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
    for layer in range(NUM_LAYERS):
        assert records[(experts_unit(layer), "native")].loss == 0.0
        assert math.isfinite(records[(experts_unit(layer), "mxfp4_fp8")].loss)

    (candidate,) = search_candidates(space, profile, strategy).payload.candidates
    assert math.isclose(candidate.effective_bits, (16 + 4.25) / 2)
    schemes = {entry.module_name: entry.scheme for entry in candidate.assignment}
    per_layer = [
        {schemes[m] for m in schemes if m.startswith(experts_unit(layer) + ".")} for layer in range(NUM_LAYERS)
    ]
    assert all(len(layer_schemes) == 1 for layer_schemes in per_layer)
    assert sorted(next(iter(layer_schemes)) for layer_schemes in per_layer) == ["mxfp4_fp8"] * 2 + ["native"] * 2

    qconfig, audit = compile_qconfig(
        model, space, candidate, sync_moe_expert_input_amax=strategy.calibration.sync_moe_expert_input_amax
    )
    assert qconfig.sync_moe_expert_input_amax
    quantized = {name for name, scheme in schemes.items() if scheme == "mxfp4_fp8"}
    assert set(qconfig.layer_quant_config) == quantized == set(audit.resolved_quantized)
