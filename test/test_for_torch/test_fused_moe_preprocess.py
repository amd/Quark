#
# Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Packed MoE expert GPTQ-family algos are selected from the algorithm configurations, not by scanning module names."""

from dataclasses import replace

import pytest

from quark.torch.quantization.config.algo_configs import GPTAQ_MAP, GPTQ_MAP, QRONOS_MAP
from quark.torch.quantization.config.template import (
    LLMTemplate,
    resolve_fused_moe_algo_configs,
    rewrite_expert_modules_for_fused,
)

_GEMMA4_UNFUSED = [
    "self_attn.q_proj",
    "mlp.up_proj",
    "mlp.gate_proj",
    "mlp.down_proj",
    "experts.*.up_proj",
    "experts.*.gate_proj",
    "experts.*.down_proj",
]
_QWEN_UNFUSED = [
    "mlp.experts.*.up_proj",
    "mlp.experts.*.gate_proj",
    "mlp.experts.*.down_proj",
    "mlp.shared_expert.gate_proj",
    "mlp.shared_expert.up_proj",
]


def test_rewrite_merges_only_routed_expert_globs():
    assert rewrite_expert_modules_for_fused(_GEMMA4_UNFUSED) == [
        "self_attn.q_proj",
        "mlp.up_proj",
        "mlp.gate_proj",
        "mlp.down_proj",
        "experts.gate_up_proj",
        "experts.down_proj",
    ]


def test_rewrite_keeps_shared_expert_linears():
    assert rewrite_expert_modules_for_fused(_QWEN_UNFUSED) == [
        "mlp.experts.gate_up_proj",
        "mlp.experts.down_proj",
        "mlp.shared_expert.gate_proj",
        "mlp.shared_expert.up_proj",
    ]


def test_resolve_clones_and_does_not_mutate_the_cached_map():
    original = list(GPTAQ_MAP["gemma4"].inside_layer_modules)
    resolved = resolve_fused_moe_algo_configs(["gptaq"], "gemma4", {"gptaq": GPTAQ_MAP["gemma4"]})
    assert "experts.gate_up_proj" in resolved["gptaq"].inside_layer_modules
    assert "experts.*.gate_proj" in original
    assert GPTAQ_MAP["gemma4"].inside_layer_modules == original


def test_resolve_rejects_awq_mix():
    with pytest.raises(ValueError, match="awq"):
        resolve_fused_moe_algo_configs(["awq", "gptq"], "gemma4", {"gptq": GPTQ_MAP["gemma4"]})


def test_resolve_rejects_gpt_oss():
    with pytest.raises(ValueError, match="gpt_oss"):
        resolve_fused_moe_algo_configs(["gptq"], "gpt_oss", {"gptq": GPTQ_MAP["gpt_oss"]})


def test_resolve_rejects_dense_only_gptq():
    with pytest.raises(ValueError, match="expert"):
        resolve_fused_moe_algo_configs(["gptq"], "llama", {"gptq": GPTQ_MAP["llama"]})


@pytest.mark.parametrize(
    "modules, missing",
    [
        (["experts.*.gate_proj", "experts.*.down_proj"], "up_proj"),
        (["experts.*.up_proj", "experts.*.down_proj"], "gate_proj"),
        (["experts.*.gate_proj", "experts.*.up_proj"], "down_proj"),
    ],
)
def test_resolve_rejects_incomplete_unfused_expert_layout(modules: list[str], missing: str):
    algo_config = replace(GPTQ_MAP["gemma4"], inside_layer_modules=modules)
    with pytest.raises(ValueError, match=missing):
        resolve_fused_moe_algo_configs(["gptq"], "gemma4", {"gptq": algo_config})


def test_resolve_accepts_complete_fused_expert_layout():
    modules = ["experts.gate_up_proj", "experts.down_proj"]
    algo_config = replace(GPTQ_MAP["gemma4"], inside_layer_modules=modules)
    resolved = resolve_fused_moe_algo_configs(["gptq"], "gemma4", {"gptq": algo_config})
    assert resolved["gptq"].inside_layer_modules == modules


def test_resolve_rejects_mixed_expert_layouts():
    modules = [
        "experts.*.gate_proj",
        "experts.*.up_proj",
        "experts.*.down_proj",
        "experts.gate_up_proj",
        "experts.down_proj",
    ]
    algo_config = replace(GPTQ_MAP["gemma4"], inside_layer_modules=modules)
    with pytest.raises(ValueError, match="mix"):
        resolve_fused_moe_algo_configs(["gptq"], "gemma4", {"gptq": algo_config})


def test_resolve_accepts_routed_experts_with_shared_experts_mlp():
    """``mlp.shared_experts.*`` is a plain MLP, not a packed routed-expert tensor.

    Before the shared_experts exclusion, ``mlp.shared_experts.down_proj`` was classified as
    fused while ``mlp.experts.*.{gate,up,down}_proj`` stayed unfused, so validation raised.
    """
    modules = [
        "mlp.experts.*.gate_proj",
        "mlp.experts.*.up_proj",
        "mlp.experts.*.down_proj",
        "mlp.shared_experts.gate_proj",
        "mlp.shared_experts.up_proj",
        "mlp.shared_experts.down_proj",
    ]
    algo_config = replace(QRONOS_MAP["glm5_next"], inside_layer_modules=modules)
    resolved = resolve_fused_moe_algo_configs(["qronos"], "glm5_next", {"qronos": algo_config})
    assert resolved["qronos"].inside_layer_modules == [
        "mlp.experts.gate_up_proj",
        "mlp.experts.down_proj",
        "mlp.shared_experts.gate_proj",
        "mlp.shared_experts.up_proj",
        "mlp.shared_experts.down_proj",
    ]


def test_get_config_keeps_the_per_expert_patterns():
    """``preprocess_for_quantization`` decides whether the experts stay packed, and rewrites them then."""
    config = LLMTemplate.get("gemma4").get_config(scheme="mxfp4_weight_only", algorithm=["gptq"])
    assert config.algo_config[0].inside_layer_modules == GPTQ_MAP["gemma4"].inside_layer_modules
