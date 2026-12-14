#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""The planner QConfig gives the routed experts of one MoE layer one static input scale, as vLLM deploys them."""

from __future__ import annotations

import functools
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from quark.experimental.torch.mixed_precision_planner import MixedPrecisionStrategy
from quark.experimental.torch.mixed_precision_planner.candidates import Candidate
from quark.experimental.torch.mixed_precision_planner.decision_space import DecisionSpace, build_decision_space
from quark.experimental.torch.mixed_precision_planner.errors import SchemaValidationError
from quark.experimental.torch.mixed_precision_planner.qconfig_builder import (
    audit_qconfig,
    compile_qconfig,
    qconfig_from_dict,
    qconfig_semantic_hash,
    qconfig_to_dict,
)
from quark.experimental.torch.mixed_precision_planner.search_algorithms.linear_programming import search_candidates
from quark.experimental.torch.mixed_precision_planner.sensitivity_profile import build_sensitivity_profile
from quark.torch import ModelQuantizer
from quark.torch.quantization.config.config import QConfig

HIDDEN = 32
INTERMEDIATE = 32
NUM_EXPERTS = 4
NUM_LAYERS = 2
PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
# The last expert of every layer receives no calibration token.
UNROUTED_EXPERT = NUM_EXPERTS - 1


class Expert(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(HIDDEN, INTERMEDIATE, bias=False)
        self.up_proj = nn.Linear(HIDDEN, INTERMEDIATE, bias=False)
        self.down_proj = nn.Linear(INTERMEDIATE, HIDDEN, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class RoutedExperts(nn.Module):
    """``<moe>.experts.<i>.<proj>`` Linears, the layout ``QuarkExperts`` produces.

    Token ``t`` goes to expert ``t % (NUM_EXPERTS - 1)`` and is scaled by ``1 + expert``, so every routed expert
    calibrates a different input amax and the last expert sees no token.
    """

    def __init__(self) -> None:
        super().__init__()
        for index in range(NUM_EXPERTS):
            setattr(self, str(index), Expert())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(x)
        expert_ids = torch.arange(x.shape[1], device=x.device) % (NUM_EXPERTS - 1)
        for index in range(NUM_EXPERTS):
            mask = expert_ids == index
            if mask.any():
                out[:, mask] = getattr(self, str(index))(x[:, mask] * (1 + index))
        return out


class MoEMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.experts = RoutedExperts()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.experts(x)


class Layer(nn.Module):
    def __init__(self, moe_name: str) -> None:
        super().__init__()
        self.moe_name = moe_name
        setattr(self, moe_name, MoEMLP())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + getattr(self, self.moe_name)(x)


class TinyRoutedMoE(nn.Module):
    def __init__(self, moe_name: str = "mlp") -> None:
        super().__init__()
        torch.manual_seed(0)
        self.config = SimpleNamespace(model_type="minimax_m3_vl")
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.layers = nn.ModuleList([Layer(moe_name) for _ in range(NUM_LAYERS)])
        self.to(torch.bfloat16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.model.language_model.layers:
            x = layer(x)
        return x


def make_strategy(scheme: str, *, sync: bool = False) -> MixedPrecisionStrategy:
    return MixedPrecisionStrategy.from_dict(
        {
            "schema_version": 2,
            "hardware": {"target": "mi355"},
            "deployment_backend": {"name": "vllm"},
            "decision_space": {"exclude_patterns": [], "quantization_formats": [scheme]},
            "sensitivity_profile": {"method": "weight_mse"},
            "calibration": {
                "dataset": "pileval",
                "num_samples": 16,
                "max_length": 512,
                "batch_size": 1,
                "sync_moe_expert_input_amax": sync,
            },
            "search": {
                "granularity": "fine",
                "algorithm": "linear_programming",
                # Below every quantized scheme's effective bits, so every routed-expert layer is quantized.
                "budget": {"metric": "effective_bits", "value": 9.0, "scope": "searchable"},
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


def calibration_data() -> list[torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    return [torch.randn(1, 12, HIDDEN, generator=generator).to(torch.bfloat16) for _ in range(2)]


def plan(scheme: str, moe_name: str = "mlp") -> tuple[TinyRoutedMoE, DecisionSpace, Candidate]:
    """Return a model with every routed-expert layer assigned ``scheme``."""
    model = TinyRoutedMoE(moe_name)
    strategy = make_strategy(scheme)
    space = build_decision_space(model, strategy)
    profile = build_sensitivity_profile(model, space, strategy)
    (candidate,) = search_candidates(space, profile, strategy).payload.candidates
    assert {entry.scheme for entry in candidate.assignment} == {scheme}
    return model, space, candidate


@functools.cache
def planned_qconfig(scheme: str) -> QConfig:
    model, space, candidate = plan(scheme)
    qconfig, _ = compile_qconfig(model, space, candidate, sync_moe_expert_input_amax=True)
    assert qconfig.sync_moe_expert_input_amax
    return qconfig


def quantize(scheme: str, *, sync: bool) -> tuple[nn.Module, torch.Tensor]:
    qconfig = replace(planned_qconfig(scheme), sync_moe_expert_input_amax=sync)
    model = ModelQuantizer(qconfig).quantize_model(TinyRoutedMoE(), calibration_data())
    with torch.no_grad():
        output = model(torch.randn(1, 12, HIDDEN, generator=torch.Generator().manual_seed(2)).to(torch.bfloat16))
    return model, output


def input_scales(model: nn.Module) -> dict[tuple[int, str], list[float]]:
    modules = dict(model.named_modules())
    scales: dict[tuple[int, str], list[float]] = {}
    for layer in range(NUM_LAYERS):
        for projection in PROJECTIONS:
            scales[(layer, projection)] = [
                float(
                    modules[f"model.language_model.layers.{layer}.mlp.experts.{expert}.{projection}"]
                    ._input_quantizer.scale.float()
                    .reshape(-1)[0]
                )
                for expert in range(NUM_EXPERTS)
            ]
    return scales


@pytest.mark.parametrize("scheme", ["fp8", "mxfp4_fp8"])
def test_static_input_scale_is_shared_by_the_routed_experts_of_a_layer(scheme: str) -> None:
    unsynced, _ = quantize(scheme, sync=False)
    per_expert = input_scales(unsynced)
    # Without the sync every routed expert keeps the scale of its own tokens.
    for scales in per_expert.values():
        assert len(set(scales[:UNROUTED_EXPERT])) > 1

    synced, _ = quantize(scheme, sync=True)
    for key, scales in input_scales(synced).items():
        # One scale per layer and projection: the max over the calibrated experts, also given to the unrouted one.
        shared = max(per_expert[key][:UNROUTED_EXPERT])
        assert scales[:UNROUTED_EXPERT] == [shared] * UNROUTED_EXPERT
        # The unrouted expert never saw a BF16 input, so its buffers stay FP32 and skip the BF16 rounding.
        assert scales[UNROUTED_EXPERT] == pytest.approx(shared, rel=2**-8)


def test_dynamic_input_is_unchanged_by_the_sync() -> None:
    _, unsynced = quantize("ptpc_fp8", sync=False)
    _, synced = quantize("ptpc_fp8", sync=True)
    assert torch.equal(unsynced, synced)


def test_strategy_field_defaults_to_false_and_must_be_a_boolean() -> None:
    data = make_strategy("fp8").to_dict()
    assert data["calibration"]["sync_moe_expert_input_amax"] is False
    del data["calibration"]["sync_moe_expert_input_amax"]
    assert MixedPrecisionStrategy.from_dict(data).calibration.sync_moe_expert_input_amax is False
    data["calibration"]["sync_moe_expert_input_amax"] = True
    assert MixedPrecisionStrategy.from_dict(data).calibration.sync_moe_expert_input_amax is True
    data["calibration"]["sync_moe_expert_input_amax"] = "true"
    with pytest.raises(SchemaValidationError, match="boolean"):
        MixedPrecisionStrategy.from_dict(data)
    with pytest.raises(SchemaValidationError, match="boolean"):
        replace(make_strategy("fp8").calibration, sync_moe_expert_input_amax=1)


def test_strategy_field_requires_the_vllm_deployment_backend() -> None:
    # With no_fusion every expert is its own unit and may get its own scheme, but Quark syncs by name across them.
    data = make_strategy("fp8", sync=True).to_dict()
    data["deployment_backend"]["name"] = "no_fusion"
    with pytest.raises(SchemaValidationError, match="requires deployment_backend.name 'vllm'.*'no_fusion'"):
        MixedPrecisionStrategy.from_dict(data)
    data["calibration"]["sync_moe_expert_input_amax"] = False
    MixedPrecisionStrategy.from_dict(data)


@pytest.mark.parametrize("sync", [True, False])
def test_qconfig_follows_and_round_trips_the_strategy_flag(sync: bool) -> None:
    model, space, candidate = plan("fp8")
    qconfig, audit = compile_qconfig(model, space, candidate, sync_moe_expert_input_amax=sync)
    assert qconfig.sync_moe_expert_input_amax is sync
    # Quark's own serialization is unchanged: the planner's qconfig.json carries the flag, only when set.
    assert "sync_moe_expert_input_amax" not in qconfig.to_dict()
    assert ("sync_moe_expert_input_amax" in qconfig_to_dict(qconfig)) is sync
    reloaded = qconfig_from_dict(qconfig_to_dict(qconfig))
    assert reloaded.sync_moe_expert_input_amax is sync
    assert audit_qconfig(model, space, candidate, reloaded).qconfig_hash == audit.qconfig_hash
    # The flag is part of the hash, so a Plan evaluated with the other setting no longer matches.
    assert qconfig_semantic_hash(replace(qconfig, sync_moe_expert_input_amax=not sync)) != audit.qconfig_hash


def test_audit_rejects_routed_experts_the_sync_cannot_match() -> None:
    # vLLM groups any ``<...>.experts.<i>.<proj>``, but Quark only syncs ``<...>.mlp.experts.<i>.<proj>``.
    model, space, candidate = plan("fp8", moe_name="block_sparse_moe")
    with pytest.raises(SchemaValidationError, match="does not match its name"):
        compile_qconfig(model, space, candidate, sync_moe_expert_input_amax=True)
    # A dynamic input scheme has no static scale to sync, so the same layout is accepted.
    model, space, candidate = plan("ptpc_fp8", moe_name="block_sparse_moe")
    compile_qconfig(model, space, candidate, sync_moe_expert_input_amax=True)


def test_qconfig_from_dict_rejects_a_non_boolean_sync_flag() -> None:
    qconfig = planned_qconfig("fp8")
    value = {**qconfig_to_dict(qconfig), "sync_moe_expert_input_amax": "true"}
    with pytest.raises(SchemaValidationError, match="must be a boolean"):
        qconfig_from_dict(value)
