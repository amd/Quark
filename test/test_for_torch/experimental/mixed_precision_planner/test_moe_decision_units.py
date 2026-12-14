#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Routed-expert Decision Units, pre-quantized modules, and the searchable budget scope."""

from __future__ import annotations

import copy
import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from quark.experimental.torch.mixed_precision_planner import MixedPrecisionStrategy
from quark.experimental.torch.mixed_precision_planner.accounting.budget import searchable_param_count
from quark.experimental.torch.mixed_precision_planner.accounting.cost import calculate_weight_storage
from quark.experimental.torch.mixed_precision_planner.candidates import Candidates
from quark.experimental.torch.mixed_precision_planner.decision_space import DecisionSpace, build_decision_space
from quark.experimental.torch.mixed_precision_planner.deployment_backends import get_deployment_backend
from quark.experimental.torch.mixed_precision_planner.errors import EvaluatorUnavailableError, SchemaValidationError
from quark.experimental.torch.mixed_precision_planner.evaluators import vllm as vllm_evaluator
from quark.experimental.torch.mixed_precision_planner.mixed_precision_strategy import BudgetScope
from quark.experimental.torch.mixed_precision_planner.qconfig_builder import compile_qconfig
from quark.experimental.torch.mixed_precision_planner.quantizable_modules import ModuleStatus, QuantizableModule
from quark.experimental.torch.mixed_precision_planner.search_algorithms.linear_programming import search_candidates
from quark.experimental.torch.mixed_precision_planner.sensitivity_methods.weight_mse import calculate_weight_mse
from quark.experimental.torch.mixed_precision_planner.sensitivity_profile import (
    SensitivityProfile,
    build_sensitivity_profile,
)

HIDDEN = 32
INTERMEDIATE = 32
NUM_EXPERTS = 4
MOE_EXCLUDES = ["*.shared_experts.*", "*.mlp.gate_up_proj", "*.mlp.down_proj"]


def _linear(in_features: int, out_features: int) -> nn.Linear:
    return nn.Linear(in_features, out_features, bias=False)


class FP8Linear(nn.Linear):
    """Stand-in for transformers' FP8Linear: an FP8 weight plus its block scales."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__(in_features, out_features, bias=False)
        self.weight = nn.Parameter(
            torch.zeros(out_features, in_features, dtype=torch.float8_e4m3fn), requires_grad=False
        )
        self.weight_scale_inv = nn.Parameter(torch.ones(out_features, in_features // 32, dtype=torch.uint8), False)
        self.block_size = (1, 32)


class Indexer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = _linear(HIDDEN, 32)
        self.k_proj = _linear(HIDDEN, 32)


class Attention(nn.Module):
    def __init__(self, prequantized: bool) -> None:
        super().__init__()
        make = FP8Linear if prequantized else _linear
        self.q_proj = make(HIDDEN, HIDDEN)
        self.k_proj = make(HIDDEN, HIDDEN)
        self.v_proj = make(HIDDEN, HIDDEN)
        self.o_proj = make(HIDDEN, HIDDEN)
        self.indexer = Indexer()


class DenseMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gate_up_proj = _linear(HIDDEN, 2 * INTERMEDIATE)
        self.down_proj = _linear(INTERMEDIATE, HIDDEN)


class RoutedExperts(nn.Module):
    """Per-expert Linears sliced out of fused 3D tensors, the layout ``QuarkExperts`` produces."""

    def __init__(self, generator: torch.Generator) -> None:
        super().__init__()
        # Created directly in BF16 so the per-expert weights stay views of these two storages.
        gate_up = torch.randn(NUM_EXPERTS, 2 * INTERMEDIATE, HIDDEN, generator=generator).to(torch.bfloat16)
        down = torch.randn(NUM_EXPERTS, HIDDEN, INTERMEDIATE, generator=generator).to(torch.bfloat16)
        for index in range(NUM_EXPERTS):
            expert = nn.Module()
            expert.gate_proj = _linear(HIDDEN, INTERMEDIATE)
            expert.up_proj = _linear(HIDDEN, INTERMEDIATE)
            expert.down_proj = _linear(INTERMEDIATE, HIDDEN)
            expert.gate_proj.weight = nn.Parameter(gate_up[index, :INTERMEDIATE], requires_grad=False)
            expert.up_proj.weight = nn.Parameter(gate_up[index, INTERMEDIATE:], requires_grad=False)
            expert.down_proj.weight = nn.Parameter(down[index], requires_grad=False)
            setattr(self, str(index), expert)


class MoEMLP(nn.Module):
    def __init__(self, generator: torch.Generator) -> None:
        super().__init__()
        self.experts = RoutedExperts(generator)
        self.shared_experts = DenseMLP()


class Layer(nn.Module):
    def __init__(self, *, moe: bool, prequantized: bool, generator: torch.Generator) -> None:
        super().__init__()
        self.self_attn = Attention(prequantized)
        self.mlp = MoEMLP(generator) if moe else DenseMLP()


class TinyMiniMaxM3(nn.Module):
    """Layer 0 is dense and layers 1-2 are MoE, like MiniMax-M3's ``moe_layer_freq``."""

    def __init__(self, *, prequantized: bool = False) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(0)
        self.config = SimpleNamespace(model_type="minimax_m3_vl")
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.layers = nn.ModuleList(
            [Layer(moe=index > 0, prequantized=prequantized, generator=generator) for index in range(3)]
        )
        self.lm_head = _linear(HIDDEN, 64)
        for module in self.modules():
            if isinstance(module, nn.Linear) and module.weight.dtype == torch.float32:
                module.to(torch.bfloat16)


def experts_unit(layer: int) -> str:
    return f"model.language_model.layers.{layer}.mlp.experts"


def make_strategy(
    *,
    deployment_backend: str = "vllm",
    scope: str = "searchable",
    budget: float = 11.0,
    num_candidates: int = 1,
    exclude_patterns: list[str] | None = None,
    schemes: list[str] | None = None,
) -> MixedPrecisionStrategy:
    return MixedPrecisionStrategy.from_dict(
        {
            "schema_version": 2,
            "hardware": {"target": "mi355"},
            "deployment_backend": {"name": deployment_backend},
            "decision_space": {
                "exclude_patterns": MOE_EXCLUDES if exclude_patterns is None else exclude_patterns,
                "quantization_formats": schemes or ["mxfp4"],
            },
            "sensitivity_profile": {"method": "weight_mse"},
            "calibration": {"dataset": "pileval", "num_samples": 16, "max_length": 512, "batch_size": 1},
            "search": {
                "granularity": "fine",
                "algorithm": "linear_programming",
                "budget": {"metric": "effective_bits", "value": budget, "scope": scope},
                "num_candidates": num_candidates,
                "diversity": {"high_impact_fraction": 1.0, "min_high_impact_differences": 1},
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


def build_inputs(
    strategy: MixedPrecisionStrategy, *, prequantized: bool = False
) -> tuple[TinyMiniMaxM3, DecisionSpace, SensitivityProfile]:
    model = TinyMiniMaxM3(prequantized=prequantized)
    space = build_decision_space(model, strategy)
    return model, space, build_sensitivity_profile(model, space, strategy)


def test_vllm_groups_all_routed_experts_of_a_layer_into_one_unfused_unit() -> None:
    _, space, _ = build_inputs(make_strategy())
    units = {unit.unit_id: unit for unit in space.payload.decision_units}
    assert sorted(units) == [experts_unit(1), experts_unit(2)]
    for unit in units.values():
        assert not unit.fused
        assert unit.allowed_schemes == ("native", "mxfp4")
        assert len(unit.members) == NUM_EXPERTS * 3
        assert all(member.startswith(unit.unit_id + ".") for member in unit.members)

    modules = {module.name: module for module in space.payload.modules}
    gate = modules[f"{experts_unit(1)}.0.gate_proj"]
    up = modules[f"{experts_unit(1)}.0.up_proj"]
    weights = dict(TinyMiniMaxM3().named_parameters())
    gate_weight = weights[f"{experts_unit(1)}.0.gate_proj.weight"]
    assert gate_weight.untyped_storage().nbytes() > gate_weight.numel() * gate_weight.element_size()
    # Expert slices share storage with the fused tensor but are independent, searchable weights.
    assert gate.status is up.status is ModuleStatus.SEARCHABLE
    assert gate.storage_aliases == (f"{gate.name}.weight",)
    assert up.storage_offset == INTERMEDIATE * HIDDEN
    assert modules["model.language_model.layers.1.mlp.shared_experts.gate_up_proj"].status is (
        ModuleStatus.FORCED_NATIVE_USER
    )
    assert modules["model.language_model.layers.1.self_attn.indexer.q_proj"].status is ModuleStatus.TEMPLATE_EXCLUDED


def test_no_fusion_keeps_one_unit_per_expert_linear() -> None:
    _, space, _ = build_inputs(make_strategy(deployment_backend="no_fusion"))
    assert len(space.payload.decision_units) == 2 * NUM_EXPERTS * 3
    assert all(len(unit.members) == 1 and not unit.fused for unit in space.payload.decision_units)


def _module(name: str, status: ModuleStatus = ModuleStatus.SEARCHABLE) -> QuantizableModule:
    return QuantizableModule(
        name=name,
        weight_shape=(32, 32),
        source_dtype="bfloat16",
        num_params=1024,
        layer_index=0,
        storage_id=f"sha256:{name}",
        storage_offset=0,
        weight_stride=(32, 1),
        storage_aliases=(f"{name}.weight",),
        status=status,
    )


def test_vllm_folds_indexer_projections_into_attention_qkv() -> None:
    attention = "layers.0.self_attn"
    names = ("q_proj", "k_proj", "v_proj", "indexer.q_proj", "indexer.k_proj")
    (group,) = get_deployment_backend("vllm").build_groups(tuple(_module(f"{attention}.{name}") for name in names))
    assert group.unit_id == f"{attention}.qkv_proj"
    assert group.fused
    assert group.members == tuple(sorted(f"{attention}.{name}" for name in names))
    with pytest.raises(SchemaValidationError, match="incomplete"):
        get_deployment_backend("vllm").build_groups((_module(f"{attention}.indexer.q_proj"),))


def test_routed_expert_unit_forced_native_when_any_expert_is_excluded() -> None:
    strategy = make_strategy(exclude_patterns=[*MOE_EXCLUDES, "*.layers.1.mlp.experts.2.down_proj"])
    _, space, _ = build_inputs(strategy)
    assert [unit.unit_id for unit in space.payload.decision_units] == [experts_unit(2)]
    modules = {module.name: module for module in space.payload.modules}
    assert modules[f"{experts_unit(1)}.0.gate_proj"].status is ModuleStatus.FORCED_NATIVE_DEPLOYMENT


def test_module_search_space_rule_must_cover_whole_routed_expert_layer() -> None:
    # vLLM applies one scheme per FusedMoE layer, so a rule cannot pick out some experts of a layer.
    data = make_strategy().to_dict()
    data["decision_space"]["module_search_spaces"] = [
        {"module_name_patterns": ["*.layers.1.mlp.experts.0.*"], "quantization_formats": ["mxfp4"]}
    ]
    with pytest.raises(SchemaValidationError, match="split across module_search_spaces rules"):
        build_decision_space(TinyMiniMaxM3(), MixedPrecisionStrategy.from_dict(data))

    data["decision_space"]["module_search_spaces"][0]["module_name_patterns"] = ["*.layers.1.mlp.experts.*"]
    space = build_decision_space(TinyMiniMaxM3(), MixedPrecisionStrategy.from_dict(data))
    (record,) = space.payload.module_search_spaces or ()
    assert record.unit_ids == (experts_unit(1),)


def test_profile_scores_and_costs_experts_separately() -> None:
    model, space, profile = build_inputs(make_strategy())
    linears = dict(model.named_modules())
    unit = next(unit for unit in space.payload.decision_units if unit.unit_id == experts_unit(1))
    record = next(r for r in profile.payload.records if (r.unit_id, r.scheme) == (unit.unit_id, "mxfp4"))

    scores = [
        calculate_weight_mse(
            linears[member].weight,
            "mxfp4",
            total_quantizable_params=space.payload.total_quantizable_params,
            model_type="minimax_m3_vl",
        )
        for member in unit.members
    ]
    assert record.loss == sum(score.weighted_score for score in scores)
    assert record.diagnostics["squared_error"] == sum(score.squared_error for score in scores)

    member_cost = calculate_weight_storage((INTERMEDIATE, HIDDEN), "bfloat16", "mxfp4", model_type="minimax_m3_vl")
    assert record.cost.total_bits == len(unit.members) * member_cost.total_bits
    assert record.cost.effective_bits == 4.25


def test_searchable_budget_measures_only_routed_experts(tmp_path: Path) -> None:
    strategy = make_strategy(budget=11.0)
    model, space, profile = build_inputs(strategy)
    result = search_candidates(space, profile, strategy)
    payload = result.payload

    expert_params = 2 * NUM_EXPERTS * 3 * INTERMEDIATE * HIDDEN
    assert searchable_param_count(space) == expert_params
    assert payload.budget_scope is BudgetScope.SEARCHABLE
    assert payload.budget_param_count == expert_params
    assert payload.fixed_native_bits == 0
    assert payload.total_quantizable_params > expert_params

    # Budget 11 between native (16) and MXFP4 (4.25) forces exactly one of the two MoE layers to MXFP4.
    (candidate,) = payload.candidates
    assert math.isclose(candidate.effective_bits, (16 + 4.25) / 2)
    schemes = {entry.module_name: entry.scheme for entry in candidate.assignment}
    per_layer = {
        layer: {schemes[name] for name in schemes if name.startswith(experts_unit(layer) + ".")} for layer in (1, 2)
    }
    assert sorted(per_layer.values(), key=sorted) == [{"mxfp4"}, {"native"}]
    assert {scheme for name, scheme in schemes.items() if ".experts." not in name} == {"native"}

    result.save(tmp_path / "candidates.json")
    assert Candidates.load(tmp_path / "candidates.json").payload == payload
    with pytest.raises(SchemaValidationError, match="searchable"):
        replace(payload, fixed_native_bits=1)
    with pytest.raises(SchemaValidationError, match="quantizable"):
        replace(payload, budget_scope=BudgetScope.QUANTIZABLE)

    qconfig, audit = compile_qconfig(model, space, candidate, sync_moe_expert_input_amax=True)
    quantized = {name for name in schemes if schemes[name] == "mxfp4"}
    assert set(qconfig.layer_quant_config) == quantized == set(audit.resolved_quantized)


def test_quantizable_budget_still_counts_fixed_native_storage() -> None:
    strategy = make_strategy(scope="quantizable", budget=15.9)
    _, space, profile = build_inputs(strategy)
    payload = search_candidates(space, profile, strategy).payload
    assert payload.budget_param_count == payload.total_quantizable_params == space.payload.total_quantizable_params
    assert payload.fixed_native_bits > 0


def test_prequantized_linears_are_kept_and_require_searchable_scope() -> None:
    strategy = make_strategy()
    model, space, profile = build_inputs(strategy, prequantized=True)
    prequantized = [module for module in space.payload.modules if module.status is ModuleStatus.PREQUANTIZED]
    assert len(prequantized) == 3 * 4
    assert {module.source_dtype for module in prequantized} == {"float8_e4m3fn"}
    assert all(".self_attn." in module.name and ".indexer." not in module.name for module in prequantized)
    assert {cost.storage_id for cost in profile.payload.fixed_native_costs}.isdisjoint(
        module.storage_id for module in prequantized
    )
    (candidate,) = search_candidates(space, profile, strategy).payload.candidates
    assert all(
        entry.scheme == "native"
        for entry in candidate.assignment
        if entry.module_name in {m.name for m in prequantized}
    )
    compile_qconfig(model, space, candidate, sync_moe_expert_input_amax=True)

    with pytest.raises(SchemaValidationError, match="pre-quantized"):
        build_sensitivity_profile(model, space, make_strategy(scope="quantizable"))


def _vllm_runtime_names() -> tuple[str, ...]:
    """Quantizable module names the Quark fake-quant worker reports for MiniMax-M3 in vLLM."""
    names = []
    for layer in range(3):
        prefix = f"language_model.model.layers.{layer}"
        names.append(f"{prefix}.self_attn.o_proj")
        if layer == 0:
            names += [f"{prefix}.mlp.gate_up_proj", f"{prefix}.mlp.down_proj"]
        else:
            names += [
                f"{prefix}.block_sparse_moe.experts",
                f"{prefix}.block_sparse_moe.shared_experts.gate_up_proj",
                f"{prefix}.block_sparse_moe.shared_experts.down_proj",
            ]
    return tuple(sorted(names))


def test_vllm_evaluator_maps_minimax_experts_and_excludes_every_other_runtime_module() -> None:
    strategy = make_strategy(budget=11.0)
    _, space, profile = build_inputs(strategy)
    (candidate,) = search_candidates(space, profile, strategy).payload.candidates
    runtime_names = _vllm_runtime_names()

    targets = vllm_evaluator._resolve_runtime_targets(space, runtime_names)
    assert targets == {
        experts_unit(1): "language_model.model.layers.1.block_sparse_moe.experts",
        experts_unit(2): "language_model.model.layers.2.block_sparse_moe.experts",
    }

    qconfig, quantized, native = vllm_evaluator._build_runtime_qconfig(space, candidate, targets, runtime_names)
    assert len(quantized) == len(native) == 1
    assert set(qconfig.layer_quant_config) == set(quantized)
    # Shared experts and the other fixed modules are excluded by exact name, so the worker's ``*experts*``
    # alias for routed experts cannot pull the pre-quantized shared experts into the quantized set.
    assert set(qconfig.exclude) == set(runtime_names) - set(quantized)
    assert "language_model.model.layers.1.block_sparse_moe.shared_experts.gate_up_proj" in qconfig.exclude


def test_vllm_tensor_parallel_requires_tp_invariant_schemes_and_block_aligned_shards() -> None:
    _, space, _ = build_inputs(make_strategy())
    vllm_evaluator.validate_vllm_tensor_parallel(space, 1)
    # in_features=32 is one MXFP4 block, so a row-parallel split over two ranks would cut it.
    with pytest.raises(SchemaValidationError, match="split"):
        vllm_evaluator.validate_vllm_tensor_parallel(space, 2)

    _, fp8_space, _ = build_inputs(make_strategy(schemes=["fp8", "mxfp4"]))
    with pytest.raises(SchemaValidationError, match="TP-invariant"):
        vllm_evaluator.validate_vllm_tensor_parallel(fp8_space, 2)

    # Only the schemes candidates use matter: allowing fp8 is fine while no candidate assigns it.
    member = fp8_space.payload.decision_units[0].members[0]
    native_only = SimpleNamespace(assignment=[SimpleNamespace(module_name=member, scheme="native")])
    vllm_evaluator.validate_vllm_tensor_parallel(fp8_space, 2, [native_only])  # type: ignore[list-item]
    uses_fp8 = SimpleNamespace(assignment=[SimpleNamespace(module_name=member, scheme="fp8")])
    with pytest.raises(SchemaValidationError, match="TP-invariant"):
        vllm_evaluator.validate_vllm_tensor_parallel(fp8_space, 2, [uses_fp8])  # type: ignore[list-item]


def test_vllm_evaluator_rejects_searchable_shared_experts() -> None:
    _, space, _ = build_inputs(make_strategy())
    vllm_evaluator.validate_vllm_decision_space(space)
    _, shared_space, _ = build_inputs(make_strategy(exclude_patterns=["*.mlp.gate_up_proj", "*.mlp.down_proj"]))
    with pytest.raises(EvaluatorUnavailableError, match="shared experts"):
        vllm_evaluator.validate_vllm_decision_space(shared_space)


def test_model_state_fingerprint_is_taken_after_moe_preprocess() -> None:
    # Profiling hashes the preprocessed model (per-expert Linears); evaluators and export hash a freshly loaded
    # one (fused 3D experts). Both must agree, or every MoE plan fails its checkpoint binding.
    transformers = pytest.importorskip("transformers")
    from quark.common.utils.import_utils import is_transformers_version_higher_or_equal

    if not is_transformers_version_higher_or_equal("5.0.0"):
        pytest.skip("Per-expert MoE preprocessing requires transformers>=5.")
    from quark.experimental.torch.mixed_precision_planner.fingerprints import model_state_fingerprint
    from quark.torch.utils.llm.model_preparation import preprocess_for_quantization

    config = transformers.Qwen3MoeConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        num_experts=4,
        num_experts_per_tok=2,
    )
    torch.manual_seed(0)
    fresh = transformers.Qwen3MoeForCausalLM(config)
    profiled = copy.deepcopy(fresh)
    preprocess_for_quantization(profiled)
    assert any(".experts.0." in name for name in profiled.state_dict())
    assert not any(".experts.0." in name for name in fresh.state_dict())
    assert model_state_fingerprint(fresh) == model_state_fingerprint(profiled)
