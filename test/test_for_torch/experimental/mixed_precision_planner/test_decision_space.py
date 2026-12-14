#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
import torch
from torch import nn

import quark.experimental.torch.mixed_precision_planner.decision_space as decision_space_module
from quark.common.utils.testing_utils import require_torch_multi_gpu
from quark.experimental.torch.mixed_precision_planner import (
    DecisionSpace,
    MixedPrecisionStrategy,
    hardware_capability,
)
from quark.experimental.torch.mixed_precision_planner._serialization import sha256_json
from quark.experimental.torch.mixed_precision_planner.accounting.cost import calculate_weight_storage
from quark.experimental.torch.mixed_precision_planner.decision_space import (
    DecisionSpacePayload,
    DecisionUnit,
    build_decision_space,
    linear_weight_device_type,
)
from quark.experimental.torch.mixed_precision_planner.errors import ArtifactCompatibilityError, SchemaValidationError
from quark.experimental.torch.mixed_precision_planner.hardware_capability import (
    get_supported_schemes,
    validate_requested_schemes,
)
from quark.experimental.torch.mixed_precision_planner.mixed_precision_strategy import HardwareTarget
from quark.experimental.torch.mixed_precision_planner.quantizable_modules import ModuleStatus
from quark.experimental.torch.mixed_precision_planner.sensitivity_methods.weight_mse import calculate_weight_mse


class TinyAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = nn.Linear(4, 4, bias=False)
        self.k_proj = nn.Linear(4, 2, bias=False)
        self.v_proj = nn.Linear(4, 2, bias=False)
        self.o_proj = nn.Linear(4, 4, bias=False)


class TinyMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(4, 8, bias=False)
        self.up_proj = nn.Linear(4, 8, bias=False)
        self.down_proj = nn.Linear(8, 4, bias=False)


class TinyLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = TinyAttention()
        self.mlp = TinyMLP()


class TinyDenseModel(nn.Module):
    def __init__(self, *, model_type: str = "qwen3", dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.config = SimpleNamespace(model_type=model_type)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([TinyLayer()])
        self.lm_head = nn.Linear(4, 8, bias=False)
        self.to(dtype=dtype)


def make_strategy(
    *,
    exclude_patterns: list[str] | None = None,
    deployment_backend: str = "no_fusion",
    evaluator_backend: str = "hf",
    schemes: list[str] | None = None,
) -> MixedPrecisionStrategy:
    decision_space: dict[str, object] = {"exclude_patterns": exclude_patterns or []}
    if schemes is not None:
        decision_space["quantization_formats"] = schemes
    return MixedPrecisionStrategy.from_dict(
        {
            "schema_version": 2,
            "hardware": {"target": "mi355"},
            "deployment_backend": {"name": deployment_backend},
            "decision_space": decision_space,
            "sensitivity_profile": {"method": "weight_mse"},
            "calibration": {
                "dataset": "pileval",
                "num_samples": 16,
                "max_length": 512,
                "batch_size": 1,
            },
            "search": {
                "granularity": "fine",
                "algorithm": "linear_programming",
                "budget": {"metric": "effective_bits", "value": 8.5, "scope": "quantizable"},
                "num_candidates": 5,
            },
            "plan_selection": {
                "evaluator": {"backend": evaluator_backend},
                "eval_tokens": {"dataset": "wikitext2", "num_chunks": 1, "max_length": 2048},
                "quality_metrics": [{"name": "ppl", "max_degradation": 0.02}],
                "selection_policy": "lowest_effective_bits",
            },
            "output": {"dir": "./run"},
            "seed": 42,
        }
    )


def test_build_decision_space_and_round_trip(tmp_path: Path) -> None:
    space = build_decision_space(TinyDenseModel(), make_strategy(exclude_patterns=["*.k_proj"]))
    by_name = {module.name: module for module in space.payload.modules}

    assert space.payload.model_type == "qwen3"
    assert space.payload.deployment_backend == "no_fusion"
    assert space.payload.supported_schemes == ("native", "fp8", "ptpc_fp8", "mxfp4_fp8", "mxfp4", "mxfp8_e4m3")
    assert by_name["lm_head"].status is ModuleStatus.TEMPLATE_EXCLUDED
    assert by_name["model.layers.0.self_attn.k_proj"].status is ModuleStatus.FORCED_NATIVE_USER
    assert len(space.payload.decision_units) == 6
    assert space.payload.total_quantizable_params == 144
    assert space.payload.matched_user_patterns == {
        "*.k_proj": ("model.layers.0.self_attn.k_proj",),
    }

    path = tmp_path / "decision_space.json"
    space.save(path)
    loaded = DecisionSpace.load(path)
    assert loaded == space
    loaded.validate_compatibility(make_strategy(exclude_patterns=["*.k_proj"]))
    with pytest.raises(ArtifactCompatibilityError, match="inputs"):
        loaded.validate_compatibility(make_strategy())
    loaded.validate_compatibility(make_strategy(exclude_patterns=["*.k_proj"], evaluator_backend="vllm"))
    loaded.payload.matched_user_patterns["tampered"] = ()
    with pytest.raises(SchemaValidationError, match="Artifact envelope"):
        loaded.validate_integrity()


def test_model_fingerprint_is_independent_of_user_excludes() -> None:
    first = build_decision_space(TinyDenseModel(), make_strategy())
    second = build_decision_space(TinyDenseModel(), make_strategy(exclude_patterns=["*.k_proj"]))
    assert first.model_fingerprint == second.model_fingerprint
    assert first.artifact_id != second.artifact_id


def test_evaluator_does_not_change_no_fusion_decision_space() -> None:
    hf_space = build_decision_space(TinyDenseModel(), make_strategy(evaluator_backend="hf"))
    vllm_space = build_decision_space(TinyDenseModel(), make_strategy(evaluator_backend="vllm"))
    assert hf_space.payload == vllm_space.payload
    assert hf_space.artifact_id == vllm_space.artifact_id
    assert hf_space.artifact.input_fingerprints == vllm_space.artifact.input_fingerprints
    assert len(vllm_space.payload.decision_units) == 7
    assert all(len(unit.members) == 1 for unit in vllm_space.payload.decision_units)


def test_vllm_deployment_constraints_apply_with_hf_evaluator() -> None:
    strategy = make_strategy(deployment_backend="vllm", evaluator_backend="hf")
    space = build_decision_space(TinyDenseModel(), strategy)
    units = {unit.unit_id: unit for unit in space.payload.decision_units}
    assert units["model.layers.0.self_attn.qkv_proj"].members == (
        "model.layers.0.self_attn.k_proj",
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.self_attn.v_proj",
    )
    assert space.payload.deployment_backend == "vllm"


@pytest.mark.parametrize("deployment_backend", ["no_fusion", "vllm"])
def test_mx_schemes_are_offered_only_to_units_with_divisible_input_dimensions(deployment_backend: str) -> None:
    model = TinyDenseModel()
    mlp = model.model.layers[0].mlp
    mlp.gate_proj = nn.Linear(32, 8, bias=False, dtype=torch.bfloat16)
    mlp.up_proj = nn.Linear(32, 8, bias=False, dtype=torch.bfloat16)
    space = build_decision_space(model, make_strategy(deployment_backend=deployment_backend))
    units = {unit.unit_id: unit for unit in space.payload.decision_units}

    if deployment_backend == "vllm":
        divisible_units = {"model.layers.0.mlp.gate_up_proj"}
    else:
        divisible_units = {"model.layers.0.mlp.gate_proj", "model.layers.0.mlp.up_proj"}
    for unit_id, unit in units.items():
        if unit_id in divisible_units:
            assert unit.allowed_schemes == ("native", "fp8", "ptpc_fp8", "mxfp4_fp8", "mxfp4", "mxfp8_e4m3")
        else:
            assert unit.allowed_schemes == ("native", "fp8", "ptpc_fp8")
    assert space.payload.supported_schemes == ("native", "fp8", "ptpc_fp8", "mxfp4_fp8", "mxfp4", "mxfp8_e4m3")


def test_shared_storage_is_forced_native_and_counted_once() -> None:
    model = TinyDenseModel()
    model.model.layers[0].self_attn.o_proj.weight = model.model.layers[0].self_attn.q_proj.weight
    space = build_decision_space(model, make_strategy())
    by_name = {module.name: module for module in space.payload.modules}

    q_proj = by_name["model.layers.0.self_attn.q_proj"]
    o_proj = by_name["model.layers.0.self_attn.o_proj"]
    assert q_proj.status is ModuleStatus.FORCED_NATIVE_ALIAS
    assert o_proj.status is ModuleStatus.FORCED_NATIVE_ALIAS
    assert q_proj.storage_id == o_proj.storage_id
    assert space.payload.total_quantizable_params == 128


def test_overlapping_storage_views_are_rejected() -> None:
    model = TinyDenseModel()
    shared = torch.zeros((8, 4), dtype=torch.bfloat16)
    model.model.layers[0].self_attn.q_proj.weight = nn.Parameter(shared[:4])
    model.model.layers[0].self_attn.o_proj.weight = nn.Parameter(shared[2:6])
    with pytest.raises(SchemaValidationError, match="partially overlaps"):
        build_decision_space(model, make_strategy())


def test_disjoint_storage_views_are_independent_modules() -> None:
    # QuarkExperts slices every expert out of one fused 3D tensor, so its weights are disjoint views.
    model = TinyDenseModel()
    shared = torch.zeros((8, 4), dtype=torch.bfloat16)
    model.model.layers[0].self_attn.q_proj.weight = nn.Parameter(shared[:4])
    model.model.layers[0].self_attn.o_proj.weight = nn.Parameter(shared[4:])
    payload = build_decision_space(model, make_strategy()).payload
    modules = {module.name: module for module in payload.modules}
    q_proj = modules["model.layers.0.self_attn.q_proj"]
    o_proj = modules["model.layers.0.self_attn.o_proj"]
    assert q_proj.status is o_proj.status is ModuleStatus.SEARCHABLE
    assert q_proj.storage_id != o_proj.storage_id
    assert (q_proj.storage_offset, o_proj.storage_offset) == (0, 16)
    assert payload.total_quantizable_params == 144


def test_decision_space_rejects_invalid_models_and_patterns() -> None:
    with pytest.raises(SchemaValidationError, match="did not match"):
        build_decision_space(TinyDenseModel(), make_strategy(exclude_patterns=["*.missing"]))
    with pytest.raises(SchemaValidationError, match="BF16 or FP16"):
        build_decision_space(TinyDenseModel(dtype=torch.float32), make_strategy())
    with pytest.raises(SchemaValidationError, match="MVP only supports model types"):
        build_decision_space(TinyDenseModel(model_type="qwen2"), make_strategy())
    with pytest.raises(SchemaValidationError, match="MVP only supports model types"):
        build_decision_space(TinyDenseModel(model_type="qwen3_moe"), make_strategy())
    with pytest.raises(SchemaValidationError, match="config.model_type"):
        build_decision_space(nn.Linear(4, 4).to(torch.bfloat16), make_strategy())

    no_linears = nn.Module()
    no_linears.config = SimpleNamespace(model_type="qwen3")
    with pytest.raises(SchemaValidationError, match="no nn.Linear"):
        build_decision_space(no_linears, make_strategy())

    invalid_weight = TinyDenseModel()
    invalid_weight.model.layers[0].self_attn.q_proj.weight = nn.Parameter(torch.zeros(4, dtype=torch.bfloat16))
    with pytest.raises(SchemaValidationError, match="rank 2"):
        build_decision_space(invalid_weight, make_strategy())

    meta_model = TinyDenseModel()
    meta_model.to(device="meta")
    with pytest.raises(SchemaValidationError, match="materialized"):
        build_decision_space(meta_model, make_strategy())


def test_hardware_capability_rejects_invalid_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(SchemaValidationError, match="hardware"):
        get_supported_schemes(cast(HardwareTarget, "mi300"), "llama")
    with pytest.raises(SchemaValidationError, match="MVP only supports model types"):
        get_supported_schemes(HardwareTarget.MI355, "qwen2")

    monkeypatch.setattr(
        "quark.experimental.torch.mixed_precision_planner.hardware_capability.LLMTemplate.get_supported_schemes",
        lambda _self: ["fp8"],
    )
    with pytest.raises(SchemaValidationError, match="ptpc_fp8"):
        get_supported_schemes(HardwareTarget.MI355, "qwen3")


def test_requested_schemes_are_validated_against_the_hardware() -> None:
    validate_requested_schemes(HardwareTarget.MI355, ("native", "fp8", "ptpc_fp8"))
    with pytest.raises(SchemaValidationError, match=r"\['nvfp4'\] are not supported on mi355"):
        validate_requested_schemes(HardwareTarget.MI355, ("fp8", "nvfp4"))
    with pytest.raises(SchemaValidationError, match="hardware"):
        validate_requested_schemes(cast(HardwareTarget, "mi300"), ("fp8",))


def test_supported_schemes_start_with_native() -> None:
    assert hardware_capability._MI355_SCHEMES[0] == "native"


@pytest.mark.parametrize("scheme", hardware_capability._MI355_SCHEMES[1:])
def test_every_allowed_scheme_can_be_profiled(scheme: str) -> None:
    weight = torch.linspace(-1, 1, 64 * 128, dtype=torch.bfloat16).reshape(64, 128)
    cost = calculate_weight_storage(tuple(weight.shape), "bfloat16", scheme, model_type="qwen3")
    assert 0 < cost.effective_bits < 16
    score = calculate_weight_mse(weight, scheme, total_quantizable_params=weight.numel(), model_type="qwen3")
    assert 0 < score.relative_mse < 1


def test_decision_space_uses_requested_schemes_in_canonical_order() -> None:
    subset = build_decision_space(TinyDenseModel(), make_strategy(schemes=["fp8"]))
    assert subset.payload.supported_schemes == ("native", "fp8")
    assert all(unit.allowed_schemes == ("native", "fp8") for unit in subset.payload.decision_units)

    forward = build_decision_space(TinyDenseModel(), make_strategy(schemes=["fp8", "ptpc_fp8"]))
    backward = build_decision_space(TinyDenseModel(), make_strategy(schemes=["ptpc_fp8", "fp8"]))
    assert forward.payload.supported_schemes == ("native", "fp8", "ptpc_fp8")
    assert forward.payload == backward.payload
    assert forward.artifact_id == backward.artifact_id

    # native is always a candidate, so listing it does not change the Decision Space.
    with_native = build_decision_space(TinyDenseModel(), make_strategy(schemes=["native", "fp8"]))
    assert with_native.payload == subset.payload
    assert with_native.artifact_id == subset.artifact_id

    # Selecting schemes is a Decision Space input: later stages must not reuse the artifact.
    with pytest.raises(ArtifactCompatibilityError, match="inputs"):
        subset.validate_compatibility(make_strategy())
    with pytest.raises(ArtifactCompatibilityError, match="inputs"):
        subset.validate_compatibility(make_strategy(schemes=["ptpc_fp8"]))
    subset.validate_compatibility(make_strategy(schemes=["fp8"]))


def test_decision_space_fingerprint_ignores_how_the_default_schemes_are_spelled() -> None:
    default = build_decision_space(TinyDenseModel(), make_strategy())
    # The resolved candidate set is always part of the fingerprint, also when it is the default set.
    assert default.artifact.input_fingerprints["decision_space"] != sha256_json({"exclude_patterns": []})

    explicit = build_decision_space(
        TinyDenseModel(), make_strategy(schemes=["ptpc_fp8", "fp8", "mxfp8_e4m3", "mxfp4", "mxfp4_fp8"])
    )
    assert explicit.payload == default.payload
    assert explicit.artifact_id == default.artifact_id
    default.validate_compatibility(
        make_strategy(schemes=["native", "fp8", "ptpc_fp8", "mxfp4_fp8", "mxfp4", "mxfp8_e4m3"])
    )
    explicit.validate_compatibility(make_strategy())


def test_decision_space_is_invalidated_when_the_default_schemes_change(monkeypatch: pytest.MonkeyPatch) -> None:
    default = build_decision_space(TinyDenseModel(), make_strategy())
    default.validate_compatibility(make_strategy())

    # A release that adds or removes a default scheme must not reuse a Decision Space built before it.
    supported = decision_space_module.get_supported_schemes(HardwareTarget.MI355, "qwen3")
    monkeypatch.setattr(decision_space_module, "get_supported_schemes", lambda target, model_type: supported[:3])
    with pytest.raises(ArtifactCompatibilityError, match="inputs") as excinfo:
        default.validate_compatibility(make_strategy())
    message = str(excinfo.value)
    assert "The candidate schemes changed" in message
    assert "native, fp8, ptpc_fp8, mxfp4_fp8, mxfp4, mxfp8_e4m3" in message
    assert "Regenerate the Decision Space" in message


def test_decision_space_can_select_mxfp4_only() -> None:
    space = build_decision_space(TinyDenseModel(), make_strategy(schemes=["mxfp4"]))
    assert space.payload.supported_schemes == ("native", "mxfp4")


def test_dense_llama_remains_supported() -> None:
    space = build_decision_space(TinyDenseModel(model_type="llama"), make_strategy())
    assert space.payload.model_type == "llama"
    assert space.payload.supported_schemes == ("native", "fp8", "ptpc_fp8", "mxfp4_fp8", "mxfp4", "mxfp8_e4m3")


def test_decision_unit_validates_identity_and_members() -> None:
    unit = DecisionUnit("fused", ("first", "second"), ("native", "fp8", "ptpc_fp8"), fused=True)
    assert unit.members == ("first", "second")
    with pytest.raises(SchemaValidationError, match="sorted"):
        DecisionUnit("unit", ("second", "first"), ("native", "fp8", "ptpc_fp8"), fused=False)
    with pytest.raises(SchemaValidationError, match="native"):
        DecisionUnit("unit", ("unit",), ("fp8",), fused=False)
    with pytest.raises(SchemaValidationError, match="at least two members"):
        DecisionUnit("unit", ("unit",), ("native", "fp8"), fused=True)


def test_decision_space_payload_invariants() -> None:
    payload = build_decision_space(TinyDenseModel(), make_strategy()).payload
    with pytest.raises(SchemaValidationError, match="deployment backend"):
        replace(payload, deployment_backend="other")
    with pytest.raises(SchemaValidationError, match="sorted and unique"):
        replace(payload, modules=payload.modules + (payload.modules[0],))
    with pytest.raises(SchemaValidationError, match="exactly one"):
        replace(payload, decision_units=payload.decision_units[:-1])
    with pytest.raises(SchemaValidationError, match="sorted and unique"):
        replace(payload, decision_units=payload.decision_units + (payload.decision_units[0],))
    for allowed_schemes in [("native", "int4"), ("native", "ptpc_fp8", "fp8"), ("native", "fp8", "fp8")]:
        with pytest.raises(SchemaValidationError, match="ordered subset"):
            changed_unit = replace(payload.decision_units[0], allowed_schemes=allowed_schemes)
            replace(payload, decision_units=(changed_unit,) + payload.decision_units[1:])
    with pytest.raises(SchemaValidationError, match="total_quantizable_params"):
        replace(payload, total_quantizable_params=0)
    with pytest.raises(SchemaValidationError, match="device type"):
        replace(payload, device_type="")

    assert isinstance(payload, DecisionSpacePayload)


def test_linear_weight_device_type_rejects_mixed_types() -> None:
    model = TinyDenseModel()
    assert build_decision_space(model, make_strategy()).payload.device_type == "cpu"
    model.lm_head.to("meta")
    with pytest.raises(SchemaValidationError, match="one device type"):
        linear_weight_device_type(model)


@require_torch_multi_gpu
def test_linear_weight_device_type_pins_the_type_not_the_card() -> None:
    model = TinyDenseModel()
    model.model.to("cuda:0")
    model.lm_head.to("cuda:1")
    assert linear_weight_device_type(model) == "cuda"
    model.lm_head.to("cpu")
    with pytest.raises(SchemaValidationError, match="one device type"):
        linear_weight_device_type(model)


def test_select_schemes_keeps_hardware_order_and_native() -> None:
    supported = ("native", "fp8", "ptpc_fp8")
    assert decision_space_module._select_schemes(supported, None) == supported
    assert decision_space_module._select_schemes(supported, ("ptpc_fp8",)) == ("native", "ptpc_fp8")
    assert decision_space_module._select_schemes(supported, ("ptpc_fp8", "native", "fp8")) == supported
