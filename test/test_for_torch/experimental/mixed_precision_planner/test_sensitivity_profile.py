#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from quark.experimental.torch.mixed_precision_planner import (
    MixedPrecisionStrategy,
    SensitivityProfile,
)
from quark.experimental.torch.mixed_precision_planner._serialization import sha256_json
from quark.experimental.torch.mixed_precision_planner.accounting.cost import (
    WeightStorageCost,
    calculate_weight_storage,
)
from quark.experimental.torch.mixed_precision_planner.data import TokenDataset, TokenPurpose
from quark.experimental.torch.mixed_precision_planner.decision_space import build_decision_space
from quark.experimental.torch.mixed_precision_planner.errors import (
    ArtifactCompatibilityError,
    PlanSelectionError,
    SchemaValidationError,
)
from quark.experimental.torch.mixed_precision_planner.fingerprints import (
    model_behavior_fingerprint,
    model_state_fingerprint,
)
from quark.experimental.torch.mixed_precision_planner.hardware_capability import get_scheme_config
from quark.experimental.torch.mixed_precision_planner.mixed_precision_strategy import SensitivityMethod
from quark.experimental.torch.mixed_precision_planner.sensitivity_methods import (
    SENSITIVITY_METHODS,
    SensitivityMethodImpl,
    UnitScore,
    UnitView,
)
from quark.experimental.torch.mixed_precision_planner.sensitivity_methods.weight_mse import (
    WeightMseMethod,
    WeightMseScore,
    calculate_weight_mse,
    quantize_weight_for_profile,
)
from quark.experimental.torch.mixed_precision_planner.sensitivity_profile import (
    SensitivityProfilePayload,
    build_sensitivity_profile,
)
from quark.torch.export.nn.modules.realquantizer import StaticScaledRealQuantizer
from quark.torch.quantization.config.config import QTensorConfig
from quark.torch.quantization.nn.modules.quantize_linear import QuantLinear
from quark.torch.quantization.tensor_quantize import FakeQuantizeBase


class TinyLayer(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(width, width, bias=False)
        self.k_proj = nn.Linear(width, width, bias=False)


class TinyQwen3(nn.Module):
    def __init__(self, width: int = 32) -> None:
        super().__init__()
        self.config = SimpleNamespace(model_type="qwen3")
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([TinyLayer(width)])
        self.lm_head = nn.Linear(width, 16, bias=False)
        self.to(dtype=torch.bfloat16)


def make_strategy() -> MixedPrecisionStrategy:
    return MixedPrecisionStrategy.from_dict(
        {
            "schema_version": 2,
            "hardware": {"target": "mi355"},
            "deployment_backend": {"name": "no_fusion"},
            "decision_space": {"exclude_patterns": ["*.k_proj"]},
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
                # Profiling rejects an unreachable budget; excluding k_proj keeps the minimum near 12 bits.
                "budget": {"metric": "effective_bits", "value": 16.0, "scope": "quantizable"},
                "num_candidates": 5,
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


def test_weight_storage_cost_uses_packed_shapes_and_scale_metadata() -> None:
    native = calculate_weight_storage((4, 4), "bfloat16", "native", model_type="qwen3")
    fp8 = calculate_weight_storage((4, 4), "bfloat16", "fp8", model_type="qwen3")
    ptpc = calculate_weight_storage((4, 4), "bfloat16", "ptpc_fp8", model_type="qwen3")

    assert (native.weight_bits, native.metadata_bits, native.effective_bits) == (256, 0, 16.0)
    assert (fp8.weight_bits, fp8.metadata_bits, fp8.effective_bits) == (128, 16, 9.0)
    assert (ptpc.weight_bits, ptpc.metadata_bits, ptpc.effective_bits) == (128, 64, 12.0)


@pytest.mark.parametrize(("scheme", "expected_bits"), [("mxfp4_fp8", 4.25), ("mxfp4", 4.25), ("mxfp8_e4m3", 8.25)])
@pytest.mark.parametrize("source_dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("width", [32, 64])
def test_mx_storage_matches_quark_packing(scheme: str, expected_bits: float, source_dtype: str, width: int) -> None:
    weight = torch.linspace(-1, 1, 4 * width, dtype=getattr(torch, source_dtype)).reshape(4, width)
    weight_spec = get_scheme_config("qwen3", scheme).weight
    assert isinstance(weight_spec, QTensorConfig)
    quantizer = FakeQuantizeBase.get_fake_quantize(weight_spec, device=weight.device)
    quantizer(weight)
    real_quantizer = StaticScaledRealQuantizer(
        qspec=weight_spec,
        quantizer=quantizer,
        reorder=False,
        real_quantized=True,
        float_dtype=weight.dtype,
        device=weight.device,
    )
    packed = real_quantizer.real_quantize_static_weight(weight)
    cost = calculate_weight_storage(tuple(weight.shape), source_dtype, scheme, model_type="qwen3")

    assert cost.weight_bits == packed.numel() * packed.element_size() * 8
    assert real_quantizer.scale.dtype == torch.uint8
    assert cost.metadata_bits == real_quantizer.scale.numel() * real_quantizer.scale.element_size() * 8
    assert cost.effective_bits == pytest.approx((packed.nbytes + real_quantizer.scale.nbytes) * 8 / weight.numel())
    assert cost.effective_bits == expected_bits


@pytest.mark.parametrize("scheme", ["mxfp4_fp8", "mxfp4", "mxfp8_e4m3"])
@pytest.mark.parametrize("width", [8, 33, 34])
def test_mx_storage_rejects_dimensions_that_cannot_round_trip(scheme: str, width: int) -> None:
    with pytest.raises(SchemaValidationError, match="divisible by 32.*export/reload"):
        calculate_weight_storage((4, width), "bfloat16", scheme, model_type="qwen3")


@pytest.mark.parametrize("scheme", ["fp8", "ptpc_fp8", "mxfp4_fp8", "mxfp4", "mxfp8_e4m3"])
def test_weight_qdq_matches_quant_linear(scheme: str) -> None:
    torch.manual_seed(7)
    linear = nn.Linear(8, 8, bias=False).to(dtype=torch.bfloat16)
    original = linear.weight.detach().clone()

    quant_linear = QuantLinear.from_float(linear, get_scheme_config("qwen3", scheme))
    assert isinstance(quant_linear, QuantLinear)
    expected = quant_linear.get_quant_weight(quant_linear.weight)
    actual = quantize_weight_for_profile(linear.weight, scheme, model_type="qwen3")

    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(linear.weight, original)


def test_weight_mse_semantics() -> None:
    weight = torch.linspace(-1, 1, 16, dtype=torch.bfloat16).reshape(4, 4)
    native = calculate_weight_mse(weight, "native", total_quantizable_params=32, model_type="qwen3")
    fp8 = calculate_weight_mse(weight, "fp8", total_quantizable_params=32, model_type="qwen3")
    all_zero = calculate_weight_mse(
        torch.zeros_like(weight),
        "fp8",
        total_quantizable_params=16,
        model_type="qwen3",
    )

    assert native.relative_mse == native.weighted_score == 0.0
    assert fp8.relative_mse > 0
    assert fp8.weighted_score == pytest.approx(fp8.relative_mse / 2)
    assert all_zero.relative_mse == 0.0


def test_build_sensitivity_profile_and_round_trip(tmp_path: Path) -> None:
    torch.manual_seed(11)
    model = TinyQwen3()
    strategy = make_strategy()
    space = build_decision_space(model, strategy)
    profile = build_sensitivity_profile(model, space, strategy)

    assert len(profile.payload.records) == 6
    assert {(record.unit_id, record.scheme) for record in profile.payload.records} == {
        ("model.layers.0.q_proj", "native"),
        ("model.layers.0.q_proj", "fp8"),
        ("model.layers.0.q_proj", "ptpc_fp8"),
        ("model.layers.0.q_proj", "mxfp4_fp8"),
        ("model.layers.0.q_proj", "mxfp4"),
        ("model.layers.0.q_proj", "mxfp8_e4m3"),
    }
    losses = {record.scheme: record.loss for record in profile.payload.records}
    assert 0.0 < losses["mxfp8_e4m3"] < losses["mxfp4"]
    assert profile.payload.fixed_native_costs[0].module_names == ("model.layers.0.k_proj",)
    assert profile.payload.total_quantizable_params == 2 * 32 * 32
    assert profile.artifact.upstream == {"decision_space": space.artifact_id}
    assert profile.payload.method == "weight_mse"
    assert profile.payload.method_version == 1
    q_proj_fp8 = next(
        record
        for record in profile.payload.records
        if record.unit_id == "model.layers.0.q_proj" and record.scheme == "fp8"
    )
    expected = calculate_weight_mse(
        model.model.layers[0].q_proj.weight,
        "fp8",
        total_quantizable_params=profile.payload.total_quantizable_params,
        model_type="qwen3",
    )
    assert q_proj_fp8.loss == expected.weighted_score
    assert q_proj_fp8.diagnostics == {
        "squared_error": expected.squared_error,
        "signal_power": expected.signal_power,
        "relative_mse": expected.relative_mse,
    }

    path = tmp_path / "sensitivity_profile.json"
    profile.save(path)
    assert SensitivityProfile.load(path) == profile


def test_profile_skips_mx_schemes_for_indivisible_input_dimensions() -> None:
    model = TinyQwen3(width=8)
    strategy = make_strategy()
    profile = build_sensitivity_profile(model, build_decision_space(model, strategy), strategy)

    assert {record.scheme for record in profile.payload.records} == {"native", "fp8", "ptpc_fp8"}


def test_profile_rejects_model_structure_mismatch() -> None:
    strategy = make_strategy()
    space = build_decision_space(TinyQwen3(width=8), strategy)
    with pytest.raises(ArtifactCompatibilityError, match="structure"):
        build_sensitivity_profile(TinyQwen3(width=4), space, strategy)


def test_model_fingerprints_bind_behavior_and_reject_extra_state() -> None:
    first = TinyQwen3()
    second = TinyQwen3()
    second.load_state_dict(first.state_dict())
    second.config.rope_theta = 1_000_000.0
    assert model_state_fingerprint(first) == model_state_fingerprint(second)
    assert model_behavior_fingerprint(first) != model_behavior_fingerprint(second)

    class ExtraStateModel(TinyQwen3):
        def get_extra_state(self) -> dict[str, str]:
            return {"mode": "different"}

        def set_extra_state(self, _state: object) -> None:
            pass

    with pytest.raises(SchemaValidationError, match="not a tensor"):
        model_state_fingerprint(ExtraStateModel())


def test_cost_and_profile_value_validation() -> None:
    with pytest.raises(SchemaValidationError, match="shape"):
        calculate_weight_storage((), "bfloat16", "native", model_type="qwen3")
    with pytest.raises(SchemaValidationError, match="source dtype"):
        calculate_weight_storage((4, 4), "float32", "native", model_type="qwen3")
    with pytest.raises(SchemaValidationError, match="scheme"):
        calculate_weight_storage((4, 4), "bfloat16", "mxfp6", model_type="qwen3")
    with pytest.raises(SchemaValidationError, match="total_bits"):
        WeightStorageCost(8, 8, 8, 1, 8.0)
    with pytest.raises(SchemaValidationError, match="Weight-MSE"):
        WeightMseScore(-1.0, 1.0, 1.0, 1.0)
    with pytest.raises(SchemaValidationError, match="positive"):
        calculate_weight_mse(torch.ones(1), "native", total_quantizable_params=0, model_type="qwen3")

    model = TinyQwen3()
    strategy = make_strategy()
    payload = build_sensitivity_profile(model, build_decision_space(model, strategy), strategy).payload
    with pytest.raises(SchemaValidationError, match="duplicate"):
        replace(payload, records=payload.records + (payload.records[0],))
    with pytest.raises(SchemaValidationError, match="positive"):
        replace(payload, total_quantizable_params=0)
    with pytest.raises(SchemaValidationError, match="method_version"):
        replace(payload, method_version=0)
    with pytest.raises(SchemaValidationError, match="loss"):
        replace(payload.records[0], loss=-1.0)
    with pytest.raises(SchemaValidationError, match="loss"):
        replace(payload.records[0], loss=math.inf)
    with pytest.raises(SchemaValidationError, match="diagnostics"):
        replace(payload.records[0], diagnostics={"relative_mse": math.nan})
    with pytest.raises(SchemaValidationError, match="diagnostic names"):
        replace(payload.records[0], diagnostics={"": 0.0})
    assert isinstance(payload, SensitivityProfilePayload)


def test_every_sensitivity_method_has_an_implementation() -> None:
    assert set(SENSITIVITY_METHODS) == set(SensitivityMethod)
    for method, method_cls in SENSITIVITY_METHODS.items():
        assert method_cls.name is method
        assert isinstance(method_cls.version, int) and method_cls.version > 0
    assert SENSITIVITY_METHODS[SensitivityMethod.WEIGHT_MSE] is WeightMseMethod


class _UnitCountMethod(SensitivityMethodImpl):
    """Toy method: one unit of loss per quantized member."""

    name = SensitivityMethod.WEIGHT_MSE
    version = 7

    def score(self, unit: UnitView, scheme: str) -> UnitScore:
        assert self.context.total_quantizable_params == 2 * 32 * 32
        loss = 0.0 if scheme == "native" else float(len(unit.modules))
        return UnitScore(loss=loss, diagnostics={"members": float(len(unit.modules))})


def test_profile_dispatches_to_the_registered_method(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(SENSITIVITY_METHODS, SensitivityMethod.WEIGHT_MSE, _UnitCountMethod)
    model = TinyQwen3()
    strategy = make_strategy()
    profile = build_sensitivity_profile(model, build_decision_space(model, strategy), strategy)

    assert profile.payload.method == "weight_mse"
    assert profile.payload.method_version == 7
    assert {(record.scheme, record.loss) for record in profile.payload.records} == {
        ("native", 0.0),
        ("fp8", 1.0),
        ("ptpc_fp8", 1.0),
        ("mxfp4_fp8", 1.0),
        ("mxfp4", 1.0),
        ("mxfp8_e4m3", 1.0),
    }
    assert all(record.diagnostics == {"members": 1.0} for record in profile.payload.records)


def test_profile_rejects_invalid_method_loss(monkeypatch: pytest.MonkeyPatch) -> None:
    class NegativeLoss(_UnitCountMethod):
        def score(self, unit: UnitView, scheme: str) -> UnitScore:
            return UnitScore(loss=-1.0)

    monkeypatch.setitem(SENSITIVITY_METHODS, SensitivityMethod.WEIGHT_MSE, NegativeLoss)
    model = TinyQwen3()
    strategy = make_strategy()
    with pytest.raises(SchemaValidationError, match="loss"):
        build_sensitivity_profile(model, build_decision_space(model, strategy), strategy)


def make_calibration_tokens(*, num_samples: int = 16) -> TokenDataset:
    return TokenDataset.create(
        purpose=TokenPurpose.CALIBRATION,
        dataset="mit-han-lab/pile-val-backup",
        split="validation",
        revision=None,
        tokenizer_id="tiny",
        tokenizer_fingerprint="sha256:test-tokenizer",
        sampling_seed=42,
        sequences=tuple(tuple(range(index, index + 512)) for index in range(num_samples)),
    )


def test_profile_passes_calibration_tokens_to_methods_that_require_them(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[TokenDataset | None] = []

    class CalibratedMethod(_UnitCountMethod):
        requires_calibration = True

        def score(self, unit: UnitView, scheme: str) -> UnitScore:
            seen.append(self.context.calibration_tokens)
            return super().score(unit, scheme)

    monkeypatch.setitem(SENSITIVITY_METHODS, SensitivityMethod.WEIGHT_MSE, CalibratedMethod)
    model = TinyQwen3()
    strategy = make_strategy()
    space = build_decision_space(model, strategy)

    with pytest.raises(SchemaValidationError, match="requires calibration tokens"):
        build_sensitivity_profile(model, space, strategy)
    with pytest.raises(PlanSelectionError, match="Calibration token manifest"):
        build_sensitivity_profile(model, space, strategy, make_calibration_tokens(num_samples=2))
    assert seen == []

    tokens = make_calibration_tokens()
    profile = build_sensitivity_profile(model, space, strategy, tokens)
    assert seen and all(item is tokens for item in seen)
    assert profile.artifact.input_fingerprints["calibration_token_hash"] == sha256_json(tokens.token_hash)


def test_weight_mse_profile_ignores_calibration_tokens() -> None:
    torch.manual_seed(11)
    model = TinyQwen3()
    strategy = make_strategy()
    space = build_decision_space(model, strategy)
    without_tokens = build_sensitivity_profile(model, space, strategy)
    with_tokens = build_sensitivity_profile(model, space, strategy, make_calibration_tokens())

    assert without_tokens.artifact.input_fingerprints["calibration_token_hash"] == sha256_json(None)
    assert with_tokens.artifact_id == without_tokens.artifact_id
