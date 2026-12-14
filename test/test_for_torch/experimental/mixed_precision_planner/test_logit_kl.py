#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

import quark.experimental.torch.mixed_precision_planner.evaluators.hf as hf_evaluator
import quark.experimental.torch.mixed_precision_planner.kl_divergence as kl_divergence
from quark.common.utils.testing_utils import torch_device
from quark.experimental.torch.mixed_precision_planner import MixedPrecisionStrategy, SensitivityProfile
from quark.experimental.torch.mixed_precision_planner._serialization import sha256_json
from quark.experimental.torch.mixed_precision_planner.data import TokenDataset, TokenPurpose
from quark.experimental.torch.mixed_precision_planner.decision_space import DecisionSpace, build_decision_space
from quark.experimental.torch.mixed_precision_planner.errors import SchemaValidationError
from quark.experimental.torch.mixed_precision_planner.hardware_capability import get_scheme_config
from quark.experimental.torch.mixed_precision_planner.kl_divergence import position_kl
from quark.experimental.torch.mixed_precision_planner.search_algorithms.linear_programming import search_candidates
from quark.experimental.torch.mixed_precision_planner.sensitivity_methods import (
    SENSITIVITY_METHODS,
    LogitKlMethod,
    ProfileContext,
    UnitView,
)
from quark.experimental.torch.mixed_precision_planner.sensitivity_methods.output_fisher import (
    make_input_quantizer,
    quantize_input_for_profile,
)
from quark.experimental.torch.mixed_precision_planner.sensitivity_methods.weight_mse import (
    quantize_weight_for_profile,
)
from quark.experimental.torch.mixed_precision_planner.sensitivity_profile import (
    SensitivityRecord,
    build_sensitivity_profile,
)

# Quark's MXFP4 activation QDQ has no CPU path, so CPU runs profile the other schemes.
FORMATS = ("fp8", "ptpc_fp8", "mxfp4_fp8") + (() if torch_device.type == "cpu" else ("mxfp4",))


class TinyAttentionLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = nn.Linear(32, 32, bias=False)
        self.k_proj = nn.Linear(32, 32, bias=False)
        self.v_proj = nn.Linear(32, 32, bias=False)
        self.o_proj = nn.Linear(32, 32, bias=False)


class TinyCausalQwen3(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(model_type="qwen3")
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(16, 32)
        self.model.layers = nn.ModuleList([TinyAttentionLayer()])
        self.lm_head = nn.Linear(32, 16, bias=False)
        self.to(device=torch_device, dtype=torch.bfloat16)

    def forward(self, input_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        hidden = self.model.embed_tokens(input_ids)
        layer = self.model.layers[0]
        mixed = torch.tanh(layer.q_proj(hidden)) * layer.k_proj(hidden) + layer.v_proj(hidden)
        return {"logits": self.lm_head(hidden + layer.o_proj(mixed))}


def make_model() -> TinyCausalQwen3:
    torch.manual_seed(5)
    return TinyCausalQwen3()


def make_strategy(method: str = "logit_kl", backend: str = "no_fusion") -> MixedPrecisionStrategy:
    return MixedPrecisionStrategy.from_dict(
        {
            "schema_version": 2,
            "hardware": {"target": "mi355"},
            "deployment_backend": {"name": backend},
            "decision_space": {"exclude_patterns": [], "quantization_formats": list(FORMATS)},
            "sensitivity_profile": {"method": method},
            "calibration": {"dataset": "pileval", "num_samples": 2, "max_length": 8, "batch_size": 1},
            "search": {
                "granularity": "fine",
                "algorithm": "linear_programming",
                "budget": {"metric": "effective_bits", "value": 16.0, "scope": "quantizable"},
                "num_candidates": 2,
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


def make_calibration_tokens() -> TokenDataset:
    return TokenDataset.create(
        purpose=TokenPurpose.CALIBRATION,
        dataset="mit-han-lab/pile-val-backup",
        split="validation",
        revision=None,
        tokenizer_id="tiny",
        tokenizer_fingerprint="sha256:test-tokenizer",
        sampling_seed=42,
        sequences=(tuple(range(8)), tuple(range(8, 16))),
    )


def expected_mean_kl(
    model: TinyCausalQwen3, tokens: TokenDataset, quantized: dict[str, torch.Tensor], scheme: str
) -> float:
    """FP64 reference: mean over positions of KL(native || model with ``quantized`` weights and input QDQ).

    A static input scale is observed per member over every calibration sequence of the native model first.
    """
    modules = dict(model.named_modules())
    input_spec = get_scheme_config("qwen3", scheme).input_tensors
    static: dict[str, object] = {}
    if input_spec is not None and not input_spec.is_dynamic:
        handles = []
        for name in quantized:
            static[name] = make_input_quantizer(scheme, model_type="qwen3", device=torch_device)
            handles.append(
                modules[name].register_forward_hook(
                    lambda _module, args, _output, quantizer=static[name]: quantizer.observe(args[0])
                )
            )
        with torch.no_grad():
            for sequence in tokens.sequences:
                model(torch.tensor([sequence], device=torch_device))
        for handle in handles:
            handle.remove()
        for quantizer in static.values():
            quantizer.disable_observer()

    def input_qdq(name: str):
        def hook(_module: nn.Module, args: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
            if name in static:
                return (static[name](args[0]),)
            return (quantize_input_for_profile(args[0], scheme, model_type="qwen3"),)

        return hook

    total = 0.0
    count = 0
    with torch.no_grad():
        for sequence in tokens.sequences:
            input_ids = torch.tensor([sequence], device=torch_device)
            reference = model(input_ids)["logits"][0].double().log_softmax(-1)
            originals = {name: modules[name].weight.data for name in quantized}
            handles = [modules[name].register_forward_pre_hook(input_qdq(name)) for name in quantized]
            for name, weight in quantized.items():
                modules[name].weight.data = weight
            candidate = model(input_ids)["logits"][0].double().log_softmax(-1)
            for handle in handles:
                handle.remove()
            for name, weight in originals.items():
                modules[name].weight.data = weight
            total += float((reference.exp() * (reference - candidate)).sum())
            count += len(sequence)
    return total / count


def record(profile: SensitivityProfile, unit_id: str, scheme: str) -> SensitivityRecord:
    return next(item for item in profile.payload.records if (item.unit_id, item.scheme) == (unit_id, scheme))


def make_method(model: nn.Module, space: DecisionSpace) -> tuple[LogitKlMethod, dict[str, UnitView]]:
    linears = {name: module for name, module in model.named_modules() if isinstance(module, nn.Linear)}
    views = {
        unit.unit_id: UnitView(unit=unit, modules=tuple(linears[member] for member in unit.members))
        for unit in space.payload.decision_units
    }
    method = LogitKlMethod(
        ProfileContext(
            model=model,
            model_type=space.payload.model_type,
            total_quantizable_params=space.payload.total_quantizable_params,
            calibration_tokens=make_calibration_tokens(),
            units=tuple(views.values()),
        )
    )
    return method, views


def test_logit_kl_is_registered() -> None:
    assert SENSITIVITY_METHODS[make_strategy().sensitivity_profile.method] is LogitKlMethod
    assert LogitKlMethod.requires_calibration


@pytest.mark.parametrize("scheme", ["mxfp4_fp8", "ptpc_fp8"])
def test_logit_kl_profile_scores_one_quantized_unit(scheme: str) -> None:
    model = make_model()
    strategy = make_strategy()
    tokens = make_calibration_tokens()
    space = build_decision_space(model, strategy)
    profile = build_sensitivity_profile(model, space, strategy, tokens)

    assert profile.payload.method == "logit_kl"
    assert profile.payload.method_version == 1
    assert profile.artifact.input_fingerprints["calibration_token_hash"] == sha256_json(tokens.token_hash)
    for unit in space.payload.decision_units:
        native = record(profile, unit.unit_id, "native")
        assert native.loss == 0.0
        assert native.diagnostics == {"kl_sum": 0.0, "token_count": 16.0}

    weight = model.model.layers[0].q_proj.weight
    quantized = {
        "model.layers.0.q_proj": quantize_weight_for_profile(weight, scheme, model_type="qwen3").to(weight.dtype)
    }
    expected = expected_mean_kl(model, tokens, quantized, scheme)
    scored = record(profile, "model.layers.0.q_proj", scheme)
    assert expected > 0
    assert scored.loss == pytest.approx(expected, rel=1e-6)
    assert scored.diagnostics["kl_sum"] == pytest.approx(expected * 16, rel=1e-6)

    best = search_candidates(space, profile, strategy).payload.candidates[0]
    losses = {(item.unit_id, item.scheme): item.loss for item in profile.payload.records}
    assert best.predicted_loss == pytest.approx(
        sum(losses.get((entry.module_name, entry.scheme), 0.0) for entry in best.assignment)
    )


@pytest.mark.skipif(torch_device.type == "cpu", reason="Quark's MXFP4 activation QDQ needs a GPU.")
def test_logit_kl_tells_mxfp4_from_mxfp4_fp8() -> None:
    model = make_model()
    strategy = make_strategy()
    profile = build_sensitivity_profile(
        model, build_decision_space(model, strategy), strategy, make_calibration_tokens()
    )
    for unit_id in ("model.layers.0.q_proj", "model.layers.0.o_proj"):
        # Both schemes quantize the weights to MXFP4; MXFP4 inputs lose more than FP8 ones.
        assert record(profile, unit_id, "mxfp4").loss > record(profile, unit_id, "mxfp4_fp8").loss


def test_logit_kl_requires_calibration_tokens_and_units() -> None:
    model = make_model()
    strategy = make_strategy()
    space = build_decision_space(model, strategy)
    with pytest.raises(SchemaValidationError, match="requires calibration tokens"):
        build_sensitivity_profile(model, space, strategy)
    with pytest.raises(SchemaValidationError, match="requires calibration tokens"):
        LogitKlMethod(
            ProfileContext(
                model=model,
                model_type="qwen3",
                total_quantizable_params=space.payload.total_quantizable_params,
            )
        )
    with pytest.raises(SchemaValidationError, match="requires the Decision Units"):
        LogitKlMethod(
            ProfileContext(
                model=model,
                model_type="qwen3",
                total_quantizable_params=space.payload.total_quantizable_params,
                calibration_tokens=make_calibration_tokens(),
            )
        )


def test_logit_kl_quantizes_fused_units_with_shared_scales() -> None:
    model = make_model()
    strategy = make_strategy(backend="vllm")
    tokens = make_calibration_tokens()
    space = build_decision_space(model, strategy)
    profile = build_sensitivity_profile(model, space, strategy, tokens)

    layer = model.model.layers[0]
    members = ("q_proj", "k_proj", "v_proj")
    weights = [getattr(layer, member).weight for member in members]
    fused = quantize_weight_for_profile(torch.cat(weights, dim=0), "fp8", model_type="qwen3").to(weights[0].dtype)
    pieces = torch.split(fused, [weight.shape[0] for weight in weights], dim=0)
    expected = expected_mean_kl(
        model,
        tokens,
        {f"model.layers.0.{member}": piece for member, piece in zip(members, pieces, strict=True)},
        "fp8",
    )
    assert record(profile, "model.layers.0.qkv_proj", "fp8").loss == pytest.approx(expected, rel=1e-6)


def test_logit_kl_restores_the_model_after_scoring(monkeypatch: pytest.MonkeyPatch) -> None:
    model = make_model()
    strategy = make_strategy(backend="vllm")
    space = build_decision_space(model, strategy)
    method, views = make_method(model, space)
    state = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    storages = {name: tensor.data_ptr() for name, tensor in model.state_dict().items()}

    def assert_restored() -> None:
        for name, tensor in model.state_dict().items():
            assert tensor.data_ptr() == storages[name]
            torch.testing.assert_close(tensor, state[name], rtol=0, atol=0)
        assert all(not module._forward_hooks and not module._forward_pre_hooks for module in model.modules())

    assert_restored()
    for view in views.values():
        assert method.score(view, "mxfp4_fp8").loss > 0
        assert_restored()

    def failing_logits(*_args: object, **_kwargs: object) -> torch.Tensor:
        raise RuntimeError("forward failed")

    monkeypatch.setattr(hf_evaluator, "sequence_logits", failing_logits)
    with pytest.raises(RuntimeError, match="forward failed"):
        method.score(views["model.layers.0.qkv_proj"], "fp8")
    assert_restored()


def no_free_device_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kl_divergence.torch.cuda, "mem_get_info", lambda _device=None: (0, 1))


@pytest.mark.skipif(torch_device.type == "cpu", reason="Needs a device apart from host memory.")
def test_logit_kl_keeps_the_reference_on_the_device_when_it_fits(monkeypatch: pytest.MonkeyPatch) -> None:
    model = make_model()
    space = build_decision_space(model, make_strategy())
    method, views = make_method(model, space)
    assert all(reference.device.type == torch_device.type for reference in method._reference)
    on_device = {
        (unit_id, scheme): method.score(view, scheme).loss
        for unit_id, view in views.items()
        for scheme in view.unit.allowed_schemes
    }

    no_free_device_memory(monkeypatch)
    method, views = make_method(model, space)
    assert all(reference.device.type == "cpu" for reference in method._reference)
    on_host = {
        (unit_id, scheme): method.score(view, scheme).loss
        for unit_id, view in views.items()
        for scheme in view.unit.allowed_schemes
    }
    assert on_host == on_device


def test_logit_kl_rejects_a_reference_that_does_not_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    model = make_model()
    space = build_decision_space(model, make_strategy())
    # The reference is 16 tokens x 16 vocabulary entries x 2 bytes = 512 bytes.
    no_free_device_memory(monkeypatch)
    monkeypatch.setattr(kl_divergence.psutil, "virtual_memory", lambda: SimpleNamespace(available=512))
    with pytest.raises(SchemaValidationError, match="host memory"):
        make_method(model, space)
    assert all(not module._forward_hooks for module in model.modules())


def test_position_kl_masks_zero_probability_teacher_entries() -> None:
    teacher = torch.tensor([[0.0, 1.0, -float("inf")], [2.0, -float("inf"), 0.5]])
    student = torch.tensor([[0.2, 0.8, -float("inf")], [1.5, -float("inf"), 0.5]])
    kl = position_kl(teacher, student)

    assert torch.isfinite(kl).all()
    assert (kl > 0).all()
    assert float(position_kl(teacher, teacher).abs().max()) == 0.0
