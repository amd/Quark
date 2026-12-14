#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from quark.common.utils.testing_utils import torch_device
from quark.experimental.torch.mixed_precision_planner import MixedPrecisionStrategy
from quark.experimental.torch.mixed_precision_planner.data import TokenDataset, TokenPurpose
from quark.experimental.torch.mixed_precision_planner.decision_space import DecisionUnit, build_decision_space
from quark.experimental.torch.mixed_precision_planner.errors import SchemaValidationError, SensitivityProfileError
from quark.experimental.torch.mixed_precision_planner.hardware_capability import get_scheme_config
from quark.experimental.torch.mixed_precision_planner.mixed_precision_strategy import SensitivityMethod
from quark.experimental.torch.mixed_precision_planner.sensitivity_methods import (
    SENSITIVITY_METHODS,
    OutputFisherMethod,
    UnitView,
)
from quark.experimental.torch.mixed_precision_planner.sensitivity_methods.output_fisher import (
    InputQuantizers,
    _MemberWeights,
    input_qdq_is_batch_invariant,
    make_input_quantizer,
    quantize_input_for_profile,
)
from quark.experimental.torch.mixed_precision_planner.sensitivity_methods.weight_mse import (
    quantize_weight_for_profile,
)
from quark.experimental.torch.mixed_precision_planner.sensitivity_profile import build_sensitivity_profile

VOCAB = 600
WIDTH = 32
# Quark's MXFP4 activation QDQ has no CPU path, so CPU runs search the other schemes.
SCHEMES = ("native", "fp8", "ptpc_fp8", "mxfp4_fp8", "mxfp8_e4m3") + (() if torch_device.type == "cpu" else ("mxfp4",))


class TinyLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = nn.Linear(WIDTH, WIDTH, bias=False)
        self.k_proj = nn.Linear(WIDTH, WIDTH, bias=False)


class TinyCausalLM(nn.Module):
    """Embedding, two residual Linears and an LM head, with the HF ``logits`` output."""

    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(model_type="qwen3")
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(VOCAB, WIDTH)
        self.model.layers = nn.ModuleList([TinyLayer()])
        self.lm_head = nn.Linear(WIDTH, VOCAB, bias=False)
        self.to(device=torch_device, dtype=torch.bfloat16)

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens

    def forward(self, input_ids: torch.Tensor, **_kwargs: Any) -> SimpleNamespace:
        layer = self.model.layers[0]
        hidden = self.model.embed_tokens(input_ids)
        hidden = hidden + layer.q_proj(hidden)
        hidden = hidden + layer.k_proj(torch.tanh(hidden))
        return SimpleNamespace(logits=self.lm_head(hidden))


def make_strategy(
    *,
    schemes: tuple[str, ...] = SCHEMES[1:],
    batch_size: int = 1,
    num_samples: int = 2,
    budget_scope: str = "quantizable",
) -> MixedPrecisionStrategy:
    return MixedPrecisionStrategy.from_dict(
        {
            "schema_version": 2,
            "hardware": {"target": "mi355"},
            "deployment_backend": {"name": "no_fusion"},
            "decision_space": {"quantization_formats": list(schemes)},
            "sensitivity_profile": {"method": "output_fisher", "batch_size": batch_size},
            "calibration": {"dataset": "pileval", "num_samples": num_samples, "max_length": 64, "batch_size": 1},
            "search": {
                "granularity": "fine",
                "algorithm": "linear_programming",
                "budget": {"metric": "effective_bits", "value": 16.0, "scope": budget_scope},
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


def make_tokens(num_samples: int = 2) -> TokenDataset:
    generator = torch.Generator().manual_seed(3)
    sequences = tuple(tuple(torch.randint(0, VOCAB, (64,), generator=generator).tolist()) for _ in range(num_samples))
    return TokenDataset.create(
        purpose=TokenPurpose.CALIBRATION,
        dataset="mit-han-lab/pile-val-backup",
        split="validation",
        revision=None,
        tokenizer_id="tiny",
        tokenizer_fingerprint="sha256:test-tokenizer",
        sampling_seed=42,
        sequences=sequences,
    )


def make_model() -> TinyCausalLM:
    torch.manual_seed(5)
    return TinyCausalLM()


def reference_raw_score(model: TinyCausalLM, tokens: TokenDataset, module_name: str, scheme: str) -> float:
    """Score one Linear with plain autograd: retain its output gradient and replay it with ``scheme``.

    A static input scale is observed over every calibration sequence first.
    """
    module = model.get_submodule(module_name)
    captured: dict[str, torch.Tensor] = {}
    input_spec = get_scheme_config("qwen3", scheme).input_tensors
    static_quantizer = None
    if input_spec is not None and not input_spec.is_dynamic:
        static_quantizer = make_input_quantizer(scheme, model_type="qwen3", device=torch_device)
        observe = module.register_forward_hook(lambda _module, args, _output: static_quantizer.observe(args[0]))
        with torch.no_grad():
            for sequence in tokens.sequences:
                model(torch.tensor([sequence], device=torch_device))
        observe.remove()
        static_quantizer.disable_observer()

    def quantize_input(inputs: torch.Tensor) -> torch.Tensor:
        if static_quantizer is None:
            return quantize_input_for_profile(inputs, scheme, model_type="qwen3")
        return static_quantizer(inputs)

    def keep(_module: nn.Module, args: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        output.retain_grad()
        captured["inputs"], captured["output"] = args[0].detach(), output

    handle = module.register_forward_hook(keep)
    total = 0.0
    try:
        for sequence in tokens.sequences:
            input_ids = torch.tensor([sequence], device=torch_device)
            embeddings = model.get_input_embeddings()(input_ids).detach().requires_grad_(True)
            hidden = embeddings + model.model.layers[0].q_proj(embeddings)
            hidden = hidden + model.model.layers[0].k_proj(torch.tanh(hidden))
            logits = model.lm_head(hidden)
            F.cross_entropy(logits[0, :-1].float(), input_ids[0, 1:]).backward()
            output = captured["output"]
            assert output.grad is not None
            with torch.no_grad():
                replay = F.linear(
                    quantize_input(captured["inputs"]),
                    quantize_weight_for_profile(module.weight, scheme, model_type="qwen3"),
                )
                total += float((output.grad.float() * (replay.float() - output.detach().float())).square().sum())
            model.zero_grad(set_to_none=True)
    finally:
        handle.remove()
    return total / len(tokens.sequences)


def test_output_fisher_method_is_registered() -> None:
    assert SENSITIVITY_METHODS[SensitivityMethod.OUTPUT_FISHER] is OutputFisherMethod
    assert OutputFisherMethod.requires_calibration


def test_output_fisher_profile_matches_plain_autograd() -> None:
    model = make_model()
    strategy = make_strategy()
    tokens = make_tokens()
    profile = build_sensitivity_profile(model, build_decision_space(model, strategy), strategy, tokens)
    records = {(record.unit_id, record.scheme): record for record in profile.payload.records}

    assert profile.payload.method == "output_fisher"
    units = sorted({unit_id for unit_id, _ in records})
    assert units == ["model.layers.0.k_proj", "model.layers.0.q_proj"]
    for unit_id in units:
        assert records[(unit_id, "native")].loss == 0.0
        assert records[(unit_id, "native")].diagnostics == {"raw_score": 0.0}
        for scheme in SCHEMES[1:]:
            expected = reference_raw_score(make_model(), tokens, unit_id, scheme)
            assert expected > 0.0
            assert math.isclose(records[(unit_id, scheme)].diagnostics["raw_score"], expected, rel_tol=1e-3)
        # MXFP4 weights lose much more than FP8 ones.
        assert records[(unit_id, "mxfp4_fp8")].loss > records[(unit_id, "fp8")].loss
        assert records[(unit_id, "mxfp4_fp8")].loss > records[(unit_id, "mxfp8_e4m3")].loss

    # Losses are normalized by the sum of each unit's largest raw score.
    normalizer = sum(
        max(records[(unit_id, scheme)].diagnostics["raw_score"] for scheme in SCHEMES) for unit_id in units
    )
    for record in records.values():
        assert math.isclose(record.loss, record.diagnostics["raw_score"] / normalizer, rel_tol=1e-12)
    assert math.isclose(sum(max(records[(unit_id, scheme)].loss for scheme in SCHEMES) for unit_id in units), 1.0)


def test_output_fisher_profile_restores_model_state() -> None:
    model = make_model()
    model.train()
    model.lm_head.weight.requires_grad_(False)
    strategy = make_strategy()
    build_sensitivity_profile(model, build_decision_space(model, strategy), strategy, make_tokens())

    assert model.training
    assert not model.lm_head.weight.requires_grad
    assert model.model.layers[0].q_proj.weight.requires_grad
    assert all(parameter.grad is None for parameter in model.parameters())
    assert all(not module._forward_hooks for module in model.modules())


def test_output_fisher_profile_requires_calibration_tokens() -> None:
    model = make_model()
    strategy = make_strategy()
    with pytest.raises(SchemaValidationError, match="requires calibration tokens"):
        build_sensitivity_profile(model, build_decision_space(model, strategy), strategy)


def test_output_fisher_profile_rejects_non_finite_gradients() -> None:
    model = make_model()
    with torch.no_grad():
        model.lm_head.weight[0, 0] = float("inf")
    strategy = make_strategy()
    with pytest.raises(SensitivityProfileError, match="Non-finite output gradient"):
        build_sensitivity_profile(model, build_decision_space(model, strategy), strategy, make_tokens())


def test_static_input_scale_requires_a_calibrated_member() -> None:
    layer = make_model().model.layers[0]
    unit = DecisionUnit(
        unit_id="model.layers.0.q_proj",
        members=("model.layers.0.q_proj",),
        allowed_schemes=("native", "fp8"),
        fused=False,
    )
    view = UnitView(unit=unit, modules=(layer.q_proj,))
    inputs = torch.ones(4, WIDTH, dtype=torch.bfloat16, device=torch_device)
    with pytest.raises(SensitivityProfileError, match="none while calibrating"):
        InputQuantizers("qwen3")(view, 0, "fp8", inputs)


def test_static_input_scale_covers_all_calibration_sequences() -> None:
    """The FP8 input scale of a member comes from its largest input over all sequences, not per sequence."""
    model = make_model()
    strategy = make_strategy()
    tokens = make_tokens()
    profile = build_sensitivity_profile(model, build_decision_space(model, strategy), strategy, tokens)
    records = {(record.unit_id, record.scheme): record for record in profile.payload.records}
    per_sequence = 0.0
    for sequence in tokens.sequences:
        single = TokenDataset.create(
            purpose=TokenPurpose.CALIBRATION,
            dataset=tokens.dataset,
            split=tokens.split,
            revision=None,
            tokenizer_id=tokens.tokenizer_id,
            tokenizer_fingerprint=tokens.tokenizer_fingerprint,
            sampling_seed=42,
            sequences=(sequence,),
        )
        per_sequence += reference_raw_score(make_model(), single, "model.layers.0.q_proj", "fp8")
    per_sequence /= len(tokens.sequences)
    expected = reference_raw_score(make_model(), tokens, "model.layers.0.q_proj", "fp8")
    assert not math.isclose(per_sequence, expected, rel_tol=1e-3)
    assert math.isclose(records[("model.layers.0.q_proj", "fp8")].diagnostics["raw_score"], expected, rel_tol=1e-3)


def test_fused_unit_members_use_slices_of_the_fused_weight() -> None:
    model = make_model()
    layer = model.model.layers[0]
    # Shrink q_proj so the per-tensor FP8 scale it shares with k_proj differs from its own.
    with torch.no_grad():
        layer.q_proj.weight.mul_(1e-3)
    members = ("model.layers.0.k_proj", "model.layers.0.q_proj")
    fused_unit = DecisionUnit(
        unit_id="model.layers.0.qk_proj", members=members, allowed_schemes=("native", "fp8"), fused=True
    )
    separate_unit = DecisionUnit(
        unit_id="model.layers.0.qk_proj", members=members, allowed_schemes=("native", "fp8"), fused=False
    )
    fused = UnitView(unit=fused_unit, modules=(layer.k_proj, layer.q_proj))
    separate = UnitView(unit=separate_unit, modules=(layer.k_proj, layer.q_proj))
    weights = _MemberWeights("qwen3")

    fused_qdq = quantize_weight_for_profile(fused.fused_weight(), "fp8", model_type="qwen3")
    assert torch.equal(weights.get(fused, 0, "fp8"), fused_qdq[:WIDTH])
    assert torch.equal(weights.get(fused, 1, "fp8"), fused_qdq[WIDTH:])
    own_qdq = quantize_weight_for_profile(layer.q_proj.weight, "fp8", model_type="qwen3")
    assert torch.equal(weights.get(separate, 1, "fp8"), own_qdq)
    assert not torch.equal(fused_qdq[WIDTH:], own_qdq)


def test_mxfp4_input_qdq_rejects_cpu_tensors() -> None:
    with pytest.raises(SensitivityProfileError, match="needs a GPU"):
        quantize_input_for_profile(torch.zeros(4, WIDTH, dtype=torch.bfloat16), "mxfp4", model_type="qwen3")


def test_mxfp8_input_qdq_runs_on_cpu() -> None:
    inputs = torch.linspace(-1, 1, 4 * WIDTH, dtype=torch.bfloat16).reshape(4, WIDTH)
    quantized = quantize_input_for_profile(inputs, "mxfp8_e4m3", model_type="qwen3")
    assert quantized is not None and quantized.shape == inputs.shape
    assert not torch.equal(quantized, inputs)
    torch.testing.assert_close(quantized, inputs, rtol=0.07, atol=0.0)


def test_batched_profile_matches_one_sequence_per_pass() -> None:
    """Batching calibration sequences, including a short last batch, leaves every raw score unchanged."""
    schemes = tuple(scheme for scheme in SCHEMES[1:] if scheme != "ptpc_fp8")
    tokens = make_tokens(num_samples=3)
    raw: dict[int, dict[tuple[str, str], float]] = {}
    ids: dict[int, str] = {}
    for batch_size in (1, 2):
        model = make_model()
        strategy = make_strategy(schemes=schemes, batch_size=batch_size, num_samples=3)
        profile = build_sensitivity_profile(model, build_decision_space(model, strategy), strategy, tokens)
        raw[batch_size] = {
            (record.unit_id, record.scheme): record.diagnostics["raw_score"] for record in profile.payload.records
        }
        ids[batch_size] = profile.artifact_id
    assert raw[1].keys() == raw[2].keys()
    for key, value in raw[1].items():
        assert math.isclose(raw[2][key], value, rel_tol=1e-3), key
    # The batch size is a profile input.
    assert ids[1] != ids[2]


def test_batched_profile_rejects_batch_variant_input_qdq() -> None:
    assert input_qdq_is_batch_invariant("fp8", model_type="qwen3")
    assert input_qdq_is_batch_invariant("mxfp4", model_type="qwen3")
    assert input_qdq_is_batch_invariant("mxfp8_e4m3", model_type="qwen3")
    assert not input_qdq_is_batch_invariant("ptpc_fp8", model_type="qwen3")
    model = make_model()
    strategy = make_strategy(schemes=("fp8", "ptpc_fp8"), batch_size=2)
    with pytest.raises(SchemaValidationError, match=r"\['ptpc_fp8'\].*batch_size 1"):
        build_sensitivity_profile(model, build_decision_space(model, strategy), strategy, make_tokens())


@pytest.mark.parametrize("batch_size", [0, -1, True])
def test_sensitivity_batch_size_must_be_a_positive_integer(batch_size: Any) -> None:
    with pytest.raises(SchemaValidationError, match="batch_size"):
        make_strategy(batch_size=batch_size)


BLOCK = (1, 16)


def _dequantize_blocks(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    if scale.dtype == torch.uint8:
        # Raw UE8M0 exponent bytes, as HF keeps the scales of MXFP8 checkpoints (MiniMax-M3).
        scale = torch.ldexp(torch.ones_like(scale, dtype=torch.float32), scale.to(torch.int32) - 127)
    return weight.float() * scale.repeat_interleave(BLOCK[0], 0).repeat_interleave(BLOCK[1], 1)


@torch.library.custom_op("mpp_output_fisher_test::fp8_block_linear", mutates_args=())
def _fp8_block_linear(inputs: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """A pre-quantized GEMM with FP8 activation QDQ and, like HF's Triton FP8 kernels, no autograd formula."""
    quantized_inputs = inputs.to(torch.float8_e4m3fn).to(inputs.dtype)
    return F.linear(quantized_inputs, _dequantize_blocks(weight, scale).to(inputs.dtype))


@_fp8_block_linear.register_fake
def _(inputs: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return inputs.new_empty(*inputs.shape[:-1], weight.shape[0])


def _fp8_weight_and_scale(ue8m0_bytes: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(11)
    reference = torch.randn(WIDTH, WIDTH, generator=generator) * 0.2
    scale = reference.abs().reshape(WIDTH // BLOCK[0], BLOCK[0], WIDTH // BLOCK[1], BLOCK[1]).amax(dim=(1, 3)) / 448
    exponent = torch.ceil(torch.log2(scale))
    if ue8m0_bytes:
        scale = torch.exp2(exponent)
    weight = (reference / scale.repeat_interleave(BLOCK[0], 0).repeat_interleave(BLOCK[1], 1)).to(torch.float8_e4m3fn)
    stored = (exponent + 127).to(torch.uint8) if ue8m0_bytes else scale
    return weight.to(torch_device), stored.to(torch_device)


class FP8Linear(nn.Linear):
    """Stands in for transformers' ``FP8Linear``, which Quark recognizes by class name."""

    def __init__(self, ue8m0_bytes: bool = False) -> None:
        super().__init__(WIDTH, WIDTH, bias=False, device="meta")
        weight, scale = _fp8_weight_and_scale(ue8m0_bytes)
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.weight_scale_inv = nn.Parameter(scale, requires_grad=False)
        self.block_size = BLOCK

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return _fp8_block_linear(inputs, self.weight, self.weight_scale_inv)


class StraightThroughFP8(nn.Module):
    """The reference: the same forward as ``FP8Linear``, with ``dL/dx = dL/dy @ dequant(W)`` in backward."""

    def __init__(self, ue8m0_bytes: bool = False) -> None:
        super().__init__()
        weight, scale = _fp8_weight_and_scale(ue8m0_bytes)
        self.register_buffer("weight", weight)
        self.register_buffer("scale", scale)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        dequantized = F.linear(inputs, _dequantize_blocks(self.weight, self.scale).to(inputs.dtype))
        return dequantized + (_fp8_block_linear(inputs, self.weight, self.scale) - dequantized).detach()


class TinyCausalLMWithFP8(TinyCausalLM):
    """``TinyCausalLM`` with a pre-quantized Linear between both scored Linears and the loss."""

    def __init__(self, fp8: nn.Module) -> None:
        super().__init__()
        self.model.layers[0].o_proj = fp8

    def forward(self, input_ids: torch.Tensor, **_kwargs: Any) -> SimpleNamespace:
        layer = self.model.layers[0]
        hidden = self.model.embed_tokens(input_ids)
        hidden = hidden + layer.q_proj(hidden)
        hidden = hidden + layer.k_proj(torch.tanh(hidden))
        hidden = hidden + layer.o_proj(hidden)
        return SimpleNamespace(logits=self.lm_head(hidden))


def make_fp8_model(fp8: nn.Module) -> TinyCausalLMWithFP8:
    torch.manual_seed(5)
    return TinyCausalLMWithFP8(fp8)


@pytest.mark.parametrize("ue8m0_bytes", [False, True], ids=["fp32_scales", "ue8m0_byte_scales"])
def test_output_fisher_backpropagates_through_prequantized_linears(ue8m0_bytes: bool) -> None:
    """A pre-quantized Linear keeps its forward and passes the dequantized-weight input gradient."""
    strategy = make_strategy(budget_scope="searchable")
    tokens = make_tokens()
    inputs = torch.randn(2, 4, WIDTH, device=torch_device, dtype=torch.bfloat16, requires_grad=True)
    with pytest.raises(RuntimeError, match="no autograd formula"):
        FP8Linear(ue8m0_bytes)(inputs).sum().backward()

    model = make_fp8_model(FP8Linear(ue8m0_bytes))
    space = build_decision_space(model, strategy)
    statuses = {module.name: module.status.value for module in space.payload.modules}
    assert statuses["model.layers.0.o_proj"] == "prequantized"
    profile = build_sensitivity_profile(model, space, strategy, tokens)
    reference_model = make_fp8_model(StraightThroughFP8(ue8m0_bytes))
    reference = build_sensitivity_profile(
        reference_model, build_decision_space(reference_model, strategy), strategy, tokens
    )
    expected = {
        (record.unit_id, record.scheme): record.diagnostics["raw_score"] for record in reference.payload.records
    }
    assert {(record.unit_id, record.scheme) for record in profile.payload.records} == set(expected)
    for record in profile.payload.records:
        assert math.isclose(
            record.diagnostics["raw_score"], expected[(record.unit_id, record.scheme)], rel_tol=1e-3, abs_tol=1e-30
        ), (record.unit_id, record.scheme)
    assert expected[("model.layers.0.q_proj", "fp8")] > 0.0


def test_prequantized_forward_is_restored_after_profiling() -> None:
    model = make_fp8_model(FP8Linear())
    fp8 = model.model.layers[0].o_proj
    strategy = make_strategy(budget_scope="searchable")
    build_sensitivity_profile(model, build_decision_space(model, strategy), strategy, make_tokens())
    assert "forward" not in fp8.__dict__

    # An instance-level forward (accelerate's device hooks install one) runs while scoring and is restored.
    calls = 0
    class_forward = fp8.forward

    def instance_forward(inputs: torch.Tensor) -> torch.Tensor:
        nonlocal calls
        calls += 1
        return class_forward(inputs)

    fp8.forward = instance_forward  # type: ignore[method-assign]
    build_sensitivity_profile(model, build_decision_space(model, strategy), strategy, make_tokens())
    assert calls > 0
    assert fp8.__dict__["forward"] is instance_forward


def test_output_fisher_rejects_a_prequantized_linear_called_with_extra_arguments() -> None:
    """The raw kernel has no autograd formula: scoring must fail, not cut the gradient of every upstream unit."""

    class AcceptsExtraArguments(FP8Linear):
        def forward(self, inputs: torch.Tensor, *_args: Any, **_kwargs: Any) -> torch.Tensor:
            return super().forward(inputs)

    class CallsWithKwarg(TinyCausalLMWithFP8):
        def forward(self, input_ids: torch.Tensor, **_kwargs: Any) -> SimpleNamespace:
            layer = self.model.layers[0]
            hidden = self.model.embed_tokens(input_ids)
            hidden = hidden + layer.q_proj(hidden)
            hidden = hidden + layer.o_proj(hidden, residual=None)
            return SimpleNamespace(logits=self.lm_head(hidden))

    torch.manual_seed(5)
    # Quark recognizes ``FP8Linear`` by class name.
    model = CallsWithKwarg(type("FP8Linear", (AcceptsExtraArguments,), {})())
    strategy = make_strategy(budget_scope="searchable")
    space = build_decision_space(model, strategy)
    with pytest.raises(SensitivityProfileError, match=r"'model.layers.0.o_proj'.*extra arguments"):
        build_sensitivity_profile(model, space, strategy, make_tokens())
    assert "forward" not in model.model.layers[0].o_proj.__dict__


def test_output_fisher_rejects_unsupported_prequantized_modules() -> None:
    class FP8Experts(nn.Module):
        pass

    model = make_model()
    strategy = make_strategy()
    space = build_decision_space(model, strategy)
    model.model.layers[0].experts = FP8Experts()
    with pytest.raises(SensitivityProfileError, match=r"pre-quantized modules \['model.layers.0.experts'\]"):
        build_sensitivity_profile(model, space, strategy, make_tokens())


def test_output_fisher_rejects_a_dequantization_that_does_not_reproduce_the_forward() -> None:
    """A weight scale the inverse quantizer misreads (here off by 2**17) is caught before any backward."""

    class MisreadScaleLinear(FP8Linear):
        _is_fp8_block_quantized_linear = True

        def __init__(self) -> None:
            super().__init__()
            self.kernel_scale = self.weight_scale_inv.detach().clone()
            self.weight_scale_inv = nn.Parameter(self.kernel_scale * 2**17, requires_grad=False)

        def forward(self, inputs: torch.Tensor) -> torch.Tensor:
            return _fp8_block_linear(inputs, self.weight, self.kernel_scale)

    model = make_fp8_model(MisreadScaleLinear())
    strategy = make_strategy(budget_scope="searchable")
    with pytest.raises(SensitivityProfileError, match=r"'model.layers.0.o_proj' does not reproduce its forward"):
        build_sensitivity_profile(model, build_decision_space(model, strategy), strategy, make_tokens())
    assert "forward" not in model.model.layers[0].o_proj.__dict__
