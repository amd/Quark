#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Output-Fisher sensitivity: the Fisher-weighted output perturbation caused by quantizing one unit.

For a Linear with output ``y``, quantizing it with a scheme changes the output by ``dy = y_q - y``. A second
order Taylor expansion of the next-token loss in ``y``, with the diagonal of the empirical Fisher ``g g^T``
(``g = dL/dy``) standing in for the Hessian, estimates the loss change as ``sum((g * dy) ** 2)``. ``y_q`` applies
the scheme's weight and input QDQ. The Fisher is taken over the layer outputs, not over the weights as in FIT
or SqueezeLLM.

Every unit is scored with all other units unquantized, so the scores add up across units the way search
assumes. One forward and one backward pass per calibration sequence score every ``(unit, scheme)`` pair:
a forward hook keeps each member's input, and a hook on its output gradient replays the member with each
candidate scheme and accumulates the score. Only the inputs are kept, never one output difference per
scheme. ``sensitivity_profile.batch_size`` sequences share one pass, which amortizes the weight QDQ of every
member; scores do not depend on it, because the loss is the sum of the per-sequence mean losses.

Pre-quantized Linears of the model (for example HF ``FP8Linear``) run kernels without an autograd formula. While
scoring they keep their own forward, so the loss is the model's as loaded, and backward passes
``dL/dx = dL/dy @ dequant(W)`` through them (frozen weight; their dynamic activation QDQ is straight-through).
"""

from __future__ import annotations

import contextlib
import math
import time
from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from quark.common.utils.log import ScreenLogger
from quark.torch.quantization.config.config import QTensorConfig
from quark.torch.quantization.config.type import Dtype, QSchemeType
from quark.torch.quantization.inverse_quantizer import (
    InverseWeightQuantizer,
    create_inverse_quantizer,
    is_fp8_block_quantized_linear,
    is_prequantized_linear,
)
from quark.torch.quantization.observer.observer import PerTensorMinMaxObserver
from quark.torch.quantization.tensor_quantize import FakeQuantizeBase

from ..errors import SchemaValidationError, SensitivityProfileError
from ..hardware_capability import get_scheme_config
from ..mixed_precision_strategy import SensitivityMethod
from .base import ProfileContext, SensitivityMethodImpl, UnitScore, UnitView
from .weight_mse import quantize_weight_for_profile


def make_input_quantizer(scheme: str, *, model_type: str, device: torch.device) -> FakeQuantizeBase | None:
    """Build the scheme's input-activation quantizer, or return ``None`` when the scheme keeps inputs unquantized."""
    if scheme == "native":
        return None
    input_spec = get_scheme_config(model_type, scheme).input_tensors
    if input_spec is None:
        return None
    if not isinstance(input_spec, QTensorConfig):
        raise SchemaValidationError(f"MVP scheme {scheme!r} must have at most one input QTensorConfig.")
    if input_spec.dtype is Dtype.fp4 and device.type == "cpu":
        # Quark's dynamic MX activation QDQ crashes the process on CPU tensors; fail before calling it.
        raise SensitivityProfileError(f"Profiling {scheme!r} with its input QDQ needs a GPU: the QDQ has no CPU path.")
    return FakeQuantizeBase.get_fake_quantize(input_spec, device=device)


def quantize_input_for_profile(inputs: torch.Tensor, scheme: str, *, model_type: str) -> torch.Tensor:
    """Apply the scheme's input-activation QDQ with a scale taken from ``inputs`` alone.

    This is exact for dynamic schemes; static schemes are calibrated by ``InputQuantizers`` instead.
    """
    quantizer = make_input_quantizer(scheme, model_type=model_type, device=inputs.device)
    if quantizer is None:
        return inputs
    return _apply(quantizer, inputs, scheme)


def input_qdq_is_batch_invariant(scheme: str, *, model_type: str) -> bool:
    """Whether the scheme's input QDQ of one token is unchanged when other sequences share its batch.

    True for unquantized inputs, static per-tensor min-max scales (observed over all calibration tokens either
    way) and dynamic groups within one token's last dimension (MX). False otherwise, e.g. ``ptpc_fp8``, whose
    dynamic per-channel scale spans every token of the input tensor.
    """
    if scheme == "native":
        return True
    spec = get_scheme_config(model_type, scheme).input_tensors
    if spec is None:
        return True
    if not isinstance(spec, QTensorConfig):
        return False
    if not spec.is_dynamic:
        return spec.qscheme is QSchemeType.per_tensor and spec.observer_cls is PerTensorMinMaxObserver
    return spec.qscheme is QSchemeType.per_group and spec.ch_axis == -1


def _apply(quantizer: FakeQuantizeBase, inputs: torch.Tensor, scheme: str) -> torch.Tensor:
    quantized = quantizer(inputs.contiguous())
    if not isinstance(quantized, torch.Tensor):
        raise SchemaValidationError(f"Quark input QDQ for {scheme!r} did not return a tensor.")
    return quantized


logger = ScreenLogger(__name__)

# HF modules that hold pre-quantized weights but are not one Linear, so ``_PrequantizedInputGrad`` does not apply.
_UNSUPPORTED_PREQUANTIZED_MODULES = frozenset({"FP8Experts", "FP8GroupedLinear"})


class _PrequantizedInputGrad(torch.autograd.Function):
    """Run a pre-quantized Linear's own forward; return ``dL/dx = dL/dy @ dequant(W)`` in backward.

    The forward output is bit-identical to the module's. The weight is frozen, so only the input gradient is
    returned, and the dynamic activation QDQ inside the kernel is treated as the identity.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        inputs: torch.Tensor,
        forward: Callable[[torch.Tensor], torch.Tensor],
        weight: Callable[[], torch.Tensor],
    ) -> torch.Tensor:
        ctx.weight = weight
        ctx.input_device, ctx.input_dtype = inputs.device, inputs.dtype
        with torch.no_grad():
            return forward(inputs)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None, None]:  # type: ignore[override]
        # Dequantized per call and freed right after: at most one layer's floating-point weight is alive.
        weight = ctx.weight().to(device=grad_output.device, dtype=grad_output.dtype)
        grad_input = grad_output @ weight
        return grad_input.to(device=ctx.input_device, dtype=ctx.input_dtype), None, None


def _needs_input_grad_wrapper(module: nn.Module) -> bool:
    if not is_prequantized_linear(module):
        return False
    # HF ``FP8Linear`` falls back to ``F.linear`` when its weight is not FP8.
    weight = getattr(module, "weight", None)
    return not (is_fp8_block_quantized_linear(module) and weight is not None and weight.element_size() > 1)


def _on_device(tensor: torch.Tensor) -> contextlib.AbstractContextManager[Any]:
    """Make ``tensor``'s GPU current: Triton kernels launch on the current device, which in a model spread over
    several GPUs in one process is not necessarily the one holding the layer."""
    return torch.cuda.device(tensor.device) if tensor.is_cuda else contextlib.nullcontext()


def _dequantized_weight(module: nn.Module, inverse: InverseWeightQuantizer) -> torch.Tensor:
    packed = getattr(module, "weight_packed", None)
    weight = packed if packed is not None else module.weight
    with _on_device(weight):
        return inverse.dequantize(weight)


# Largest relative error between a pre-quantized Linear's own forward and ``F.linear`` with its dequantized weight.
# The gap comes from the kernel's activation QDQ (a few percent for FP8); a misread weight scale is off by orders
# of magnitude.
_DEQUANTIZATION_TOLERANCE = 0.2


def _check_dequantized_weight(
    name: str,
    module: nn.Module,
    forward: Callable[[torch.Tensor], torch.Tensor],
    weight: torch.Tensor,
    dtype: torch.dtype,
) -> None:
    """Reject a dequantized weight that does not reproduce the module's own forward on a random input."""
    generator = torch.Generator().manual_seed(0)
    inputs = torch.randn(1, 8, weight.shape[1], generator=generator).to(device=weight.device, dtype=dtype)
    with torch.no_grad(), _on_device(weight):
        expected = forward(inputs).float()
        actual = F.linear(inputs, weight.to(dtype), getattr(module, "bias", None)).float()
    error = float((actual - expected.to(actual.device)).norm() / expected.norm())
    if not math.isfinite(error) or error > _DEQUANTIZATION_TOLERANCE:
        raise SensitivityProfileError(
            f"The dequantized weight of the pre-quantized Linear {name!r} does not reproduce its forward "
            f"(relative error {error:.3g} > {_DEQUANTIZATION_TOLERANCE}); its input gradient would be wrong."
        )


def _make_prequantized_linears_differentiable(model: nn.Module, dtype: torch.dtype) -> Callable[[], None]:
    """Route every pre-quantized Linear through ``_PrequantizedInputGrad``; return the function that undoes it.

    Each dequantized weight is first checked against the module's own forward on a random ``dtype`` input.

    The module's current ``forward`` is wrapped, not its class's, so instance overrides such as accelerate's
    device hooks keep running.
    """
    unsupported = sorted(
        name for name, module in model.named_modules() if type(module).__name__ in _UNSUPPORTED_PREQUANTIZED_MODULES
    )
    if unsupported:
        raise SensitivityProfileError(
            f"output_fisher profiling cannot backpropagate through the pre-quantized modules {unsupported[:3]} "
            f"({len(unsupported)} in total)."
        )
    restore: list[Callable[[], None]] = []

    def undo() -> None:
        for step in reversed(restore):
            step()
        restore.clear()

    try:
        for name, module in model.named_modules():
            if not _needs_input_grad_wrapper(module):
                continue
            inverse = create_inverse_quantizer(module)
            original = module.forward
            _check_dequantized_weight(name, module, original, _dequantized_weight(module, inverse), dtype)
            had_instance_forward = "forward" in module.__dict__

            def forward(
                inputs: torch.Tensor,
                *args: Any,
                _original: Callable[..., torch.Tensor] = original,
                _module: nn.Module = module,
                _inverse: InverseWeightQuantizer = inverse,
                _name: str = name,
                **kwargs: Any,
            ) -> torch.Tensor:
                if not torch.is_grad_enabled() or not inputs.requires_grad:
                    return _original(inputs, *args, **kwargs)
                if args or kwargs:
                    # The raw kernel output has no grad_fn: every unit upstream would silently score zero.
                    raise SensitivityProfileError(
                        f"output_fisher profiling cannot backpropagate through the pre-quantized Linear {_name!r}: "
                        f"it was called with extra arguments (args={len(args)}, kwargs={sorted(kwargs)})."
                    )
                result = _PrequantizedInputGrad.apply(inputs, _original, lambda: _dequantized_weight(_module, _inverse))
                assert isinstance(result, torch.Tensor)
                return result

            module.forward = forward  # type: ignore[method-assign]
            if had_instance_forward:
                restore.append(lambda module=module, original=original: setattr(module, "forward", original))
            else:
                restore.append(lambda module=module: module.__dict__.pop("forward", None))
    except BaseException:
        undo()
        raise
    if restore:
        logger.info(
            f"output_fisher profiling: {len(restore)} pre-quantized Linear(s) keep their forward and pass input gradients "
            "through their dequantized weights."
        )
    return undo


class InputQuantizers:
    """Input QDQ of every unit member.

    A static scheme (``fp8``, ``mxfp4_fp8``) keeps one quantizer per member whose scale is observed over all
    calibration tokens before scoring, as Quark calibration does. Taking the scale from one sequence instead
    underestimates the error, most of all for MoE experts that see few tokens per sequence. Dynamic schemes
    take their scale from each input.
    """

    def __init__(self, model_type: str) -> None:
        self._model_type = model_type
        self._is_static: dict[str, bool] = {}
        self._static: dict[tuple[str, int, str], FakeQuantizeBase] = {}

    def is_static(self, scheme: str) -> bool:
        if scheme not in self._is_static:
            spec = None if scheme == "native" else get_scheme_config(self._model_type, scheme).input_tensors
            self._is_static[scheme] = isinstance(spec, QTensorConfig) and not spec.is_dynamic
        return self._is_static[scheme]

    def observe(self, unit: UnitView, member_index: int, inputs: torch.Tensor) -> None:
        for scheme in unit.unit.allowed_schemes:
            if self.is_static(scheme):
                self._static_quantizer(unit, member_index, scheme, inputs.device).observe(inputs)

    def freeze(self) -> None:
        for quantizer in self._static.values():
            quantizer.disable_observer()

    def __call__(self, unit: UnitView, member_index: int, scheme: str, inputs: torch.Tensor) -> torch.Tensor:
        if not self.is_static(scheme):
            return quantize_input_for_profile(inputs, scheme, model_type=self._model_type)
        key = (unit.unit.unit_id, member_index, scheme)
        if key not in self._static:
            # Both passes run the same sequences, so only a routing change between them gets here.
            name = unit.unit.members[member_index]
            raise SensitivityProfileError(
                f"{name!r} received tokens while scoring but none while calibrating its {scheme!r} input scale."
            )
        return _apply(self._static[key], inputs, scheme)

    def _static_quantizer(
        self, unit: UnitView, member_index: int, scheme: str, device: torch.device
    ) -> FakeQuantizeBase:
        key = (unit.unit.unit_id, member_index, scheme)
        if key not in self._static:
            quantizer = make_input_quantizer(scheme, model_type=self._model_type, device=device)
            assert quantizer is not None
            self._static[key] = quantizer
        return self._static[key]


class _MemberWeights:
    """Quantized weight of one unit member, sliced from the fused weight for fused units.

    Backward reaches the members of one unit back to back, so only the most recent fused unit is cached;
    this keeps at most one quantized copy of a fused weight per scheme.
    """

    def __init__(self, model_type: str) -> None:
        self._model_type = model_type
        self._fused_unit_id: str | None = None
        self._fused: dict[str, torch.Tensor] = {}

    def get(self, unit: UnitView, member_index: int, scheme: str) -> torch.Tensor:
        if not unit.unit.fused:
            return quantize_weight_for_profile(unit.modules[member_index].weight, scheme, model_type=self._model_type)
        if self._fused_unit_id != unit.unit.unit_id:
            self._fused_unit_id = unit.unit.unit_id
            self._fused = {}
        if scheme not in self._fused:
            self._fused[scheme] = quantize_weight_for_profile(unit.fused_weight(), scheme, model_type=self._model_type)
        start = sum(module.weight.shape[0] for module in unit.modules[:member_index])
        rows = unit.modules[member_index].weight.shape[0]
        return self._fused[scheme][start : start + rows]


class OutputFisherMethod(SensitivityMethodImpl):
    """Fisher-weighted output perturbation ``sum((dL/dy * (y_q - y)) ** 2)`` over the calibration tokens.

    Raw scores are divided by the sum, over units, of each unit's largest raw score, so losses fall in
    ``[0, 1]`` whatever the model's gradient scale; search only compares sums, so the constant does not
    change its result. ``diagnostics["raw_score"]`` keeps the undivided value, averaged per sequence.
    """

    name = SensitivityMethod.OUTPUT_FISHER
    version = 2
    requires_calibration = True

    def __init__(self, context: ProfileContext) -> None:
        super().__init__(context)
        if context.calibration_tokens is None:
            raise SchemaValidationError("The output_fisher sensitivity method requires calibration tokens.")
        if not context.units:
            raise SchemaValidationError("The output_fisher sensitivity method requires the Decision Units.")
        if context.batch_size > 1:
            schemes = {scheme for unit in context.units for scheme in unit.unit.allowed_schemes}
            variant = sorted(
                scheme for scheme in schemes if not input_qdq_is_batch_invariant(scheme, model_type=context.model_type)
            )
            if variant:
                raise SchemaValidationError(
                    f"The input QDQ of {variant} depends on the other sequences of a batch, so output_fisher "
                    "profiling needs sensitivity_profile.batch_size 1 for them."
                )
        raw = _collect_raw_scores(context, context.calibration_tokens.sequences)
        normalizer = sum(
            max(raw[(unit.unit.unit_id, scheme)] for scheme in unit.unit.allowed_schemes) for unit in context.units
        )
        if normalizer <= 0.0:
            raise SensitivityProfileError("output_fisher scores are all zero; the calibration data gave no signal.")
        self._raw = raw
        self._normalizer = normalizer

    def score(self, unit: UnitView, scheme: str) -> UnitScore:
        raw = self._raw[(unit.unit.unit_id, scheme)]
        return UnitScore(loss=raw / self._normalizer, diagnostics={"raw_score": raw})


def _activation_dtype(embeddings: nn.Module) -> torch.dtype:
    weight = getattr(embeddings, "weight", None)
    if isinstance(weight, torch.Tensor) and weight.is_floating_point() and weight.element_size() > 1:
        return weight.dtype
    return torch.bfloat16


def _collect_raw_scores(
    context: ProfileContext, sequences: tuple[tuple[int, ...], ...]
) -> dict[tuple[str, str], float]:
    """Run every calibration sequence forward and backward and accumulate the score of each pair."""
    model = context.model
    batches = [sequences[start : start + context.batch_size] for start in range(0, len(sequences), context.batch_size)]
    member_weights = _MemberWeights(context.model_type)
    input_quantizers = InputQuantizers(context.model_type)
    totals: dict[tuple[str, str], torch.Tensor] = {}

    def accumulate(
        unit: UnitView, member_index: int, inputs: torch.Tensor, output: torch.Tensor, grad: torch.Tensor
    ) -> None:
        if not torch.isfinite(grad).all():
            name = unit.unit.members[member_index]
            raise SensitivityProfileError(
                f"Non-finite output gradient at {name!r}; output_fisher scores are unreliable."
            )
        module = unit.modules[member_index]
        grad = grad.float()
        for scheme in unit.unit.allowed_schemes:
            if scheme == "native":
                continue
            replay = F.linear(
                input_quantizers(unit, member_index, scheme, inputs),
                member_weights.get(unit, member_index, scheme),
                module.bias,
            )
            contribution = (grad * (replay.float() - output.float())).square().sum()
            key = (unit.unit.unit_id, scheme)
            totals[key] = contribution if key not in totals else totals[key] + contribution.to(totals[key].device)

    def make_hook(unit: UnitView, member_index: int) -> Callable[..., None]:
        def hook(_module: nn.Module, args: tuple[Any, ...], output: torch.Tensor) -> None:
            # Gradient checkpointing reruns forward under no_grad first; only the graph-building call scores.
            if not torch.is_grad_enabled() or not output.requires_grad:
                return
            inputs = args[0].detach()
            reference = output.detach()

            def on_grad(grad: torch.Tensor) -> None:
                with torch.no_grad():
                    accumulate(unit, member_index, inputs, reference, grad)

            output.register_hook(on_grad)

        return hook

    embeddings = model.get_input_embeddings()
    device = embeddings.weight.device
    requires_grad = {name: parameter.requires_grad for name, parameter in model.named_parameters()}
    was_training = model.training
    handles: list[torch.utils.hooks.RemovableHandle] = []
    restore_prequantized: Callable[[], None] | None = None
    try:
        restore_prequantized = _make_prequantized_linears_differentiable(model, _activation_dtype(embeddings))
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        model.eval()
        if any(input_quantizers.is_static(scheme) for unit in context.units for scheme in unit.unit.allowed_schemes):
            # Calibrate static input scales over every calibration token before any scoring.
            handles = [
                module.register_forward_hook(
                    lambda _module, args, _output, unit=unit, index=index: input_quantizers.observe(
                        unit, index, args[0].detach()
                    )
                )
                for unit in context.units
                for index, module in enumerate(unit.modules)
            ]
            logger.info(f"output_fisher profiling: calibrating static input scales over {len(batches)} batches.")
            with torch.no_grad():
                for batch in batches:
                    model(input_ids=torch.tensor(batch, dtype=torch.long, device=device), use_cache=False)
            for handle in handles:
                handle.remove()
            input_quantizers.freeze()
        handles = [
            module.register_forward_hook(make_hook(unit, index))
            for unit in context.units
            for index, module in enumerate(unit.modules)
        ]
        # Parameters stay frozen; making the embedding output a graph leaf lets gradients reach every layer.
        handles.append(embeddings.register_forward_hook(lambda _module, _args, output: output.requires_grad_(True)))
        start = time.monotonic()
        for index, batch in enumerate(batches, start=1):
            batch_start = time.monotonic()
            input_ids = torch.tensor(batch, dtype=torch.long, device=device)
            with torch.enable_grad():
                logits = model(input_ids=input_ids, use_cache=False).logits
                # Sequences share one length, so the batch mean times the batch size is the sum of the
                # per-sequence mean losses: each sequence gets the gradient it gets when run alone.
                loss = F.cross_entropy(
                    logits[:, :-1].flatten(0, 1).float(), input_ids[:, 1:].flatten().to(logits.device)
                ) * len(batch)
                loss.backward()
            del logits, loss
            elapsed = time.monotonic() - start
            logger.info(
                f"output_fisher profiling: scored batch {index}/{len(batches)} ({len(batch)} sequences) in "
                f"{time.monotonic() - batch_start:.1f} s; elapsed {elapsed / 60:.1f} min, "
                f"remaining ~{elapsed / index * (len(batches) - index) / 60:.1f} min."
            )
    finally:
        for handle in handles:
            handle.remove()
        if restore_prequantized is not None:
            restore_prequantized()
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(requires_grad[name])
        model.train(was_training)

    raw: dict[tuple[str, str], float] = {}
    for unit in context.units:
        for scheme in unit.unit.allowed_schemes:
            total = totals.get((unit.unit.unit_id, scheme))
            # Members that saw no tokens (unrouted experts) and native contribute nothing.
            value = 0.0 if total is None else float(total) / len(sequences)
            if not math.isfinite(value):
                raise SensitivityProfileError(f"output_fisher score for {unit.unit.unit_id!r}/{scheme} is not finite.")
            raw[(unit.unit.unit_id, scheme)] = value
    return raw


__all__ = [
    "InputQuantizers",
    "OutputFisherMethod",
    "input_qdq_is_batch_invariant",
    "make_input_quantizer",
    "quantize_input_for_profile",
]
