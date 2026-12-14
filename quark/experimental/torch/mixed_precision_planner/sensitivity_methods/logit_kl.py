#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from torch import nn

from ..errors import SchemaValidationError
from ..kl_divergence import check_host_cache_fits, device_cache_fits, position_kl
from ..mixed_precision_strategy import SensitivityMethod
from .base import ProfileContext, SensitivityMethodImpl, UnitScore, UnitView
from .output_fisher import InputQuantizers
from .weight_mse import quantize_weight_for_profile


class LogitKlMethod(SensitivityMethodImpl):
    """Mean per-token ``KL(native || quantized)`` of the logits when only this unit is quantized.

    The unit's weights and inputs get the scheme's QDQ, and every other module stays native, so the score is
    the end-to-end effect of quantizing one unit on the calibration tokens. ``__init__`` runs the native model
    once per calibration sequence and keeps its logits (``num_tokens * vocab_size * element_size`` bytes) on the
    device that produced them when they fit in half of its free memory, else in host memory, which moves them
    back to the device in every ``score()`` and makes it several times slower. In the same pass it observes the
    static input scales (``fp8``, ``mxfp4_fp8``) of every member over all calibration tokens, as
    ``output_fisher`` does. Every quantized ``score()`` then runs one forward per
    sequence, so profiling costs ``num_sequences * (1 + sum over units of the quantized schemes)`` forwards.
    """

    name = SensitivityMethod.LOGIT_KL
    version = 1
    requires_calibration = True

    def __init__(self, context: ProfileContext) -> None:
        super().__init__(context)
        if context.calibration_tokens is None:
            raise SchemaValidationError("Logit-KL profiling requires calibration tokens.")
        if not context.units:
            raise SchemaValidationError("Logit-KL profiling requires the Decision Units.")
        self._sequences = context.calibration_tokens.sequences
        self._token_count = sum(len(sequence) for sequence in self._sequences)
        self._device = next(context.model.parameters()).device
        self._input_quantizers = InputQuantizers(context.model_type)
        handles: list[torch.utils.hooks.RemovableHandle] = []
        if any(
            self._input_quantizers.is_static(scheme) for unit in context.units for scheme in unit.unit.allowed_schemes
        ):
            handles = [
                module.register_forward_hook(
                    lambda _module, args, _output, unit=unit, index=index: self._input_quantizers.observe(
                        unit, index, args[0].detach()
                    )
                )
                for unit in context.units
                for index, module in enumerate(unit.modules)
            ]
        self._reference: list[torch.Tensor] = []
        cache_device = torch.device("cpu")
        try:
            for sequence in self._sequences:
                logits = self._logits(sequence)
                if not self._reference:
                    required_bytes = self._token_count * logits.shape[1] * logits.element_size()
                    if device_cache_fits(required_bytes, logits.device):
                        cache_device = logits.device
                    else:
                        check_host_cache_fits(
                            required_bytes,
                            what="The logit-KL reference",
                            remedy="lower calibration.num_samples or calibration.max_length",
                            error=SchemaValidationError,
                        )
                self._reference.append(logits.to(cache_device))
                del logits
        finally:
            for handle in handles:
                handle.remove()
        self._input_quantizers.freeze()

    def score(self, unit: UnitView, scheme: str) -> UnitScore:
        if scheme == "native":
            return UnitScore(loss=0.0, diagnostics={"kl_sum": 0.0, "token_count": float(self._token_count)})
        originals = tuple(module.weight.data for module in unit.modules)
        quantized = self._quantize(unit, scheme)
        handles: list[torch.utils.hooks.RemovableHandle] = []
        kl_sum = 0.0
        try:
            for index, (module, weight) in enumerate(zip(unit.modules, quantized, strict=True)):
                module.weight.data = weight
                handles.append(module.register_forward_pre_hook(self._input_qdq(unit, index, scheme)))
            for sequence, reference in zip(self._sequences, self._reference, strict=True):
                logits = self._logits(sequence)
                kl_sum += float(position_kl(reference, logits).sum())
                del logits
        finally:
            for handle in handles:
                handle.remove()
            for module, weight in zip(unit.modules, originals, strict=True):
                module.weight.data = weight
            del quantized
        if not torch.isfinite(torch.tensor(kl_sum)):
            raise SchemaValidationError(f"Logit-KL of {unit.unit.unit_id!r} with {scheme!r} is non-finite.")
        # FP64 rounding can leave an identical distribution a few ulps below zero.
        kl_sum = max(kl_sum, 0.0)
        return UnitScore(
            loss=kl_sum / self._token_count,
            diagnostics={"kl_sum": kl_sum, "token_count": float(self._token_count)},
        )

    def _input_qdq(self, unit: UnitView, index: int, scheme: str) -> Callable[[nn.Module, tuple[Any, ...]], Any]:
        def hook(_module: nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...]:
            return (self._input_quantizers(unit, index, scheme, args[0]), *args[1:])

        return hook

    def _quantize(self, unit: UnitView, scheme: str) -> tuple[torch.Tensor, ...]:
        """QDQ the member weights; a fused unit is quantized as one tensor with shared scales, then split back."""
        model_type = self.context.model_type
        if unit.unit.fused:
            dtype = unit.modules[0].weight.dtype
            fused = quantize_weight_for_profile(unit.fused_weight(), scheme, model_type=model_type).to(dtype)
            return tuple(torch.split(fused, [module.weight.shape[0] for module in unit.modules], dim=0))
        return tuple(
            quantize_weight_for_profile(module.weight, scheme, model_type=model_type).to(module.weight.dtype)
            for module in unit.modules
        )

    def _logits(self, sequence: tuple[int, ...]) -> torch.Tensor:
        # evaluators.base imports candidates, which imports this package through sensitivity_profile.
        from ..evaluators.hf import sequence_logits

        logits = sequence_logits(self.context.model, sequence, self._device)
        if logits.ndim != 2 or logits.shape[0] != len(sequence):
            raise SchemaValidationError(
                f"Model returned logits of shape {tuple(logits.shape)} for a {len(sequence)}-token sequence."
            )
        return logits


__all__ = ["LogitKlMethod"]
