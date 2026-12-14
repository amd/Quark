#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from __future__ import annotations

import copy
from typing import cast

from quark.torch.quantization.config.config import QLayerConfig, QTensorConfig
from quark.torch.quantization.config.template import LLMTemplate

from .errors import SchemaValidationError
from .mixed_precision_strategy import HardwareTarget

_MI355_SCHEMES = ("native", "fp8", "ptpc_fp8", "mxfp4_fp8", "mxfp4", "mxfp8_e4m3")
# minimax_m3_vl: MoE whose routed experts are searched per layer (one vLLM FusedMoE per layer).
# qwen3_5: dense hybrid whose Gated DeltaNet projections are grouped as vLLM fuses them.
_SUPPORTED_MODEL_TYPES = ("qwen3", "llama", "minimax_m3_vl", "qwen3_5_moe", "qwen3_5")


def get_supported_schemes(target: HardwareTarget, model_type: str) -> tuple[str, ...]:
    """Return schemes supported by both the MVP target and Quark."""
    if target is not HardwareTarget.MI355:
        raise SchemaValidationError(f"Unsupported hardware target: {target}.")
    if model_type not in _SUPPORTED_MODEL_TYPES:
        supported = ", ".join(_SUPPORTED_MODEL_TYPES)
        raise SchemaValidationError(f"MVP only supports model types ({supported}), got {model_type!r}.")

    template = LLMTemplate.get(model_type)
    registered = set(template.get_supported_schemes())
    missing = sorted(set(_MI355_SCHEMES) - {"native"} - registered)
    if missing:
        raise SchemaValidationError(f"Quark does not provide the required MI355 schemes: {missing}.")
    return _MI355_SCHEMES


def validate_requested_schemes(target: HardwareTarget, schemes: tuple[str, ...]) -> None:
    """Reject schemes in ``decision_space.quantization_formats`` that the target does not support.

    :param HardwareTarget target: Hardware target of the strategy.
    :param tuple[str, ...] schemes: Schemes selected in ``decision_space.quantization_formats``.
    :raises SchemaValidationError: If the target or any scheme is unsupported.
    """
    if target is not HardwareTarget.MI355:
        raise SchemaValidationError(f"Unsupported hardware target: {target}.")
    unsupported = [scheme for scheme in schemes if scheme not in _MI355_SCHEMES]
    if unsupported:
        raise SchemaValidationError(
            f"Schemes {unsupported} are not supported on {target.value}; allowed: {', '.join(_MI355_SCHEMES)}."
        )


def get_scheme_config(model_type: str, scheme: str) -> QLayerConfig:
    """Resolve one MI355 scheme through Quark's template registry."""
    if scheme == "native":
        return QLayerConfig()
    if scheme not in _MI355_SCHEMES:
        raise SchemaValidationError(f"Unsupported MI355 scheme: {scheme!r}.")
    template = LLMTemplate.get(model_type)
    config = template.get_config(scheme, exclude_layers=[], shared_scale_groups=[])
    return cast(QLayerConfig, copy.deepcopy(config.global_quant_config))


def static_input_spec(config: QLayerConfig) -> QTensorConfig | None:
    """Return the input spec of ``config`` if it has a static (calibrated) input scale, else ``None``."""
    spec = config.input_tensors
    return spec if isinstance(spec, QTensorConfig) and not spec.is_dynamic else None


__all__ = ["get_scheme_config", "get_supported_schemes", "static_input_spec", "validate_requested_schemes"]
