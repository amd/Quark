#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Hardware support and search defaults, independent of the quantization runtime."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Literal

QuantMode = Literal["native", "fp8", "ptpc_fp8", "mxfp4", "mxfp4_fp8", "mxfp6_e2m3"]

_FP8_SCHEMES: tuple[QuantMode, ...] = ("native", "fp8", "ptpc_fp8")
ALL_QUANT_MODES: list[QuantMode] = [*_FP8_SCHEMES, "mxfp4", "mxfp4_fp8", "mxfp6_e2m3"]
# Defaults are deliberate: adding support must not silently expand a search.
_DEFAULT_SEARCH_MODES: tuple[QuantMode, ...] = (*_FP8_SCHEMES, "mxfp4", "mxfp4_fp8")


@dataclass(frozen=True)
class HardwareInfo:
    """Quantization compatibility and existing search inputs for GPU models."""

    quantization_target: str
    gpu_models: tuple[str, ...]
    supported_schemes: tuple[QuantMode, ...]
    roofline_gpu_type: str
    anchor_mode: QuantMode
    other_layer_mode: QuantMode = "native"
    default_search_modes: tuple[QuantMode, ...] = _DEFAULT_SEARCH_MODES


_HARDWARE_INFO = (
    HardwareInfo(
        quantization_target="mi300",
        gpu_models=("mi300x",),
        supported_schemes=_FP8_SCHEMES,
        roofline_gpu_type="mi300x",
        anchor_mode="ptpc_fp8",
        default_search_modes=_FP8_SCHEMES,
    ),
    HardwareInfo(
        quantization_target="mi325",
        gpu_models=("mi325x",),
        supported_schemes=_FP8_SCHEMES,
        roofline_gpu_type="mi325x",
        anchor_mode="ptpc_fp8",
        default_search_modes=_FP8_SCHEMES,
    ),
    HardwareInfo(
        quantization_target="mi355",
        # MI350X reuses these quantization and performance policies. This is
        # existing compatibility behavior, not verified performance equivalence.
        gpu_models=("mi350x", "mi355x"),
        supported_schemes=tuple(ALL_QUANT_MODES),
        roofline_gpu_type="mi355x",
        anchor_mode="mxfp4",
        other_layer_mode="ptpc_fp8",
        default_search_modes=("native", "ptpc_fp8", "mxfp4"),
    ),
)


def get_hardware_info(hardware: str | Enum) -> HardwareInfo:
    """Resolve a GPU model or legacy quantization target without renaming the GPU.

    :param hardware: GPU model, target string, or existing HardwareTarget enum.
    :return: Immutable support and existing search policy metadata.
    :raises ValueError: If the hardware name is unknown.
    """
    name = str(getattr(hardware, "value", hardware)).lower()
    for info in _HARDWARE_INFO:
        if name == info.quantization_target or name in info.gpu_models:
            return info
    raise ValueError(f"Unknown hardware {hardware!r}")


def get_supported_schemes(hardware: str | Enum | None) -> list[QuantMode]:
    """Return all supported schemes, including explicitly selectable MXFP6.

    :param hardware: GPU model or quantization target; None means all schemes.
    :return: An independent list of supported modes.
    """
    return list(ALL_QUANT_MODES if hardware is None else get_hardware_info(hardware).supported_schemes)


def get_default_search_modes(hardware: str | Enum | None = None) -> list[QuantMode]:
    """Return the ordered default search subset, excluding MXFP6.

    :param hardware: GPU model or quantization target; None selects generic defaults.
    :return: An independent list of default modes supported by the hardware.
    """
    modes = _DEFAULT_SEARCH_MODES if hardware is None else get_hardware_info(hardware).default_search_modes
    return list(modes)
