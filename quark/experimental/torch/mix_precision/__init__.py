#
# Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Public API for hardware-aware mixed-precision auto-search."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

from .hardware import get_default_search_modes, get_hardware_info, get_supported_schemes

if TYPE_CHECKING:
    from .config import MixPrecisionConfig
    from .quantizer import MixPrecisionQuantizer

__all__ = [
    "MixPrecisionConfig",
    "MixPrecisionQuantizer",
    "get_hardware_info",
    "get_supported_schemes",
    "get_default_search_modes",
]


def __getattr__(name: str) -> Any:
    """Keep argument parsing independent of the quantization runtime."""
    modules = {"MixPrecisionConfig": ".config", "MixPrecisionQuantizer": ".quantizer"}
    if name not in modules:
        raise AttributeError(name)
    value = getattr(import_module(modules[name], __name__), name)
    globals()[name] = value
    return value
