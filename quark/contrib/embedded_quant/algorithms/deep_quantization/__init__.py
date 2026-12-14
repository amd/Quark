# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Deep quantization algorithms for the embedded_quant contrib."""

from typing import TYPE_CHECKING, Any

from .deep_quantization_algo_config import DeepQuantizationAlgoConfig

if TYPE_CHECKING:
    from .deep_q_model_quantizer import DeepQModelQuantizer

__all__ = ["DeepQuantizationAlgoConfig", "DeepQModelQuantizer"]


def __getattr__(name: str) -> Any:
    # DeepQModelQuantizer needs pyvaisw: import it on first use, so the config can be
    # built without pyvaisw installed.
    if name == "DeepQModelQuantizer":
        from .deep_q_model_quantizer import DeepQModelQuantizer

        return DeepQModelQuantizer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
