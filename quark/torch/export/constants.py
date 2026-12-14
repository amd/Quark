#
# Copyright (C) 2024 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from typing import Literal

import torch

from quark.common.utils.import_utils import is_transformers_available, is_transformers_version_higher_or_equal
from quark.torch.quantization.config.type import Dtype

if is_transformers_available() and is_transformers_version_higher_or_equal("4.99"):
    from transformers.core_model_loading import WeightRenaming
else:
    WeightRenaming = None  # type: ignore

# Model types that keep module names on export, as on main: their checkpoint names are not written and
# import does not read them back, because ``import_model_from_safetensors`` cannot read them yet.
MODULE_NAME_EXPORT_MODEL_TYPES = frozenset(
    {"deepseek_v4", "minimax", "minimax_m2", "mistral_large4_text", "mixtral", "phimoe"}
)

AWQ_QUANT_DTYPES = [Dtype.int4, Dtype.uint4, Dtype.int8, Dtype.uint8]
AWQ_LOAD_MAP = {
    "scales": "weight_quantizer.scale",
    "qzeros": "weight_quantizer.zero_point",
    "qweight": "weight",
    "bias": "bias",
}
LOAD_MAP = {
    "weight_scale": "weight_quantizer.scale",
    "weight_zero_point": "weight_quantizer.zero_point",
    "bias_scale": "bias_quantizer.scale",
    "bias_zero_point": "bias_quantizer.zero_point",
    "input_scale": "input_quantizer.scale",
    "input_zero_point": "input_quantizer.zero_point",
    "output_scale": "output_quantizer.scale",
    "output_zero_point": "output_quantizer.zero_point",
}
LOAD_MAP_MULTI = {
    "weight_scale": "weight_quantizer.0.scale",
    "weight_zero_point": "weight_quantizer.0.zero_point",
    "bias_scale": "bias_quantizer.0.scale",
    "bias_zero_point": "bias_quantizer.0.zero_point",
    "input_scale": "input_quantizer.0.scale",
    "input_zero_point": "input_quantizer.0.zero_point",
    "output_scale": "output_quantizer.0.scale",
    "output_zero_point": "output_quantizer.0.zero_point",
    "weight_scale_2": "weight_quantizer.1.scale",
    "weight_zero_point_2": "weight_quantizer.1.zero_point",
    "bias_scale_2": "bias_quantizer.1.scale",
    "bias_zero_point_2": "bias_quantizer.1.zero_point",
    "input_scale_2": "input_quantizer.1.scale",
    "input_zero_point_2": "input_quantizer.1.zero_point",
    "output_scale_2": "output_quantizer.1.scale",
    "output_zero_point_2": "output_quantizer.1.zero_point",
}
REVERSE_AWQ_LOAD_MAP = {
    "weight": "qweight",
    "bias": "bias",
    "weight_quantizer.scale": "scales",
    "weight_quantizer.zero_point": "qzeros",
}
REVERSE_LOAD_MAP = {value: key for key, value in LOAD_MAP.items()}
FAKE_QUANTIZED_LOAD_MAP = {
    "weight": "weight",
    "weight_scale": "_weight_quantizer.scale",
    "weight_zero_point": "_weight_quantizer.zero_point",
    "bias": "bias",
    "bias_scale": "_bias_quantizer.scale",
    "bias_zero_point": "_bias_quantizer.zero_point",
    "input_scale": "_input_quantizer.scale",
    "input_zero_point": "_input_quantizer.zero_point",
    "output_scale": "_output_quantizer.scale",
    "output_zero_point": "_output_quantizer.zero_point",
}
SAVE_MAP = {
    "weight": "weight",
    "weight_scale": "weight_scale",
    "weight_zero_point": "weight_zero_point",
}

AWQ_SAVE_MAP = {
    "weight": "qweight",
    "weight_scale": "scales",
    "weight_zero_point": "qzeros",
}

MISMATCHING_PARAMETERS_NAMES = [
    r".*weight_quantizer\..*\.scale",
    r".*bias_quantizer\..*\.scale",
    r".*input_quantizer\..*\.scale",
    r".*output_quantizer\..*\.scale",
    r".*weight_quantizer\..*\.zero_point",
    r".*bias_quantizer\..*\.zero_point",
    r".*input_quantizer\..*\.zero_point",
    r".*output_quantizer\..*\.zero_point",
]

REVERSE_MISMATCHING_PARAMETERS_NAMES = [
    r".*weight_scale_\d+$",
    r".*bias_scale_\d+$",
    r".*input_scale_\d+$",
    r".*output_scale_\d+$",
    r".*weight_zero_point_\d+$",
    r".*bias_zero_point_\d+$",
    r".*input_zero_point_\d+$",
    r".*output_zero_point_\d+$",
]

ScaledMMFp8Format = Literal["e4m3fn", "e4m3fnuz"]


def _scaled_mm_supports_fp8_format(device: torch.device, dtype: torch.dtype) -> bool:
    """Probe one FP8 format with the smallest representative scaled GEMM."""
    try:
        with torch.inference_mode(), torch.cuda.device(device):
            scale = torch.ones(1, dtype=torch.float32, device=device)
            lhs = torch.ones((16, 16), dtype=torch.float32, device=device).to(dtype)
            rhs = torch.ones((16, 16), dtype=torch.float32, device=device).to(dtype).t()
            output = torch._scaled_mm(
                lhs,
                rhs,
                out_dtype=torch.float16,
                scale_a=scale,
                scale_b=scale,
            )
            if isinstance(output, tuple):
                output = output[0]
            torch.cuda.synchronize(device)
            return bool(torch.allclose(output, torch.full_like(output, 16.0)))
    except (NotImplementedError, RuntimeError, TypeError):
        return False


_SCALED_MM_FP8_FORMATS: dict[int, ScaledMMFp8Format | None] = {}


def _probe_scaled_mm_fp8_format(device_index: int) -> ScaledMMFp8Format | None:
    """Return the FP8 format supported by ``torch._scaled_mm`` on one HIP device."""
    if not torch.cuda.is_available() or torch.version.hip is None or not hasattr(torch, "_scaled_mm"):
        return None

    device = torch.device("cuda", device_index)
    formats: tuple[tuple[ScaledMMFp8Format, torch.dtype], ...] = (
        ("e4m3fn", torch.float8_e4m3fn),
        ("e4m3fnuz", torch.float8_e4m3fnuz),
    )
    for name, dtype in formats:
        if _scaled_mm_supports_fp8_format(device, dtype):
            return name
    return None


def get_scaled_mm_fp8_format(device: torch.device) -> ScaledMMFp8Format | None:
    """Detect and cache the usable HIP FP8 scaled-MM format for ``device``."""
    if device.type != "cuda":
        return None
    device_index = device.index if device.index is not None else torch.cuda.current_device()
    if device_index in _SCALED_MM_FP8_FORMATS:
        return _SCALED_MM_FP8_FORMATS[device_index]
    # Probing launches a data-dependent GEMM that cannot be traced; compiled graphs use the
    # generic path until an eager call has populated the cache.
    if torch.compiler.is_compiling():
        return None
    scaled_mm_format = _probe_scaled_mm_fp8_format(device_index)
    _SCALED_MM_FP8_FORMATS[device_index] = scaled_mm_format
    return scaled_mm_format


if is_transformers_available() and is_transformers_version_higher_or_equal("4.99"):
    # Single-level quantization mappings (e.g., weight_scale -> weight_quantizer.scale), i.e. non-sequential.
    QUARK_WEIGHT_CONVERSIONS = [
        WeightRenaming(source_patterns=key, target_patterns=value) for key, value in LOAD_MAP.items()
    ]

    # Sequential quantization mappings (e.g. weight_scale -> weight_quantizer.0.scale, weight_scale_2 -> weight_quantizer.1.scale)
    QUARK_WEIGHT_CONVERSIONS.extend(
        [WeightRenaming(source_patterns=key, target_patterns=value) for key, value in LOAD_MAP_MULTI.items()]
    )

    QUARK_AWQ_WEIGHT_CONVERSIONS = [
        WeightRenaming(source_patterns=key, target_patterns=value) for key, value in AWQ_LOAD_MAP.items()
    ]
else:
    QUARK_WEIGHT_CONVERSIONS = []
    QUARK_AWQ_WEIGHT_CONVERSIONS = []
