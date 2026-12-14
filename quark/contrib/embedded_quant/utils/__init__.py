# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Utility functions and shared helpers."""

from typing import TYPE_CHECKING, Any

from .generate_qconfig import generate_qconfig, get_bfp_attributes, get_common_extra_options
from .last_conv_selection import LastConvSelection, walk_last_convs
from .preprocess import preprocess_model

if TYPE_CHECKING:
    from .equivalence import (
        check_iriz_equivalence,
        check_iriz_graph_equivalence,
        run_iriz_path_inference,
        validate_paths,
    )
from .pyvaisw_api import (
    TargetPyVaiswApiVersion,
    build_deep_quantization_cfg,
    iriz_to_onnx,
    onnx_iriz_equivalence,
    onnx_to_iriz,
    parse_input_infos,
    run_deep_quantization,
    run_iriz_graph,
    set_verbose,
)

__all__ = [
    "run_iriz_path_inference",
    "check_iriz_equivalence",
    "check_iriz_graph_equivalence",
    "get_bfp_attributes",
    "get_common_extra_options",
    "generate_qconfig",
    "LastConvSelection",
    "preprocess_model",
    "validate_paths",
    "walk_last_convs",
    "TargetPyVaiswApiVersion",
    "parse_input_infos",
    "onnx_to_iriz",
    "iriz_to_onnx",
    "run_iriz_graph",
    "onnx_iriz_equivalence",
    "set_verbose",
    "build_deep_quantization_cfg",
    "run_deep_quantization",
]

_EQUIVALENCE_NAMES = {
    "check_iriz_equivalence",
    "check_iriz_graph_equivalence",
    "run_iriz_path_inference",
    "validate_paths",
}


def __getattr__(name: str) -> Any:
    # The equivalence module needs pyvaisw: import it on first use, so the rest of this
    # package works without pyvaisw installed.
    if name in _EQUIVALENCE_NAMES:
        from . import equivalence

        return getattr(equivalence, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
