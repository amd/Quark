# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Graph preprocessing of a float model before the QConfig is generated.

Quark's ONNX quantization pipeline has two phases:

1. **Preprocessing** (this module): graph transforms that simplify, fold, fuse and rename
   nodes. After preprocessing, node names are stable and the QConfig can reference them.

2. **Quantization** (``generate_qconfig`` + ``quantize_static``): the QConfig sets
   ``SkipPreprocess=True`` so that Quark does not preprocess again, and its extra options
   contain only quantization-step settings (see ``get_common_extra_options``).

The preprocessing options come from ``quark/onnx/preprocess/preproc.py``. This module
reimplements them as ShapeShifter passes, listed in ``PREPROCESSING_PASSES``.

Some built-in preprocessing options are not used here and are listed separately in
``UNUSED_PREPROCESSING_OPTIONS`` with the reason each is skipped.
"""

from pathlib import Path
from typing import cast

import onnx

from quark.shapeshifter import shapeshifter
from quark.shapeshifter.run_config import RunConfig

# Registers the onnx_optimize_with_ort_keep_slice_concat pass.
from . import onnx_optimize_with_ort_keep_slice_concat  # noqa: F401

# ---------------------------------------------------------------------------
# Preprocessing passes that preprocess_model runs, in Quark's application order
# ---------------------------------------------------------------------------
# Each entry is (ShapeShifter pass name, config key, config value).
#
# Quark applies some passes before the pre-quantization algorithms (CLE, SmoothQuant, ...)
# and some after. Since no contrib type uses CLE or SmoothQuant, the distinction has no
# effect here, but the order is preserved for documentation.

_BEFORE_ALGO_PASSES: list[tuple[str, str, bool]] = [
    # onnxslim with default options (SimplifyModelOptions unset).
    ("onnx_simplify", "simplify", True),
    ("onnx_remove_input_init", "remove_input_init", True),
    # onnx_optimize_with_ort without SliceConcatToSpaceToDepthFusion, so that the Slice and
    # Concat nodes of a YOLO Focus layer stay in the graph.
    ("onnx_optimize_with_ort_keep_slice_concat", "optimize_with_ort", True),
    ("onnx_fuse_instance_norm", "fuse_instance_norm", True),
    ("onnx_fuse_l2_norm", "fuse_l2_norm", True),
    ("onnx_fuse_layer_norm", "fuse_layer_norm", True),
    ("onnx_fuse_gelu", "fuse_gelu", True),
    ("onnx_fold_batch_norm", "fold_batch_norm", True),
    ("onnx_fold_batch_norm_after_concat", "fold_batch_norm_after_concat", True),
]

_AFTER_ALGO_PASSES: list[tuple[str, str, bool]] = [
    ("onnx_convert_split_to_slice", "convert_split_to_slice", True),
    ("onnx_convert_bn_to_conv", "convert_bn_to_conv", True),
]


# ---------------------------------------------------------------------------
# Built-in preprocessing options not used here (and why)
# ---------------------------------------------------------------------------
# These are the Quark extra_options keys read by apply_pre_optimization_before_algo and
# apply_pre_optimization_after_algo that this module does not run. They must not appear
# in get_common_extra_options either, because SkipPreprocess=True disables both functions.

UNUSED_PREPROCESSING_OPTIONS: dict[str, str] = {
    "ConvertOpsetVersion": "Not set by any contrib builder.",
    "ConvertFP16ToFP32": "Not set by any contrib builder.",
    "ConvertNCHWToNHWC": "Not set by any contrib builder.",
    "CopySharedInit": "Not set by any contrib builder.",
    "CopyBiasInit": "Only runs for ORT-calibrated integer types; VINT8/MX6/BF16 use PowerOfTwoMethod.",
    "FixShapes": "Not set by any contrib builder.",
    "ConvertReduceMeanToGlobalAvgPool": "Always False in contrib builders.",
    "SplitLargeKernelPool": "Always False in contrib builders.",
    # The following are done by a ShapeShifter pass in preprocess_model:
    "SimplifyModel": "Replaced by onnx_simplify pass.",
    "RemoveInputInit": "Replaced by onnx_remove_input_init pass.",
    "OptimizeModel": "Replaced by onnx_optimize_with_ort_keep_slice_concat pass.",
    "FuseInstanceNorm": "Replaced by onnx_fuse_instance_norm pass.",
    "FuseL2Norm": "Replaced by onnx_fuse_l2_norm pass.",
    "FuseLayerNorm": "Replaced by onnx_fuse_layer_norm pass.",
    "FuseGelu": "Replaced by onnx_fuse_gelu pass.",
    "FoldBatchNorm": "Replaced by onnx_fold_batch_norm + onnx_fold_batch_norm_after_concat passes.",
    "ConvertSplitToSlice": "Replaced by onnx_convert_split_to_slice pass.",
    "ConvertBNToConv": "Replaced by onnx_convert_bn_to_conv pass.",
}

# Quark preprocessing option names that generate_qconfig must filter out of extra_options.
EXCLUDED_PREPROCESSING_OPTIONS: frozenset[str] = frozenset(UNUSED_PREPROCESSING_OPTIONS)


# ---------------------------------------------------------------------------
# Pass list builder
# ---------------------------------------------------------------------------


def _preprocessing_passes() -> dict[str, dict[str, bool]]:
    """Build the ordered dict of ShapeShifter passes to run."""
    passes: dict[str, dict[str, bool]] = {}
    for pass_name, config_key, config_value in _BEFORE_ALGO_PASSES:
        passes[pass_name] = {config_key: config_value}
    for pass_name, config_key, config_value in _AFTER_ALGO_PASSES:
        passes[pass_name] = {config_key: config_value}
    return passes


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def preprocess_model(model: onnx.ModelProto | str | Path) -> onnx.ModelProto:
    """Return *model* with Quark's graph preprocessing applied, ready for ``generate_qconfig``.

    Running it before ``generate_qconfig`` lets the QConfig name the nodes that are
    quantized; the generated QConfig then skips Quark's own preprocessing
    (``SkipPreprocess=True``).

    :param model: the float model, or its path. A ``ModelProto`` is not modified.
    :return: the preprocessed model.
    """
    if isinstance(model, onnx.ModelProto):
        model_copy = onnx.ModelProto()
        model_copy.CopyFrom(model)
    else:
        model_copy = onnx.load(str(model))
    run_config = RunConfig(passes=_preprocessing_passes())
    return cast(onnx.ModelProto, shapeshifter(run_config, model=model_copy))
