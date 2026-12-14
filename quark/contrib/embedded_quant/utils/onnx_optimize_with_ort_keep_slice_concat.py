# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""ShapeShifter pass ``onnx_optimize_with_ort_keep_slice_concat``, used by ``preprocess_model``.

It runs the ONNX Runtime basic graph optimizations as ``onnx_optimize_with_ort`` does, with
the ORT transformer ``SliceConcatToSpaceToDepthFusion`` disabled. ORT releases that have this
transformer (1.31.1, for example; 1.22.2 does not) replace the four stride-2 ``Slice`` nodes
and the ``Concat`` of a YOLO Focus layer with a ``SpaceToDepth`` and a ``Gather``. With it
disabled, the ``Slice`` and ``Concat`` nodes stay in the graph.

``register_pass`` registers the pass under the name of this file when the module is imported.
"""

from pathlib import Path

import onnx
from onnxruntime import GraphOptimizationLevel, InferenceSession, SessionOptions

from quark.onnx.utils.system_utils import create_tmp_dir
from quark.shapeshifter.pass_base import register_pass
from quark.shapeshifter.passes.onnx_optimize_with_ort import ONNXOptimizeWithORTPass


@register_pass
class ONNXOptimizeWithORTKeepSliceConcatPass(ONNXOptimizeWithORTPass):
    """``onnx_optimize_with_ort`` with ``SliceConcatToSpaceToDepthFusion`` disabled."""

    def _onnx_optimize_with_ort(self, model: onnx.ModelProto) -> onnx.ModelProto:
        """Return *model* after the ORT basic graph optimizations, without the Slice and Concat fusion.

        :param model: the model to optimize.
        :return: the optimized model.
        """
        temp_dir = create_tmp_dir(prefix="onnx_adapter.optimize_with_ort.")
        temp_path = Path(temp_dir.name).joinpath("opt_model.onnx")
        sess_option = SessionOptions()
        sess_option.optimized_model_filepath = temp_path.as_posix()
        sess_option.graph_optimization_level = GraphOptimizationLevel.ORT_ENABLE_BASIC
        # ORT ignores a disabled optimizer it does not have, so releases without it accept the name.
        _ = InferenceSession(
            model.SerializeToString(),
            sess_option,
            providers=["CPUExecutionProvider"],
            disabled_optimizers=["SliceConcatToSpaceToDepthFusion"],
        )
        return onnx.load(temp_path)
