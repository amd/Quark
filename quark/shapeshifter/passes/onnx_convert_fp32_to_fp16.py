#
# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from onnx import ModelProto
from onnxruntime.transformers import float16

from quark.common.utils.log import ScreenLogger
from quark.shapeshifter.pass_base import ONNXPass, register_pass
from quark.shapeshifter.pass_config import PassConfigParam

logger = ScreenLogger(__name__)


@register_pass
class ONNXConvertFP32ToFP16Pass(ONNXPass):
    """
    Pass to convert ONNX models from FP32 to FP16 for tensors and nodes.

    This is the inverse of ``onnx_convert_fp16_to_fp32``. It wraps the same two steps the
    ``quark.onnx.tools.convert_fp32_to_fp16`` command-line tool performs: ONNX Runtime's
    ``convert_float_to_float16`` followed by Quark's ``repair_float16_model``, which works
    around the converter emitting one ``Cast`` per consumer for always-float operator inputs
    (``Resize`` scales, ``NonMaxSuppression`` thresholds, ...).

    Unlike the tool, this pass does not simplify the result or write it to disk; use the
    ``onnx_simplify`` pass for the former, and the Shapeshifter engine handles the latter.
    """

    def _default_config(self) -> dict[str, PassConfigParam]:
        """
        Define the default configuration for this pass.

        Returns:
            dict[str, PassConfigParam]: Dictionary containing configuration parameters.
        """
        config = {
            "convert_fp32_to_fp16": PassConfigParam(
                type_=bool,
                default_value=True,
                required=True,
                description="Whether to convert the input model from FP32 to FP16.",
            ),
            "keep_io_types": PassConfigParam(
                type_=bool,
                default_value=False,
                required=False,
                description=(
                    "Whether to keep the graph inputs and outputs in FP32. When False (the default) "
                    "the graph I/O is converted to FP16 as well; when True the I/O stays FP32 and "
                    "Cast nodes are inserted at the model boundary."
                ),
            ),
            "disable_shape_infer": PassConfigParam(
                type_=bool,
                default_value=False,
                required=False,
                description=(
                    "Whether to skip the shape inference the converter runs before conversion. "
                    "Leave False unless shape inference fails on the model."
                ),
            ),
        }
        config.update(self.config)
        return config

    def _onnx_convert_fp32_to_fp16(
        self, model: ModelProto, keep_io_types: bool = False, disable_shape_infer: bool = False
    ) -> ModelProto:
        """
        Convert an ONNX model from FP32 to FP16.

        Args:
            model (ModelProto): The ONNX model to convert.
            keep_io_types (bool): Keep the graph inputs and outputs in FP32.
            disable_shape_infer (bool): Skip the converter's shape inference step.

        Returns:
            ModelProto: The converted FP16 model.
        """
        # Imported here rather than at module scope: the tool module pulls in onnxslim, which this
        # pass does not need, and deferring it keeps the quark.onnx <-> quark.shapeshifter coupling
        # out of import time (same pattern as onnx_cross_layer_equalization).
        from quark.onnx.tools.convert_fp32_to_fp16 import repair_float16_model

        model_fp16 = float16.convert_float_to_float16(
            model, keep_io_types=keep_io_types, disable_shape_infer=disable_shape_infer
        )
        return repair_float16_model(model_fp16)

    def _run_for_config(self, model: ModelProto, config: dict[str, PassConfigParam]) -> ModelProto:
        """
        Execute the FP32 to FP16 conversion pass based on the provided configuration.

        Args:
            model (ModelProto): ONNX model to convert.
            config (dict[str, PassConfigParam]): Configuration parameters.

        Returns:
            ModelProto: Converted ONNX model.
        """
        if "convert_fp32_to_fp16" in config and config["convert_fp32_to_fp16"]:
            converted_model = self._onnx_convert_fp32_to_fp16(
                model,
                keep_io_types=config.get("keep_io_types", False),
                disable_shape_infer=config.get("disable_shape_infer", False),
            )
        else:
            logger.warning(
                "Please ensure that the onnx_convert_fp32_to_fp16 pass contains the convert_fp32_to_fp16 parameter and it is True."
            )
            converted_model = model
        return converted_model
