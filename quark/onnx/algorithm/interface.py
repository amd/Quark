#
# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""How the ONNX pipeline runs its algorithms, and the function-style entry point to fast finetuning.

:py:func:`apply_algorithms` is what ``quantize_static`` runs each pass of requested algorithms
through. :py:func:`apply_FastFinetune` runs fast finetuning outside ``quantize_static``, on a model
that is already quantized.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import onnx
from onnxruntime.quantization.calibrate import CalibrationDataReader

from quark.common.algorithm import ALGORITHM_REGISTRY, AlgorithmStage, Backend
from quark.common.config import BaseAlgoConfig
from quark.common.utils.log import ScreenLogger, log_errors
from quark.onnx.quantization.config.algorithm import AdaRoundConfig, FastFinetuneConfig
from quark.onnx.quantization.config.legacy_arguments import config_from_legacy_options
from quark.onnx.quantization.pipeline_model import OnnxPipelineModel

from .finetuning.fast_finetune import fast_finetune
from .model_io import checked_model

if TYPE_CHECKING:
    from quark.onnx.calibration import CachedDataReader

logger = ScreenLogger(__name__)


@log_errors
def apply_algorithms(
    pipeline_model: OnnxPipelineModel, algo_configs: list[BaseAlgoConfig], data_reader: CachedDataReader
) -> None:
    """Apply each registered algorithm to ``pipeline_model`` in turn."""
    for config in algo_configs:
        algorithm = ALGORITHM_REGISTRY.get(Backend.ONNX, config.name)
        target = "float" if algorithm.stage is AlgorithmStage.PRE_QUANT else "quant"
        logger.info(f"Start applying {config.name} algorithm on the {target} model...")
        start_time = time.perf_counter()
        pipeline_model.model = checked_model(algorithm(pipeline_model, config, data_reader).apply(), config.name)
        total_time = time.perf_counter() - start_time
        logger.info(f"The {config.name} algorithm has been applied. It took {total_time:.1f}s to complete.")
        data_reader.reset_iter()


def apply_FastFinetune(
    float_model: str | Path | onnx.ModelProto,
    quant_model: str | Path | onnx.ModelProto,
    data_reader: CalibrationDataReader,
    use_external_data_format: bool = False,
    extra_options: dict[str, Any] = {},
    config: FastFinetuneConfig | None = None,
) -> onnx.ModelProto:
    """
    This function applies two widely used PTQ algorithms, AdaRound and AdaQuant.

    The AdaRound is referenced from the following paper:
    "Markus Nagel et al., Up or Down? Adaptive Rounding for Post-Training Quantization,
    arXiv:2004.10568, 2020."

    The AdaQuant is referenced from the following paper:
    "Itay Hubara et al., Improving Post Training Neural Quantization: Layer-wise Calibration and Integer Programming,
    arXiv:2006.10518, 2020."

    Based on the original algorithms, we have made improvements to deliver better accuracy and applicability.

    :param str | Path | onnx.ModelProto float_model: The float model for reference.
    :param str | Path | onnx.ModelProto quant_model: The quantized model to be optimized.
    :param CalibrationDataReader data_reader: Data reader for the algorithm.
    :param bool use_external_data_format: Option used for large size (>2GB) model.
    :param Dict[str, Any] extra_options: Deprecated as the way to configure the algorithm: its
        ``"FastFinetune"`` section is converted to a config, or overrides the fields of ``config``
        when both are given. ``"QuantizeBias"`` and ``"SaveAndRestore"`` say how the model was quantized.
    :param AdaRoundConfig | AdaQuantConfig config: The algorithm to run and its arguments.

    :return: The quantized model that has been optimized.
    """
    config = cast(FastFinetuneConfig, config_from_legacy_options(AdaRoundConfig, extra_options, base=config))
    # The float model is passed on as given: fast finetuning loads it only when
    # ``ref_model_path`` does not name the reference model instead.
    finetuned: onnx.ModelProto = fast_finetune(
        float_model,
        quant_model,
        use_external_data_format,
        data_reader,
        config,
        quantize_bias=extra_options.get("QuantizeBias", True),
        save_and_restore=extra_options.get("SaveAndRestore"),
    )
    return finetuned
