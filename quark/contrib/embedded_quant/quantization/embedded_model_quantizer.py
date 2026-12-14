# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Quark quantization wrapper for embedded quantization contrib.

This module provides :class:`EmbeddedModelQuantizer`, a thin wrapper around Quark's
:class:`~quark.onnx.ModelQuantizer` that accepts a pre-built
:class:`~quark.onnx.QConfig` and produces a standard Quark-quantized ONNX
model (VINT8 or MX6).

Typical usage::

    from quark.contrib.embedded_quant.quantization import EmbeddedModelQuantizer
    from quark.contrib.embedded_quant.utils import build_quark_vint8_quantization_config

    quantizer = EmbeddedModelQuantizer(build_quark_vint8_quantization_config())
    quantized_model = quantizer.quantize_model(
        model_input="model.onnx",
        model_output="model_quant.onnx",
        calibration_data_reader=reader,
    )
"""

from pathlib import Path

import onnx
from onnxruntime.quantization import CalibrationDataReader

from quark.common.config import BaseAlgoConfig
from quark.common.utils.log import ScreenLogger
from quark.onnx import Config, LegacyAlgoConfig, ModelQuantizer, QConfig
from quark.onnx.utils.model_utils import save_onnx_model_with_external_data

logger = ScreenLogger(__name__)


class EmbeddedModelQuantizer(ModelQuantizer):
    """Thin wrapper around Quark's :class:`~quark.onnx.ModelQuantizer`.

    Accepts a VINT8 or MX6 :class:`~quark.onnx.QConfig` and applies the
    standard Quark quantization pipeline to produce a QDQ-annotated ONNX
    model.

    Args:
        config: Quark quantization configuration. Accepted forms:

            * :class:`~quark.onnx.Config` / :class:`~quark.onnx.QConfig` —
              forwarded directly to the parent constructor.
            * ``str`` — interpreted as a preset name and resolved via
              :meth:`~quark.onnx.QConfig.get_default_config`.
    """

    def __init__(self, config: Config | QConfig | str) -> None:
        """Initialize the EmbeddedModelQuantizer.

        Args:
            config: Quark quantization configuration. Three forms are
                accepted:

                * :class:`~quark.onnx.Config` or
                :class:`~quark.onnx.QConfig` — forwarded directly to
                the parent :class:`~quark.onnx.ModelQuantizer`
                constructor.
                * ``str`` — interpreted as a preset name and resolved via
                :meth:`~quark.onnx.QConfig.get_default_config` before
                being forwarded to the parent constructor.
        """
        if isinstance(config, str):
            super().__init__(QConfig.get_default_config(config))
        else:
            super().__init__(config)

    def quantize_model(
        self,
        model_input: str | Path | onnx.ModelProto,
        model_output: str | Path | None = None,
        calibration_data_reader: CalibrationDataReader | None = None,
        calibration_data_path: str | None = None,
        algorithms: list[LegacyAlgoConfig | BaseAlgoConfig] | None = None,
        save_as_external_data: bool = False,
    ) -> onnx.ModelProto:
        """Apply Quark quantization and return the quantized model.

        :param str | Path | onnx.ModelProto model_input: FP32 ONNX model to
            quantize. Accepted as a file path or an in-memory
            :class:`onnx.ModelProto`.
        :param str | Path | None model_output: Optional destination path for
            the quantized model. When ``None`` the model is returned directly
            without being written to disk.
        :param CalibrationDataReader | None calibration_data_reader: Calibration
            data source consumed by the Quark quantization pass.
        :param str | None calibration_data_path: Optional path to pre-computed
            calibration data (forwarded to the parent class).
        :param list[LegacyAlgoConfig | BaseAlgoConfig] | None algorithms: Forwarded to the parent class.
            Typically unused here; algorithms are applied by
            :class:`DeepQModelQuantizer`.
        :param bool save_as_external_data: Whether to write large tensors using
            the ONNX external data format.

        :return: The Quark-quantized :class:`onnx.ModelProto`.
        :rtype: onnx.ModelProto

        :raises AssertionError: If the parent quantization step returns ``None``.
        """
        logger.info("[QUARK] Starting Quark quantization pass.")

        model = super().quantize_model(
            model_input,
            None,
            calibration_data_reader,
            calibration_data_path,
            algorithms,
        )
        assert model is not None, "Quark quantization returned None — unexpected error."

        logger.info("[QUARK] Quark quantization pass complete.")

        if model_output is not None:
            save_onnx_model_with_external_data(
                model,
                model_output,
                save_as_external_data=save_as_external_data,
            )
            logger.info(f"[QUARK] Quantized model written to: {model_output}")

        return model
