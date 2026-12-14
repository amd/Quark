#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""The built-in ONNX algorithms.

Each is a registered algorithm with a config of its own, which holds its arguments: ``cle`` takes a
``CLEConfig``, ``gptq`` a ``GPTQConfig``, and so on. An algorithm reads nothing else. The legacy
``include_*`` arguments and ``extra_options`` keys are converted to these configs before any
algorithm runs, by :py:mod:`quark.onnx.quantization.config.legacy_arguments`.

A built-in depends on every built-in of its stage defined above it, which keeps the order the
pipeline has always run them in.
"""

from __future__ import annotations

import onnx
from onnxruntime.quantization.onnx_model import ONNXModel

from quark.common.algorithm import ALGORITHM_REGISTRY, AlgorithmStage
from quark.onnx.quantization.config.algorithm import (
    AdaQuantConfig,
    AdaRoundConfig,
    AutoMixprecisionConfig,
    BiasCorrectionConfig,
    CLEConfig,
    FastFinetuneConfig,
    GPTQConfig,
    QuarotConfig,
    SmoothQuantConfig,
)
from quark.onnx.quantization.pipeline_model import OnnxPipelineModel

from .bc.bias_correction import bias_correction
from .cle.equalization import cle_transforms, replace_all_clip6_to_relu, stem_equalize_transforms
from .finetuning.fast_finetune import fast_finetune
from .gptq.gptq import GptqProcessor
from .mprecision.auto_mixprecision import auto_mixprecision
from .onnx_algorithm import OnnxAlgorithm
from .quarot.quarot import rotation_transforms
from .sq.smooth_quant import smooth_transforms

__all__ = [
    "BUILTIN_ALGORITHMS",
    "AdaQuantAlgorithm",
    "AdaRoundAlgorithm",
    "AutoMixprecisionAlgorithm",
    "BiasCorrectionAlgorithm",
    "CLEAlgorithm",
    "GPTQAlgorithm",
    "QuaRotAlgorithm",
    "SmoothQuantAlgorithm",
    "run_cle",
]


class CLEAlgorithm(OnnxAlgorithm):
    """Cross-layer equalization."""

    name = "cle"
    stage = AlgorithmStage.PRE_QUANT
    config_class = CLEConfig

    model: OnnxPipelineModel
    config: CLEConfig

    def apply(self) -> onnx.ModelProto:
        nodes_to_quantize, nodes_to_exclude, op_types_to_quantize = self.model.node_selection
        # Stem equalization handles the stem conv (BN fan-out downstream) that
        # Conv->Conv CLE structurally skips; no-op when no stem/BN pattern is found.
        float_model = stem_equalize_transforms(
            self.model.model, op_types_to_quantize, nodes_to_quantize, nodes_to_exclude
        )
        return run_cle(float_model, op_types_to_quantize, nodes_to_quantize, nodes_to_exclude, self.config)


def run_cle(
    float_model: onnx.ModelProto,
    op_types_to_quantize: list[str],
    nodes_to_quantize: list[str],
    nodes_to_exclude: list[str],
    config: CLEConfig,
) -> onnx.ModelProto:
    """Cross-layer equalization as ``config`` sets it, without the stem equalization ``cle`` adds.

    The ShapeShifter ``onnx_cross_layer_equalization`` pass runs this alone, as it always has.
    """
    if config.replace_clip6_relu:
        topo_model = ONNXModel(
            replace_all_clip6_to_relu(float_model, op_types_to_quantize, nodes_to_quantize, nodes_to_exclude)
        )
        topo_model.topological_sort()
        float_model = topo_model.model

    return cle_transforms(
        float_model,
        op_types_to_quantize,
        nodes_to_quantize,
        nodes_to_exclude,
        config.cle_steps,
        config.cle_balance_method,
        config.cle_weight_threshold,
        config.cle_scale_append_bias,
        config.cle_scale_use_threshold,
        config.cle_total_layer_diff_threshold,
    )


class SmoothQuantAlgorithm(OnnxAlgorithm):
    """SmoothQuant."""

    name = "smooth_quant"
    stage = AlgorithmStage.PRE_QUANT
    config_class = SmoothQuantConfig
    dependencies = ("cle",)

    model: OnnxPipelineModel
    config: SmoothQuantConfig

    def apply(self) -> onnx.ModelProto:
        assert self.dataloader is not None, "No data reader for the SmoothQuant."
        return smooth_transforms(
            self.model.model,
            self.dataloader,
            alpha=self.config.alpha,
            use_external_data_format=self.model.use_external_data_format,
        )


class QuaRotAlgorithm(OnnxAlgorithm):
    """QuaRot."""

    name = "quarot"
    stage = AlgorithmStage.PRE_QUANT
    config_class = QuarotConfig
    dependencies = ("cle", "smooth_quant")

    model: OnnxPipelineModel
    config: QuarotConfig

    def apply(self) -> onnx.ModelProto:
        config = self.config
        assert config.r_config_path is not None, "Error! Please specify the rotation config via 'r_config_path'"
        try:
            from quark.torch.algorithm.rotation.rotation_utils import get_rotation_matrix

            r1_matrix = get_rotation_matrix(
                num_channels=config.r_matrix_dim, random=config.use_random_had, device="cpu"
            )
        except Exception as e:
            raise AssertionError(f"Error! The dim of the target R1 matrix is not support due to {e}.") from e

        return rotation_transforms(
            self.model.model,
            {"R1": r1_matrix.numpy()},
            config.r_config_path,
            use_external_data_format=self.model.use_external_data_format,
        )


class GPTQAlgorithm(OnnxAlgorithm):
    """GPTQ."""

    name = "gptq"
    stage = AlgorithmStage.POST_QUANT
    config_class = GPTQConfig

    model: OnnxPipelineModel
    config: GPTQConfig

    def apply(self) -> onnx.ModelProto:
        model = self.model
        return GptqProcessor(
            model.float_model,
            model.model,
            self.dataloader,
            self.config,
            use_external_data_format=model.use_external_data_format,
        ).apply()


class BiasCorrectionAlgorithm(OnnxAlgorithm):
    """Bias correction."""

    name = "bias_correction"
    stage = AlgorithmStage.POST_QUANT
    config_class = BiasCorrectionConfig
    dependencies = ("gptq",)

    model: OnnxPipelineModel
    config: BiasCorrectionConfig

    def apply(self) -> onnx.ModelProto:
        model = self.model
        # Facts about the quantizer's run, not arguments of this algorithm: what the quantizer
        # applied (after Int16Scale swapped the method), not what was requested.
        return bias_correction(
            model.float_model,
            model.model,
            model.use_external_data_format,
            self.dataloader,
            model.applied.activation_type,
            model.applied.calibrate_method,
            activation_symmetric=model.applied.legacy_options.get("ActivationSymmetric", False),
        )


class AutoMixprecisionAlgorithm(OnnxAlgorithm):
    """Auto mixed precision."""

    name = "auto_mixprecision"
    stage = AlgorithmStage.POST_QUANT
    config_class = AutoMixprecisionConfig
    dependencies = ("gptq", "bias_correction")

    model: OnnxPipelineModel
    config: AutoMixprecisionConfig

    def apply(self) -> onnx.ModelProto:
        model = self.model
        # Facts about the quantizer's run, not arguments of this algorithm. Mixing starts from the
        # TensorQuantOverrides the quantizer applied, with the stale ones pruned and the eltwise
        # ones injected.
        quantizer_options = model.applied.legacy_options
        return auto_mixprecision(
            model.float_model,
            model.model,
            model.use_external_data_format,
            self.dataloader,
            model.tensors_range,
            self.config,
            weight_symmetric=quantizer_options.get("WeightSymmetric"),
            activation_symmetric=quantizer_options.get("ActivationSymmetric"),
            enable_dual_quant_node_pairs=quantizer_options.get("EnableDualQuantNodePairs", False),
            tensor_quant_overrides=quantizer_options.get("TensorQuantOverrides"),
            nodes_with_mixed_precision=quantizer_options.get("NodesWithMixedPrecision"),
        )


class _FastFinetuneAlgorithm(OnnxAlgorithm):
    """AdaRound and AdaQuant, which share an implementation and differ in the config they take."""

    stage = AlgorithmStage.POST_QUANT
    dependencies = ("gptq", "bias_correction", "auto_mixprecision")

    model: OnnxPipelineModel
    config: FastFinetuneConfig

    def apply(self) -> onnx.ModelProto:
        model = self.model
        # Facts about the quantizer's run, not arguments of this algorithm.
        quantizer_options = model.applied.legacy_options
        finetuned: onnx.ModelProto = fast_finetune(
            model.float_model,
            model.model,
            model.use_external_data_format,
            self.dataloader,
            self.config,
            quantize_bias=quantizer_options.get("QuantizeBias", True),
            save_and_restore=quantizer_options.get("SaveAndRestore"),
        )
        return finetuned


class AdaRoundAlgorithm(_FastFinetuneAlgorithm):
    """AdaRound."""

    name = "adaround"
    config_class = AdaRoundConfig


class AdaQuantAlgorithm(_FastFinetuneAlgorithm):
    """AdaQuant."""

    name = "adaquant"
    config_class = AdaQuantConfig


#: The built-ins, in the order the pipeline runs them in.
BUILTIN_ALGORITHMS: tuple[type[OnnxAlgorithm], ...] = (
    CLEAlgorithm,
    SmoothQuantAlgorithm,
    QuaRotAlgorithm,
    GPTQAlgorithm,
    BiasCorrectionAlgorithm,
    AutoMixprecisionAlgorithm,
    AdaRoundAlgorithm,
    AdaQuantAlgorithm,
)
for _algorithm in BUILTIN_ALGORITHMS:
    ALGORITHM_REGISTRY.register(_algorithm)
