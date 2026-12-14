#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""The built-in ONNX algorithms, the config they run with, and the conversion of the legacy requests.

The built-ins are registered algorithms named ``legacy_cle``, ``legacy_gptq``, ..., deliberately
not ``cle`` or ``gptq``: those are the names the native rewrites will register under. Each reads its
settings from the run's ``extra_options`` (:py:attr:`OnnxPipelineModel.extra_options`), as
``quantize_static`` normalized them, when it runs: the same options, at the same point, as the
hard-coded dispatch they replace. A :py:class:`LegacyAlgorithmConfig` names the algorithm, and the
options it carries are merged into the run's ``extra_options`` first, the way ``ModelQuantizer``
merges a built-in config's own settings.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar

import onnx
from onnxruntime.quantization.onnx_model import ONNXModel

from quark.common.algorithm import ALGORITHM_REGISTRY, AlgorithmStage
from quark.common.config import BaseAlgoConfig
from quark.common.utils.log import ScreenLogger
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
    "LEGACY_ALGORITHMS",
    "LEGACY_ALGORITHM_FLAGS",
    "LegacyAlgorithm",
    "LegacyAlgorithmConfig",
    "LegacyAutoMixprecision",
    "LegacyBiasCorrection",
    "LegacyCLE",
    "LegacyFastFinetune",
    "LegacyGPTQ",
    "LegacyQuaRot",
    "LegacySmoothQuant",
    "copy_options",
    "legacy_algorithm_configs",
    "merge_legacy_options",
]

logger = ScreenLogger(__name__)


@dataclass
class LegacyAlgorithmConfig(BaseAlgoConfig):
    """The config of every built-in algorithm.

    :param str name: The algorithm's registered name, e.g. ``"legacy_cle"``.
    :param dict legacy_options: ``extra_options`` keys for the algorithm, e.g. ``{"CLESteps": 2}``.
        They are merged into the run's ``extra_options`` before ``quantize_static`` checks them, so
        they apply to the whole run, as a built-in config's own settings do. Empty by default: the
        algorithm then runs with the run's ``extra_options`` as they are.
    """

    name: str = ""
    legacy_options: dict[str, Any] = field(default_factory=dict, repr=False)


class LegacyAlgorithm(OnnxAlgorithm):
    """A built-in algorithm, run through its unchanged legacy implementation. ``legacy_flag`` is the ``include_*``
    argument or ``extra_options`` key that requested it. Each depends on every built-in of its stage defined above it,
    which keeps the old ``if`` order."""

    config_class = LegacyAlgorithmConfig
    legacy_flag: ClassVar[str]

    model: OnnxPipelineModel
    config: LegacyAlgorithmConfig


def run_cle(
    float_model: onnx.ModelProto,
    op_types_to_quantize: list[str] | None,
    nodes_to_quantize: list[str],
    nodes_to_exclude: list[str],
    extra_options: dict[str, Any],
) -> onnx.ModelProto:
    """Cross-layer equalization with its ``extra_options``, without the stem equalization ``include_cle`` adds.

    The ShapeShifter ``onnx_cross_layer_equalization`` pass runs this alone, as it always has.
    """
    if extra_options.get("ReplaceClip6Relu", False):
        topo_model = ONNXModel(
            replace_all_clip6_to_relu(float_model, op_types_to_quantize, nodes_to_quantize, nodes_to_exclude)
        )
        topo_model.topological_sort()
        float_model = topo_model.model

    return cle_transforms(
        float_model,
        op_types_to_quantize if op_types_to_quantize is not None else [],
        nodes_to_quantize,
        nodes_to_exclude,
        extra_options.get("CLESteps", 1),
        extra_options.get("CLEBalanceMethod", "max"),
        extra_options.get("CLEWeightThreshold", 0.5),
        extra_options.get("CLEScaleAppendBias", True),
        extra_options.get("CLEScaleUseThreshold", True),
        extra_options.get("CLETotalLayerDiffThreshold", 2e-7),
    )


class LegacyCLE(LegacyAlgorithm):
    """CLE, as ``include_cle`` ran it."""

    name = "legacy_cle"
    stage = AlgorithmStage.PRE_QUANT
    legacy_flag = "include_cle"

    def apply(self) -> onnx.ModelProto:
        nodes_to_quantize, nodes_to_exclude, op_types_to_quantize = self.model.node_selection
        # Stem equalization handles the stem conv (BN fan-out downstream) that
        # Conv->Conv CLE structurally skips; no-op when no stem/BN pattern is found.
        float_model = stem_equalize_transforms(
            self.model.model, op_types_to_quantize, nodes_to_quantize, nodes_to_exclude
        )
        return run_cle(float_model, op_types_to_quantize, nodes_to_quantize, nodes_to_exclude, self.model.extra_options)


class LegacySmoothQuant(LegacyAlgorithm):
    """SmoothQuant, as ``include_sq`` ran it."""

    name = "legacy_smooth_quant"
    stage = AlgorithmStage.PRE_QUANT
    legacy_flag = "include_sq"
    dependencies = ("legacy_cle",)

    def apply(self) -> onnx.ModelProto:
        assert self.dataloader is not None, "No data reader for the SmoothQuant."
        return smooth_transforms(
            self.model.model,
            self.dataloader,
            alpha=self.model.extra_options.get("SmoothAlpha", 0.5),
            use_external_data_format=self.model.use_external_data_format,
        )


class LegacyQuaRot(LegacyAlgorithm):
    """QuaRot, as ``include_rotation`` ran it."""

    name = "legacy_quarot"
    stage = AlgorithmStage.PRE_QUANT
    legacy_flag = "include_rotation"
    dependencies = ("legacy_cle", "legacy_smooth_quant")

    def apply(self) -> onnx.ModelProto:
        extra_options = self.model.extra_options
        rotation_config_file = extra_options.get("RConfigPath")
        assert rotation_config_file is not None, "Error! Please specify the rotation config via option 'RConfigPath'"
        try:
            from quark.torch.algorithm.rotation.rotation_utils import get_rotation_matrix

            r1_matrix = get_rotation_matrix(
                num_channels=extra_options.get("RMatrixDim", 4096),
                random=extra_options.get("UseRandomHad", False),
                device="cpu",
            )
        except Exception as e:
            raise AssertionError(f"Error! The dim of the target R1 matrix is not support due to {e}.") from e

        return rotation_transforms(
            self.model.model,
            {"R1": r1_matrix.numpy()},
            rotation_config_file,
            use_external_data_format=self.model.use_external_data_format,
        )


class LegacyGPTQ(LegacyAlgorithm):
    """GPTQ, as ``UseGPTQ`` ran it."""

    name = "legacy_gptq"
    stage = AlgorithmStage.POST_QUANT
    legacy_flag = "UseGPTQ"

    def apply(self) -> onnx.ModelProto:
        model = self.model
        return GptqProcessor(
            model.float_model,
            model.model,
            self.dataloader,
            model.extra_options,
            use_external_data_format=model.use_external_data_format,
        ).apply()


class LegacyBiasCorrection(LegacyAlgorithm):
    """Bias correction, as ``BiasCorrection`` ran it."""

    name = "legacy_bias_correction"
    stage = AlgorithmStage.POST_QUANT
    legacy_flag = "BiasCorrection"
    dependencies = ("legacy_gptq",)

    def apply(self) -> onnx.ModelProto:
        model = self.model
        # What the quantizer applied (after Int16Scale swapped the method), not what was requested.
        return bias_correction(
            model.float_model,
            model.model,
            model.use_external_data_format,
            self.dataloader,
            model.applied.activation_type,
            model.applied.calibrate_method,
            model.extra_options,
        )


class LegacyAutoMixprecision(LegacyAlgorithm):
    """Auto mixed precision, as ``include_auto_mp`` ran it."""

    name = "legacy_auto_mixprecision"
    stage = AlgorithmStage.POST_QUANT
    legacy_flag = "include_auto_mp"
    dependencies = ("legacy_gptq", "legacy_bias_correction")

    def apply(self) -> onnx.ModelProto:
        model = self.model
        # The run's options as the quantizer left them: mixing starts from the TensorQuantOverrides it applied.
        return auto_mixprecision(
            model.float_model,
            model.model,
            model.use_external_data_format,
            self.dataloader,
            model.tensors_range,
            model.extra_options,
        )


class LegacyFastFinetune(LegacyAlgorithm):
    """Fast finetuning, as ``include_fast_ft`` ran it."""

    name = "legacy_fast_finetune"
    stage = AlgorithmStage.POST_QUANT
    legacy_flag = "include_fast_ft"
    dependencies = ("legacy_gptq", "legacy_bias_correction", "legacy_auto_mixprecision")

    def apply(self) -> onnx.ModelProto:
        model = self.model
        return fast_finetune(
            model.float_model, model.model, model.use_external_data_format, self.dataloader, model.extra_options
        )


#: The built-ins, in the order their legacy flags are converted in.
LEGACY_ALGORITHMS: tuple[type[LegacyAlgorithm], ...] = (
    LegacyCLE,
    LegacySmoothQuant,
    LegacyQuaRot,
    LegacyGPTQ,
    LegacyBiasCorrection,
    LegacyAutoMixprecision,
    LegacyFastFinetune,
)
for _algorithm in LEGACY_ALGORITHMS:
    ALGORITHM_REGISTRY.register(_algorithm)

#: Each built-in's legacy flag and the algorithm it turns into, read off the adapters.
LEGACY_ALGORITHM_FLAGS: dict[str, str] = {algorithm.legacy_flag: algorithm.name for algorithm in LEGACY_ALGORITHMS}


def legacy_algorithm_configs(
    flags: dict[str, bool],
    extra_options: dict[str, Any],
    algo_config: list[BaseAlgoConfig],
) -> list[BaseAlgoConfig]:
    """Turn every algorithm requested the legacy way into an algorithm config.

    :param dict[str, bool] flags: The ``include_*`` arguments, keyed by name.
    :param dict extra_options: The user's ``extra_options``, for ``UseGPTQ`` and ``BiasCorrection``.
    :param list[BaseAlgoConfig] algo_config: The algorithm configs already requested. An algorithm
        already among them is not added twice.
    :return: One :py:class:`LegacyAlgorithmConfig` per newly converted flag, then ``algo_config``:
        where the dependencies leave the order open, the flags run first, as they did before.
    """
    requested = {**flags, "UseGPTQ": extra_options.get("UseGPTQ", False)}
    requested["BiasCorrection"] = extra_options.get("BiasCorrection", False)

    configs: list[BaseAlgoConfig] = []
    # Names as the registry looks them up, so ' Legacy_CLE ' counts as the algorithm it will run as.
    present = {config.name.strip().lower() for config in algo_config}
    for flag, name in LEGACY_ALGORITHM_FLAGS.items():
        if requested.get(flag) and name not in present:
            configs.append(LegacyAlgorithmConfig(name=name))
            present.add(name)
    return [*configs, *algo_config]


def copy_options(options: dict[str, Any]) -> dict[str, Any]:
    """Copy ``options``, and every dict and list in it, so that normalizing the copy leaves ``options`` alone.

    Anything else, such as a data reader, is shared rather than copied.
    """

    def copied(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: copied(item) for key, item in value.items()}
        if isinstance(value, list):
            return [copied(item) for item in value]
        return value

    return copied(options)


def merge_legacy_options(algo_configs: list[BaseAlgoConfig], extra_options: dict[str, Any]) -> None:
    """Merge the options the built-ins among ``algo_configs`` carry into the run's ``extra_options``.

    Call this before the run checks and normalizes ``extra_options``, so that the checks see the
    options the built-ins will run with: the crypto-mode check, for one, lowers the fast finetuning
    memory level. Sections such as ``FastFinetune`` are merged key by key.

    :param list[BaseAlgoConfig] algo_configs: The algorithm configs of the run.
    :param dict extra_options: The run's ``extra_options``; updated in place.
    """

    def merge(target: dict[str, Any], options: dict[str, Any]) -> None:
        for key, value in options.items():
            if isinstance(value, dict) and isinstance(target.get(key), dict):
                target[key] = dict(target[key])
                merge(target[key], value)
            else:
                target[key] = copy_options({key: value})[key]

    for config in algo_configs:
        if isinstance(config, LegacyAlgorithmConfig) and config.legacy_options:
            merge(extra_options, config.legacy_options)
        if config.name.strip().lower() == LegacyGPTQ.name:
            # GPTQ needs the quantizer to quantize the weights only, however GPTQ was requested.
            extra_options["UseGPTQ"] = True
