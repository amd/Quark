#
# Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Quark Algorithm/Pre-Quant Optimization API for PyTorch."""

from typing import Any

import torch
import torch.nn as nn
from packaging import version
from torch.utils.data import DataLoader

from quark.common.algorithm import Backend
from quark.common.utils.import_utils import is_transformers_available
from quark.common.utils.log import ScreenLogger
from quark.experimental.torch.twobitscalar.twobitscalar import TwoBitScalarProcessor
from quark.torch.algorithm.awq.auto_smooth import AutoSmoothQuantProcessor
from quark.torch.algorithm.awq.awq import AwqProcessor
from quark.torch.algorithm.awq.smooth import SmoothQuantProcessor
from quark.torch.algorithm.blockwise_joint_tuning.processor import BlockwiseJointTuningProcessor
from quark.torch.algorithm.blockwise_tuning.blockwise_tuning import BlockwiseTuningProcessor
from quark.torch.algorithm.config import BaseAlgoConfig
from quark.torch.algorithm.depth_pruning.layer_importance import LayerImportancePrunerProcessor
from quark.torch.algorithm.gptaq.gptaq import GptaqProcessor
from quark.torch.algorithm.gptq.gptq import GptqProcessor
from quark.torch.algorithm.osscar.osscar import OsscarProcessor
from quark.torch.algorithm.qronos.qronos import QronosProcessor
from quark.torch.algorithm.svdquant.svdquant import SVDQuantProcessor
from quark.torch.algorithm.utils.auto_config import add_auto_config, is_auto_config_needed
from quark.torch.algorithm.utils.utils import get_device_map, set_device_map
from quark.torch.pruning.config import PConfig as Pruning_Config
from quark.torch.quantization.config.config import QConfig
from quark.torch.quantization.tensor_quantize import NonScaledFakeQuantize, ScaledFakeQuantize
from quark.torch.utils import FUSED_MOE_ALGORITHMS

if is_transformers_available():
    from transformers.feature_extraction_utils import BatchFeature

logger = ScreenLogger(__name__)

__all__ = ["apply_advanced_quant_algo", "apply_advanced_pruning_algo", "blockwise_tuning_algo", "get_processor"]

# `type[Any]` rather than `type[BaseAlgoProcessor]`: the entries share the processor protocol but
# not all of them subclass the ABC, and the blockwise ones take a fourth constructor argument.
PROCESSOR_MAP: dict[str, type[Any]] = {
    "smooth": SmoothQuantProcessor,
    "autosmoothquant": AutoSmoothQuantProcessor,
    "awq": AwqProcessor,
    "gptq": GptqProcessor,
    "gptaq": GptaqProcessor,
    "qronos": QronosProcessor,
    "osscar": OsscarProcessor,
    "blockwise_tuning": BlockwiseTuningProcessor,
    "blockwise_joint_tuning": BlockwiseJointTuningProcessor,
    "layer_importance_depth_pruning": LayerImportancePrunerProcessor,
    "svdquant": SVDQuantProcessor,
    "twobitscalar": TwoBitScalarProcessor,
}


def _get_lazy_processor_map() -> dict[str, type[Any]]:
    """Processors for :func:`apply_advanced_quant_algo` that cannot be imported at module top.

    ``quark.experimental.torch.autoround`` imports ``quark.torch``, whose ``__init__`` imports this
    module, so importing it eagerly here is a circular import (see
    :func:`_get_blockwise_processor_map`).
    """
    from quark.experimental.torch.autoround.autoround import AutoRoundQuantProcessor

    return {"autoround": AutoRoundQuantProcessor}


def get_processor(name: str) -> type[Any]:
    """Return the processor class that runs the algorithm called ``name``.

    The registry is consulted before ``PROCESSOR_MAP``, so a registered processor claiming a core
    algorithm's name takes over dispatch for it — the same precedence the config loader uses.

    :param str name: The algorithm name, as it appears in the config's ``name`` field.
    :return: The processor class to instantiate.
    :rtype: type[Any]
    :raises KeyError: If neither the registry nor ``PROCESSOR_MAP`` (or its lazily imported
        part) knows the name.
    """
    # Imported lazily: an algorithm module imports the processors this module imports, so a
    # module-level import here risks a cycle.
    from quark.torch.algorithm.registry import ALGORITHM_REGISTRY

    # A registered algorithm *is* its processor class, so there is nothing to unwrap here. Looked up
    # under the torch backend only: an ONNX algorithm of the same name would be handed an
    # `nn.Module` it cannot read.
    if ALGORITHM_REGISTRY.resolve(Backend.TORCH, name):
        return ALGORITHM_REGISTRY.get(Backend.TORCH, name)

    if name in PROCESSOR_MAP:
        return PROCESSOR_MAP[name]
    return _get_lazy_processor_map()[name]


def _selection_check_algorithms() -> list[str]:
    from quark.torch.algorithm.registry import ALGORITHM_REGISTRY

    names = set(PROCESSOR_MAP) | set(_get_lazy_processor_map()) | set(ALGORITHM_REGISTRY.get_names(Backend.TORCH))
    return sorted(name for name in names if getattr(get_processor(name), "supports_selection_check", False))


@torch.no_grad()
def apply_advanced_quant_algo(
    model: nn.Module,
    config: QConfig,
    is_accelerate: bool | None,
    dataloader: DataLoader[torch.Tensor]
    | DataLoader[list[dict[str, torch.Tensor]]]
    | DataLoader[dict[str, torch.Tensor]]
    | DataLoader[list["BatchFeature"]]
    | None = None,
) -> nn.Module:
    # apply algorithms sequentially
    if config.algo_config is not None and len(config.algo_config) > 0:
        for index, algo_config in enumerate(config.algo_config):
            algo_config.validate_composition(config.algo_config, index, config)

        for module in model.modules():
            if isinstance(module, ScaledFakeQuantize | NonScaledFakeQuantize):
                module.disable_fake_quant()
                module.disable_observer()

        logger.info("Advanced algorithm start.")

        for i in range(len(config.algo_config)):
            algo_name = config.algo_config[i].name
            if algo_name.lower() not in FUSED_MOE_ALGORITHMS:
                from quark.torch.quantization.nn.modules.quantize_fused_experts import (
                    QuantBatchedExpertLinear,
                    QuantFusedExperts,
                )

                for name, module in model.named_modules():
                    if isinstance(module, QuantFusedExperts | QuantBatchedExpertLinear):
                        raise NotImplementedError(
                            f"Algorithm '{algo_name}' does not support fused MoE experts (found "
                            f"{type(module).__name__} at '{name}'). Fused experts are only supported by "
                            f"{sorted(FUSED_MOE_ALGORITHMS)}. Use one of those algorithms, or run this "
                            f"model through the unfused expert path."
                        )
            device_map = get_device_map(model, is_accelerate)

            logger.info(f"Applying {algo_name} processing/algorithm...")
            processor_cls = get_processor(algo_name)
            if not getattr(processor_cls, "supports_selection_check", False):
                logger.warning(
                    f"{algo_name}: no check is done that its config selects any module, so a pattern or group "
                    f"that matches nothing is skipped silently. Algorithms with this check: "
                    f"{_selection_check_algorithms()}."
                )
            processor = processor_cls(model, config.algo_config[i], dataloader)
            processor.apply()

            model = set_device_map(model, device_map)

        logger.info("Advanced algorithm end.")

    return model


def add_algorithm_config_by_model(
    model: nn.Module,
    dataloader: DataLoader[torch.Tensor]
    | DataLoader[list[dict[str, torch.Tensor]]]
    | DataLoader[dict[str, torch.Tensor]]
    | DataLoader[list["BatchFeature"]]
    | None,
    config: QConfig,
) -> QConfig:
    # Determine the positions and need for auto configuration
    smooth_position, rotation_position, is_awq_needed = is_auto_config_needed(config)

    if not (version.parse("2.1") < version.parse(torch.__version__) < version.parse("2.5")):
        logger.warning(
            f"Lack of specific information of pre-optimization configuration. However, PyTorch version {torch.__version__} detected. Only torch versions between 2.2 and 2.4 support auto generating algorithms configuration."
        )
        return config

    # If any configuration is needed, proceed with auto configuration
    if smooth_position >= 0 or rotation_position >= 0 or is_awq_needed:
        assert dataloader is not None, "Dataloader must be provided when auto-configuration is needed."
        # Get a sample input from the dataloader
        dummy_input = next(iter(dataloader))
        # Add auto-generated configurations to the existing config
        config = add_auto_config(model, dummy_input, config, smooth_position, rotation_position, is_awq_needed)

    return config


@torch.no_grad()
def apply_advanced_pruning_algo(
    model: nn.Module,
    config: Pruning_Config,
    is_accelerate: bool | None,
    dataloader: DataLoader[torch.Tensor]
    | DataLoader[list[dict[str, torch.Tensor]]]
    | DataLoader[dict[str, torch.Tensor]]
    | None = None,
) -> nn.Module:
    if config.algo_config is not None:
        logger.info("Advanced pruning algorithm start.")

        device_map = get_device_map(model, is_accelerate)

        pruner = get_processor(config.algo_config.name)(model, config.algo_config, dataloader)
        pruner.apply()

        if is_accelerate:
            # The algorithm may have removed or renumbered modules (e.g. depth pruning), so the map
            # captured before it ran can point to the wrong devices.
            device_map = get_device_map(model, is_accelerate)

        model = set_device_map(model, device_map)

        logger.info("Advanced pruning algorithm end.")
    return model


def _get_blockwise_processor_map() -> dict[str, type]:
    """Processors for :func:`blockwise_tuning_algo`, which takes a separate full-precision model
    as a fourth constructor argument. The standard ``QConfig``/``ModelQuantizer.quantize_model()``
    path supplies only 3 and runs AutoRound through ``AutoRoundQuantProcessor`` instead (see
    :func:`_get_lazy_processor_map`).

    ``AutoRoundProcessor`` is imported here, not at module top: ``quark.experimental.torch.
    autoround.wrapper`` imports ``quark.torch.quantization.config.type``, which (via
    ``quark.torch``'s own ``__init__``) re-enters ``quark.torch.algorithm.api`` while this module
    is still initializing -- a real circular import if ``AutoRoundProcessor`` were imported
    eagerly at module load time. Deferring the import to call time (after all modules have
    finished loading) breaks the cycle.
    """
    from quark.experimental.torch.autoround.autoround import AutoRoundProcessor

    return {
        "autoround": AutoRoundProcessor,
        **PROCESSOR_MAP,
    }


def blockwise_tuning_algo(
    fp_model: nn.Module,
    model: nn.Module,
    blockwise_tuning_config: BaseAlgoConfig,
    is_accelerate: bool | None,
    dataloader: DataLoader[torch.Tensor]
    | DataLoader[list[dict[str, torch.Tensor]]]
    | DataLoader[dict[str, torch.Tensor]]
    | None = None,
) -> nn.Module:
    if blockwise_tuning_config is not None:
        logger.info("Blockwise tuning algorithm start.")

        device_map = get_device_map(model, is_accelerate)

        blockwise_processor_map = _get_blockwise_processor_map()
        processor = blockwise_processor_map[blockwise_tuning_config.name](
            fp_model, model, blockwise_tuning_config, dataloader
        )

        processor.apply()

        model = set_device_map(model, device_map)

        logger.info("Blockwise tuning algorithm end.")

    return model
