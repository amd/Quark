#
# Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Quark Quantization API for PyTorch."""

import copy
import json
import time
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from itertools import pairwise
from typing import Any

import torch
import torch.fx
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

import quark.torch.kernel
from quark.common.profiler import GlobalProfiler, ProfileStep, profile_scope
from quark.common.utils.import_utils import (
    is_accelerate_available,
    is_safetensors_available,
    is_transformers_available,
)
from quark.common.utils.log import ScreenLogger, log_errors
from quark.torch.algorithm.api import add_algorithm_config_by_model, apply_advanced_quant_algo
from quark.torch.algorithm.imatrix.apply import enable_weighted_observers, gguf_embedding_dtypes
from quark.torch.algorithm.utils.utils import clear_memory
from quark.torch.export.gguf_export.mtp import load_dropped_mtp_layer, remember_rewritten_exclude
from quark.torch.export.prequantized_layer_handler import apply_prequantized_routing
from quark.torch.kernel.hw_emulation.gguf_formats import get_gguf_format
from quark.torch.quantization.config.config import QConfig, QLayerConfig, QTensorConfig
from quark.torch.quantization.config.config_verification import ConfigVerifier
from quark.torch.quantization.config.type import Dtype, QSchemeType, QuantFlow, QuantizationMode
from quark.torch.quantization.constants import GGUF_DTYPES, LOG_EVERY_SECONDS
from quark.torch.quantization.file2file_quantization import (
    quantize_model_per_safetensor,
)
from quark.torch.quantization.graph.processor.pre_check_befor_quant import check_supported_model_and_config
from quark.torch.quantization.graph.processor.processor import (
    post_calib_optimize,
    post_quant_optimize,
    prepare_quant_model,
)
from quark.torch.quantization.model_transformation import (
    _setup_cache_based_kv_quantization_post_quantization,
    build_shared_layer_mapping,
    process_model_transformation,
    resolve_model_layer_setup,
    sync_shared_scales,
)
from quark.torch.quantization.nn.functional import (
    FunctionalParameterTarget,
    prepare_functional_quantization,
    sync_functional_moe_input_quantizer_qparams,
    validate_functional_activation_coverage,
)
from quark.torch.quantization.nn.modules import (
    QuantBatchedExpertLinear,
    QuantConv2d,
    QuantConvTranspose2d,
    QuantEmbedding,
    QuantEmbeddingBag,
    QuantFusedExperts,
    QuantLinear,
)
from quark.torch.quantization.nn.modules.mixin import QuantMixin
from quark.torch.quantization.observer import PerBlockMXWeightedObserver
from quark.torch.quantization.post_calibration import realign_first_stage_block_scales_after_calibration
from quark.torch.quantization.tensor_quantize import (
    FakeQuantizeBase,
    NonScaledFakeQuantize,
    ScaledFakeQuantize,
    SequentialQuantize,
    enable_or_disable_quantizer,
    gguf_weight_quantizer,
)
from quark.torch.quantization.utils import (
    RuntimeOptions,
    count_calibration_tokens,
    deep_compare,
    disable_native_inference,
    enable_native_inference,
    sync_moe_expert_input_quantizer_qparams,
)
from quark.torch.utils import (
    QUARK_CHECK_SCALE,
    QUARK_COUNT_OBSERVED_SAMPLES,
    QUARK_DEBUG,
    QUARK_TOKENS_DISTRIBUTION_PATH,
    TOKEN_DISTRIBUTION_THRESHOLD,
    create_pack_method,
    getattr_recursive,
    setattr_recursive,
)
from quark.torch.utils.constants import QUARK_ENABLE_FUNCTIONAL_QUANTIZATION
from quark.torch.utils.per_block_runner.lazy_loader import PerBlockLazyLoader

if is_accelerate_available():
    from quark.torch.utils.hf_per_block import _prepare_hf_per_block

if is_transformers_available():
    from transformers.feature_extraction_utils import BatchFeature

import os
from collections import Counter
from pathlib import Path

from quark.torch.quantization.debug import check_scale_stats, collect_quantization_statistics, insert_stats_hooks

if is_safetensors_available():
    from safetensors.torch import load_file

__all__ = ["ModelQuantizer", "load_params", "enable_native_inference", "disable_native_inference", "RuntimeOptions"]

logger = ScreenLogger(__name__)

QUARK_QUANT_OPS: dict[
    str, type[QuantConv2d | QuantConvTranspose2d | QuantLinear | QuantEmbedding | QuantEmbeddingBag]
] = {
    "QuantConv2d": QuantConv2d,
    "QuantConvTranspose2d": QuantConvTranspose2d,
    "QuantLinear": QuantLinear,
    "QuantEmbedding": QuantEmbedding,
    "QuantEmbeddingBag": QuantEmbeddingBag,
}


def _first_tensor(batch: Any) -> torch.Tensor | None:
    """Return the first tensor found in a calibration batch, or None.

    Matches on `Mapping` rather than `dict`: transformers' `BatchFeature` is a `UserDict`,
    so a `dict` check would miss every multimodal batch.
    """
    if isinstance(batch, torch.Tensor):
        return batch
    values = batch.values() if isinstance(batch, Mapping) else batch if isinstance(batch, list | tuple) else ()
    for value in values:
        tensor = _first_tensor(value)
        if tensor is not None:
            return tensor
    return None


def _infer_calibration_device(dataloader: Any) -> torch.device:
    """Return the accelerator the calibration batches live on.

    Blocks are streamed onto the device the activations are already on, so reading it off the
    data keeps the two from disagreeing and honours the caller's device choice without
    threading another argument through the config.
    """
    tensor = _first_tensor(next(iter(dataloader), None))
    if tensor is None:
        raise ValueError(
            "quant_flow=QuantFlow.per_block takes its target device from the calibration "
            "batches, but the first batch holds no tensor."
        )
    if tensor.device.type == "cpu":
        raise ValueError(
            "quant_flow=QuantFlow.per_block streams blocks onto an accelerator, but the "
            "calibration data is on CPU, which is the offload target. Place the calibration "
            "data on the device the blocks should run on."
        )
    return tensor.device


def _reject_multi_device_placement(model: nn.Module) -> None:
    """Refuse an accelerate-sharded model, which per-block streaming cannot drive.

    Without this the forward fails with a bare "Expected all tensors to be on the same device".
    """
    devices = {str(device) for device in (getattr(model, "hf_device_map", None) or {}).values()}
    if len(devices) > 1:
        raise ValueError(
            f"quant_flow=QuantFlow.per_block needs a single-device model, but this one is sharded "
            f"over {sorted(devices)}. Load it without `device_map`, or use --multi_gpu with the "
            "standard flow."
        )


@contextmanager
def _calibration_tensor_on_device(
    tensor: torch.Tensor,
    quantizers: Iterable[nn.Module | None],
    target_device: torch.device,
) -> Iterator[torch.Tensor]:
    """Stage one parameter and its quantizer state for per-block weight calibration.

    The parameter remains in the CPU-loaded model. Moving only the input tensor and its
    quantizers limits peak GPU memory to one quantized parameter and its observer state.
    ``Module.to`` misses plain tensor attributes such as ``PerBlockMXObserver.amax``;
    those must be returned to CPU as well or they accumulate across decoder blocks.
    """
    if tensor.device == target_device:
        yield tensor
        return

    roots: list[nn.Module] = []
    submodules: list[nn.Module] = []
    seen: set[int] = set()
    for quantizer in quantizers:
        if quantizer is None:
            continue
        roots.append(quantizer)
        for submodule in quantizer.modules():
            if id(submodule) not in seen:
                seen.add(id(submodule))
                submodules.append(submodule)

    plain_tensor_devices: dict[tuple[int, str], torch.device] = {}
    device_attributes: dict[int, torch.device] = {}
    for submodule in submodules:
        for name, value in vars(submodule).items():
            if isinstance(value, torch.Tensor) and not value.is_meta:
                plain_tensor_devices[(id(submodule), name)] = value.device
            elif name == "device" and isinstance(value, torch.device):
                device_attributes[id(submodule)] = value

    staged_tensor: torch.Tensor | None = None
    try:
        for quantizer in roots:
            quantizer.to(target_device)
        for submodule in submodules:
            for name, value in vars(submodule).items():
                if isinstance(value, torch.Tensor) and not value.is_meta:
                    setattr(submodule, name, value.to(target_device))
            if id(submodule) in device_attributes:
                submodule.device = target_device

        staged_tensor = tensor.to(target_device)
        yield staged_tensor
    finally:
        for submodule in submodules:
            for name, value in vars(submodule).items():
                if not isinstance(value, torch.Tensor) or value.is_meta:
                    continue
                original_device = plain_tensor_devices.get((id(submodule), name), tensor.device)
                if (
                    name == "last_x"
                    and staged_tensor is not None
                    and value.device == staged_tensor.device
                    and value.numel() == tensor.numel()
                    and value.dtype == tensor.dtype
                    and value.data_ptr() == staged_tensor.data_ptr()
                    and value.is_contiguous()
                    and tensor.is_contiguous()
                ):
                    # PerBlockMXDiffsObserver keeps its input for later qparam calculations.
                    # Fused MoE quantizers reshape the same storage before observation.
                    # Reuse that CPU storage instead of duplicating a full expert weight.
                    setattr(submodule, name, tensor.detach().reshape(value.shape))
                else:
                    setattr(submodule, name, value.to(original_device))
            if "device" in vars(submodule) and isinstance(submodule.device, torch.device):
                submodule.device = device_attributes.get(id(submodule), tensor.device)
        for quantizer in roots:
            quantizer.to(tensor.device)


def _rank_imatrix_scales_at_deployed_global_scales(model: nn.Module, target_device: torch.device | None) -> None:
    """The deployed global scale is known once every weight is observed, and may not be the one the imatrix search
    ranked nvfp4's block scales at (`shared_scale_groups` shares it; a non-float32 scale stage rounds it): re-rank
    them at it, on the weight their observer saw. Weights are still materialized here, even per block."""
    for name, module in model.named_modules():
        quantizer = getattr(module, "_weight_quantizer", None)
        if not isinstance(quantizer, SequentialQuantize):
            continue
        for stage, scale_stage in pairwise(quantizer):
            observer = getattr(stage, "observer", None)
            if not isinstance(observer, PerBlockMXWeightedObserver) or observer.is_ranked_at(scale_stage.scale):
                continue
            weight, inverse = module.weight, getattr(module, "_weight_quantizer_inv", None)
            if weight.is_meta:  # Offloaded model: get weight from hook, as `_calibrate_all_params` does
                weight = module._hf_hook.weights_map["weight"].data.to(module._hf_hook.execution_device)
            with _calibration_tensor_on_device(weight, (quantizer, inverse), target_device or weight.device) as weight:
                observer.rank_at(scale_stage.scale, weight if inverse is None else inverse.dequantize(weight), name)


class ModelQuantizer:
    """
    Provides an API for quantizing deep learning models using PyTorch.

    This class handles the configuration and processing of the model for quantization based on user-defined parameters. It is essential to ensure that the 'config' provided has all necessary quantization parameters defined. This class assumes that the model is compatible with the quantization settings specified in 'config'.

    :param QConfig config: The model quantization configuration.
    """

    def __init__(self, config: QConfig, multi_device: bool = False) -> None:
        self.config = config
        self._is_accelerate: bool | None = None
        self.multi_device: bool = multi_device
        self.config_verifier = ConfigVerifier(config)
        # Cached mapping for shared-scale groups (built lazily after model is available).
        self._shared_layer_mapping: dict[str, str] = {}
        # Set by `_do_calibration` when `quant_flow` is `per_block`; owns the block streaming
        # state until `quantize_model` finalizes it.
        self._per_block_loader: PerBlockLazyLoader | None = None
        if self.config_verifier.is_weight_only:
            config_parsing_result = "weight only quantization"
        else:
            if self.config_verifier.is_act_dynamic:
                config_parsing_result = "weight quantization and activation dynamic quantization"
            else:
                config_parsing_result = "weight quantization and activation static quantization"
        logger.info(f"Using {config_parsing_result}.")

    @profile_scope(ProfileStep.MODEL_QUANTIZATION)
    def quantize_model(
        self,
        model: nn.Module,
        dataloader: DataLoader[torch.Tensor]
        | DataLoader[list[dict[str, torch.Tensor]]]
        | DataLoader[dict[str, torch.Tensor]]
        | DataLoader[list["BatchFeature"]]
        | None = None,
    ) -> nn.Module:
        """
        Quantizes the given PyTorch model to optimize its performance and reduce its size.

        The dataloader is used to provide data necessary for calibration during the quantization process. Depending on the type of data provided (either tensors directly or structured as lists or dictionaries of tensors), the function will adapt the quantization approach accordingly.

        It is important that the model and dataloader are compatible in terms of the data they expect and produce. Misalignment in data handling between the model and the dataloader can lead to errors during the quantization process.

        :param torch.nn.Module model: The PyTorch model to be quantized. This model should be already trained and ready for quantization.

        :param Optional[Union[DataLoader[torch.Tensor], DataLoader[List[Dict[str, torch.Tensor]]], DataLoader[Dict[str, torch.Tensor]], DataLoader[List[BatchFeature]]]] dataloader: The ``torch.utils.data.DataLoader`` providing data that the quantization process will use for calibration. This can be a simple ``DataLoader`` returning tensors, or a more complex structure returning either a list of dictionaries or a dictionary of tensors.

        The execution flow (standard / file2file / per-block) is controlled via ``self.config.quant_flow`` and ``self.config.gpu_resident_blocks`` (see :py:class:`QConfig`), not via a parameter of this method. This method operates on an in-memory model, so it raises if ``self.config.quant_flow`` is ``QuantFlow.file2file``; use :py:meth:`direct_quantize_checkpoint` for that flow instead.

        :return: The quantized version of the input model. This model is now optimized for inference with reduced size and potentially improved performance on targeted devices.
        :rtype: torch.nn.Module

        Example:

        .. code-block:: python

            # Model & Data preparation
            from torch.utils.data import DataLoader
            from transformers import AutoModelForCausalLM, AutoTokenizer

            from quark.torch.quantization.config.config import QConfig, QLayerConfig, QTensorConfig
            from quark.torch.quantization.config.type import Dtype, ScaleType, RoundType, QSchemeType
            from quark.torch.quantization.observer.observer import PerGroupMinMaxObserver

            from quark.torch import ModelQuantizer

            model = AutoModelForCausalLM.from_pretrained("facebook/opt-125m", torch_dtype="auto")
            model.eval()
            tokenizer = AutoTokenizer.from_pretrained("facebook/opt-125m")

            quant_spec = QTensorConfig(
                dtype=Dtype.uint4,
                observer_cls=PerGroupMinMaxObserver,
                symmetric=False,
                scale_type=ScaleType.float,
                round_method=RoundType.half_even,
                qscheme=QSchemeType.per_group,
                ch_axis=1,
                is_dynamic=False,
                group_size=128
            )
            quant_config = QConfig(global_quant_config=QLayerConfig(weight=quant_spec))

            text = "Hello, how are you?"
            tokenized_outputs = tokenizer(text, return_tensors="pt")
            calib_dataloader = DataLoader(tokenized_outputs['input_ids'])

            quantizer = ModelQuantizer(quant_config)
            quant_model = quantizer.quantize_model(model, calib_dataloader)
        """
        if self.config.quant_flow is QuantFlow.file2file:
            raise ValueError(
                "self.config.quant_flow is QuantFlow.file2file, but quantize_model() operates on an "
                "in-memory model. Use ModelQuantizer.direct_quantize_checkpoint() instead."
            )

        if self.config.quant_flow is QuantFlow.per_block and (
            self.config_verifier.is_all_dynamic
            or self.config_verifier.is_weight_only
            or (self.config_verifier.is_act_dynamic and not self.config_verifier.is_act_contain_scale_per_tensor)
            or self.config.quant_mode is QuantizationMode.fx_graph_mode
        ):
            raise ValueError(
                "self.config.quant_flow is QuantFlow.per_block, but the per-block lazy loader is driven by "
                "the activation calibration forward pass, and this QConfig runs none: it is weight-only, "
                "fully dynamic with no calibrated per-tensor activation scale, or fx_graph_mode. The loader "
                "would silently never fire and the full model would be loaded into memory instead. Note that "
                "dynamic activations are supported when they carry a per-tensor scale to calibrate (nvfp4); "
                "it is having nothing to calibrate that is unsupported."
            )

        # transformers drops the MTP layer of Qwen3.5-like models, which a GGUF export writes like llama.cpp.
        load_dropped_mtp_layer(model, self.config)

        # Step0: Pre quant device check
        self._check_model_device(model)
        # Single-device models without Accelerate offload keep the existing per-block path.
        hf_per_block = False
        if self.config.quant_flow is QuantFlow.per_block:
            from quark.torch.utils.llm.model_preparation import requires_hf_per_block

            hf_per_block = requires_hf_per_block(model)
        if hf_per_block:
            if self.config.algo_config or QUARK_ENABLE_FUNCTIONAL_QUANTIZATION:
                raise ValueError(
                    "HF per-block quantization currently supports eager calibration without advanced algorithms."
                )
            adapter = _prepare_hf_per_block(model)
            # Before preprocessing, which already loads every offloaded block once. This runs before the
            # pre-quantized routing below, so it reads ``exclude`` as given: an offloaded HF-dequantized MXFP4
            # module outside the decoder, which routing would re-route into quantization, is not caught here.
            self._check_hf_nondecoder_modules_resident(model, adapter.paths)
            if (
                any(offload for _, offload in adapter.placements.values())
                and dataloader is not None
                and getattr(dataloader, "batch_size", None) == 1
            ):
                try:
                    batch_count: int | None = len(dataloader)
                except TypeError:
                    # Streaming datasets need not define a length.
                    batch_count = None
                if batch_count is None or batch_count > 1:
                    logger.warning(
                        "HF per-block calibration with batch size 1 runs %s, "
                        "loading CPU-offloaded decoder blocks for every batch. "
                        "Consider increasing the calibration batch size to reduce repeated transfers, "
                        "while leaving enough GPU memory for activations and native model caches.",
                        "one full model forward per batch"
                        if batch_count is None
                        else f"{batch_count} full model forwards",
                    )
            from quark.torch.utils.llm import preprocess_for_quantization

            preprocess_for_quantization(model)
        elif self.config.quant_flow is QuantFlow.per_block and not getattr(model, "_quark_preprocessed", False):
            from quark.torch.utils.llm import preprocess_for_quantization

            # The CLI leaves per_block preprocessing here; library callers that already ran it are not repeated.
            preprocess_for_quantization(model, quant_config=self.config)

        # Auto-route pre-quantized layers (FP8Linear / compressed-tensors / HF-dequantized MXFP4)
        # around Quark based on ``self.config.keep_prequantized_layers``. No-op when the model
        # has no pre-quantized state. It matches layers by ``nn.Linear`` name, so it has to run after the
        # per_block preprocessing above has split fused experts into per-expert linears.
        apply_prequantized_routing(self.config, model)

        # `imatrix_apply` needs its weighted observers in the config before Step1 instantiates them.
        enable_weighted_observers(self.config)

        logger.info(f"Quantizing with the quantization configuration:\n{self.config}")

        # Step1: Prepare quantization model for graph mode and eager mode
        model = self._prepare_model(model)
        remember_rewritten_exclude(self.config)

        if self.config.quant_flow is QuantFlow.per_block and any(
            isinstance(module, FunctionalParameterTarget) for module in model.modules()
        ):
            raise NotImplementedError(
                "QuantFlow.per_block does not support experimental functional parameter quantization: "
                "the lazy loader replaces parameter identities and cannot stream root-level functional "
                "quantizer state. Use QuantFlow.standard, or disable QUARK_ENABLE_FUNCTIONAL_QUANTIZATION "
                "and preprocess the model into quantized modules."
            )
        if {"imatrix", "imatrix_apply"} & {algo.name.lower() for algo in self.config.algo_config or []} and any(
            isinstance(module, FunctionalParameterTarget) for module in model.modules()
        ):
            raise NotImplementedError(
                "imatrix algorithms do not support experimental functional parameter quantization: functional "
                "parameter targets are not modules with a `.weight`, so they would be neither collected nor weighted."
            )

        # A GGUF layer that cannot be encoded (blocks that do not fit, fused experts) fails before the algorithms, which
        # can run for hours.
        self._validate_gguf_modules(model, before_algorithms=True)

        # Step2[optional]: Apply Advanced quant algo such as gptq, awq, qronos ...
        model = self._apply_advanced_quant_algo(model, dataloader)

        # Step3[optional]: Do calibration
        model = self._do_calibration(model, dataloader)

        # Export expects the standard per-expert module layout, while fused experts only
        # exist to batch the calibration and advanced-algorithm work above.
        fused_names = [
            name
            for name, module in model.named_modules(remove_duplicate=False)
            if isinstance(module, QuantFusedExperts)
        ]
        for name in fused_names:
            setattr_recursive(model, name, getattr_recursive(model, name).to_quark_experts())

        # Step4[optional]: Post calib optimization
        model = self._do_post_calib_optimization(model)
        realign_first_stage_block_scales_after_calibration(model)

        # Log warnings in case certain layers use static activation quantization but did not receive
        # calibration samples.
        if (
            QUARK_COUNT_OBSERVED_SAMPLES
            and not self.config_verifier.is_act_dynamic
            and not self.config_verifier.is_weight_only
        ):
            self._check_token_distribution(model, dataloader)

        # Optionally, collect statistics on the quantization errors over the network weights/activations.
        if QUARK_DEBUG is not None:
            log_dir = Path(QUARK_DEBUG)
            log_dir.mkdir(parents=True, exist_ok=True)

            stats: dict[str, Any] = {}
            dataloader = dataloader if not self.config_verifier.is_all_dynamic else None

            with insert_stats_hooks(model, stats, log_dir):
                collect_quantization_statistics(model, dataloader, stats, log_dir)

        # Check the scale of the quantized model.
        if QUARK_CHECK_SCALE:
            check_scale_stats(model, self.config)

        if self._per_block_loader is not None:
            logger.info("Finalizing per-block lazy loader to CPU before returning quantized model.")
            self._per_block_loader.finalize(torch.device("cpu"))
            self._per_block_loader = None
            model.to("cpu")
            clear_memory()

        # Add quant_config to attribute of the quantized model, so that it can be used for export
        model.quant_config = self.config
        # Add a flag to indicate that the model is quantized
        model.quark_quantized = True

        return model

    def direct_quantize_checkpoint(
        self,
        pretrained_model_path: str,
        save_path: str,
        keep_excluded_layers_as_original_model_state: bool = False,
        *legacy_device_args: str | torch.device,
        weight_converters: list[Any] | None = None,
        device: str | torch.device | list[str | torch.device] | None = None,
        presharded_weights: dict[str, int] | None = None,
    ) -> None:
        """
        Quantize model weights by processing each safetensors file independently (file-to-file mode).

        This method provides memory-efficient weight-only quantization by processing safetensors
        files one at a time, without loading the full model into GPU memory. This is particularly
        useful for quantizing very large models that exceed available GPU memory.

        The quantized shards, config and index for the selected checkpoint layout,
        and auxiliary files such as the tokenizer are written to ``save_path``.

        This method sets ``self.config.quant_flow = QuantFlow.file2file`` on entry, regardless
        of the value it was passed in with, so it always reflects which flow actually ran.

        When ``device`` is a list of more than one device, shards are distributed round-robin
        across the devices and processed in parallel using one worker process per device.

        :param str pretrained_model_path: Path to the pretrained model directory
            containing safetensors files.
        :param str save_path: Directory path to save the quantized safetensors files.
        :param bool keep_excluded_layers_as_original_model_state: If ``True``, tensors already
            quantized in the source checkpoint but excluded from Quark quantization retain
            their quantized values. Scale names and metadata may be normalized to Quark's
            format. Defaults to ``False``.
        :param list | None weight_converters: Optional list of ``WeightConverter`` instances
            to transform tensors after precision recovery and before quantization. For example,
            splitting fused ``gate_up_proj`` into separate ``gate_proj`` and ``up_proj``.
            Defaults to ``None``.
        :param str | torch.device | list | None device: Device(s) for tensor operations.
            Pass a single device (e.g., ``"cuda"``, ``"cuda:0"``, ``"cpu"``) for single-device
            mode (the default, ``"cuda"`` when ``None``). Pass a list (e.g.,
            ``["cuda:0", "cuda:1"]``) to distribute shards across those devices and quantize
            them in parallel, one worker process per device.
            Legacy positional callers may still pass ``device`` after
            ``keep_excluded_layers_as_original_model_state``.

        Example:

        .. code-block:: python

            from quark.torch.quantization.config.config import QConfig, QLayerConfig, OCP_MXFP4Spec
            from quark.torch.quantization.weight_convert import Chunk, WeightConverter

            from quark.torch import ModelQuantizer

            weight_spec = OCP_MXFP4Spec(ch_axis=-1, is_dynamic=False).to_quantization_spec()
            quant_config = QConfig(global_quant_config=QLayerConfig(weight=weight_spec))

            weight_converters = [
                WeightConverter(
                    "gate_up_proj.weight",
                    ["gate_proj.weight", "up_proj.weight"],
                    operations=[Chunk(dim=0)],
                ),
            ]

            quantizer = ModelQuantizer(quant_config)
            quantizer.direct_quantize_checkpoint(
                pretrained_model_path="/path/to/model",
                save_path="/path/to/output",
                weight_converters=weight_converters,
                device=["cuda:0", "cuda:1", "cuda:2", "cuda:3"],
            )
        """
        # This flow does not run the imatrix algorithms: without this check they would be silently ignored.
        if {"imatrix", "imatrix_apply"} & {algo.name.lower() for algo in self.config.algo_config or []}:
            raise NotImplementedError(
                "The `imatrix` and `imatrix_apply` algorithms are not supported by `direct_quantize_checkpoint()`; "
                "use `quantize_model()` instead."
            )
        start_time = time.perf_counter()
        # Stamp the flow this call actually performs, so `self.config.quant_flow` reflects
        # reality regardless of what the caller set before calling this method.
        self.config.quant_flow = QuantFlow.file2file
        logger.info(f"File-to-file quantization with the configuration:\n{self.config}")
        if legacy_device_args:
            # Legacy positional device(s) must be forwarded positionally, which forces the
            # leading arguments to be positional as well.
            quantize_model_per_safetensor(
                pretrained_model_path,
                self.config,
                save_path,
                keep_excluded_layers_as_original_model_state,
                *legacy_device_args,
                weight_converters=weight_converters,
                device=device,
                presharded_weights=presharded_weights,
            )
        else:
            quantize_model_per_safetensor(
                pretrained_model_path=pretrained_model_path,
                quant_config=self.config,
                save_path=save_path,
                keep_excluded_layers_as_original_model_state=keep_excluded_layers_as_original_model_state,
                weight_converters=weight_converters,
                device=device,
                presharded_weights=presharded_weights,
            )
        elapsed = time.perf_counter() - start_time
        logger.info(f"File-to-file quantization completed in {elapsed:.2f} seconds. Output saved to {save_path}")

    def _check_model_device(self, model: nn.Module) -> None:
        # using accelerate cause, device can not be cpu or disk, temporarily
        if hasattr(model, "hf_device_map"):
            if not self.multi_device:
                for _, layer_device in model.hf_device_map.items():
                    if layer_device == "cpu" or layer_device == "disk":
                        # TODO: We should handle this for customers.
                        raise MemoryError(
                            "Out of memory. The available GPU memory is insufficient to load the entire model. You can try adding '--multi_device' "
                        )

            self._is_accelerate = True
        else:
            self._is_accelerate = False

    def _generate_complete_config_by_model(
        self,
        model: nn.Module,
        dataloader: DataLoader[torch.Tensor]
        | DataLoader[list[dict[str, torch.Tensor]]]
        | DataLoader[dict[str, torch.Tensor]]
        | DataLoader[list["BatchFeature"]]
        | None,
    ) -> None:
        """
        Generates a complete configuration based on the provided model and dataloader.
        """
        self.config = add_algorithm_config_by_model(model, dataloader, self.config)

    @staticmethod
    @torch.no_grad()
    @profile_scope(ProfileStep.FREEZE_MODEL)
    def freeze(
        model: nn.Module | torch.fx.GraphModule,
        quantize: bool | None = None,
        runtime_options: RuntimeOptions | None = None,
    ) -> nn.Module | torch.fx.GraphModule:
        """
        Freezes the quantized model by replacing ``FakeQuantize`` modules with ``FrozenFakeQuantize`` modules.

        In order to be able to compile a quantized model through ``torch.compile``, this method needs to be applied.

        :param torch.nn.Module model: The neural network model containing quantized layers.
        :param Optional[bool] quantize: Whether to effectively quantize weights, moving away from soft weights that are quantized on the fly to e.g. `QuantLinear.weight` actually holding the fake quantized weights. This can be disabled e.g. if we would like simply to move to use ``FrozenFakeQuantize`` from a model using ``QuantLinear`` that is already holding the fake quantized weights in high-precision. Defaults to ``True`` for PyTorch eager models, and ``False`` for FX graph models.
        :param Optional[RuntimeOptions] runtime_options: Runtime toggles controlling native inference conversion (native linear mode selection, preshuffle, in-place strategy). If provided, native inference conversion is enabled after freeze.

        :return: The modified model with ``FakeQuantize`` modules replaced by ``FrozenFakeQuantize`` modules.
        :rtype: torch.nn.Module
        """
        logger.info("Freeze model start.")
        adapter = getattr(model, "_quark_hf_per_block", None)
        if adapter is not None:
            if runtime_options is not None:
                raise ValueError("HF per-block freeze currently supports eager inference without native conversion.")
            adapter.apply(lambda view: ModelQuantizer.freeze(view, quantize=quantize))
            return model
        # ----replace FakeQuantize to FrozenFakeQuantize --------------
        if QUARK_ENABLE_FUNCTIONAL_QUANTIZATION:
            validate_functional_activation_coverage(model)

        named_modules = dict(model.named_modules(remove_duplicate=False))

        # NOTE: For GraphModules, we disable soft weight quantization as
        # ONNX export expects us to run `QuantMixin.get_quant_weight`, `QuantMixin.get_quant_bias` in order to do pattern matching and add `QuantizeLinear` nodes in the ONNX graph for the weights.
        # This may actually also be required for non-graph models that pass
        # through ONNX export, it should be clarified with Haoliang.
        if isinstance(model, torch.fx.GraphModule):
            if quantize:
                raise ValueError(
                    f"ModelQuantizer.freeze does not quantize the weights when using a model that is a torch.fx.GraphModule, but got quantize={quantize}. Please check your code or open an issue."
                )
            quantize = False
        elif quantize is None:
            quantize = True

        def uses_shared_storage(parameter: torch.Tensor) -> bool:
            return parameter.untyped_storage().nbytes() > parameter.numel() * parameter.element_size()

        # Lists the FakeQuantizeBase names which are modified calling
        # `FakeQuantizeBase.to_frozen_module`.
        frozen_names = []

        quantizer_names = set()
        frozen_functional_parameters: set[str] = set()
        model_parameters = dict(model.named_parameters(remove_duplicate=False))
        # Storages of the weights of GGUF layers. Those layers encode their original weight at each use, so another
        # layer sharing the weight must not write its quantized values into it.
        gguf_weight_storages = {
            module.weight.untyped_storage().data_ptr()
            for module in named_modules.values()
            if isinstance(module, QuantMixin)
            and isinstance(module._weight_quantizer, NonScaledFakeQuantize)
            and module._weight_quantizer.dtype in GGUF_DTYPES
            and not isinstance(module, FunctionalParameterTarget)
        }
        total_modules = len(named_modules)
        logger.info("Freezing quantizers for quantized modules...")

        counter = 0
        last_time = time.time()
        start_time = last_time

        for idx, (name, module) in enumerate(
            tqdm(named_modules.items(), desc="Freezing quantized modules", total=total_modules)
        ):
            current_time = time.time()

            if current_time > last_time + LOG_EVERY_SECONDS:
                last_time = current_time
                GlobalProfiler.log_torch_memory()
                logger.info(f"Elapsed: {current_time - start_time:.2f} s. Frozen layers: {counter}")

            if isinstance(module, QuantMixin):
                # Check if the model has sequential weight or bias quantizer
                # If so, only store the quantizer parameters, not quantize weight and bias.
                has_sequential_weight_quantizer = (
                    isinstance(module.weight_qspec, list)
                    if isinstance(module, FunctionalParameterTarget)
                    else isinstance(module._weight_quantizer, SequentialQuantize)
                )
                has_sequential_bias_quantizer = isinstance(module._bias_quantizer, SequentialQuantize)
                for subname, submodule in module.named_modules():
                    if isinstance(submodule, FakeQuantizeBase):
                        full_name = name + "." + subname
                        quantizer_names.add(full_name)

                        if not submodule.is_dynamic:
                            counter += 1

                            frozen_names.append(full_name)

                            # GGUF block encoders are not idempotent: re-encoding a decoded weight changes the blocks.
                            # A GGUF weight is therefore never replaced by its decoded values: whatever `quantize` is,
                            # the original weight is kept and the frozen quantizer encodes it at each use and at export.
                            is_gguf_quantizer = (
                                isinstance(submodule, NonScaledFakeQuantize) and submodule.dtype in GGUF_DTYPES
                            )

                            if quantize:
                                # Check if this is a pre-quantized model (FP8/INT4)
                                # For pre-quantized models: keep weight in original dtype for memory efficiency
                                # Dequantization happens on-the-fly during forward pass
                                is_prequantized = getattr(module, "is_prequantized", False)

                                if (
                                    "weight_quantizer" in subname
                                    and not is_prequantized
                                    and not has_sequential_weight_quantizer
                                    and not is_gguf_quantizer
                                ):
                                    if isinstance(module, FunctionalParameterTarget):
                                        if module.parameter_name not in frozen_functional_parameters:
                                            parameter = model_parameters.get(module.parameter_name)
                                            if parameter is None:
                                                raise RuntimeError(
                                                    f"Functional quantization target refers to missing parameter "
                                                    f"{module.parameter_name!r}."
                                                )
                                            quantized_weight = module.get_quant_weight(parameter)
                                            if uses_shared_storage(parameter):
                                                parameter.copy_(quantized_weight)
                                            else:
                                                parameter.data = quantized_weight
                                            del quantized_weight
                                            frozen_functional_parameters.add(module.parameter_name)
                                    else:
                                        # Normal models: store fake-quantized weight.
                                        quantized_weight = module.get_quant_weight(module.weight)
                                        if module.weight.untyped_storage().data_ptr() in gguf_weight_storages:
                                            # Shared with a GGUF layer, which needs the original weight: this layer
                                            # gets its own copy.
                                            module.weight = nn.Parameter(
                                                quantized_weight, requires_grad=module.weight.requires_grad
                                            )
                                        elif uses_shared_storage(module.weight):
                                            module.weight.copy_(quantized_weight)
                                        else:
                                            module.weight.data = quantized_weight
                                        del quantized_weight
                                elif (
                                    "bias_quantizer" in subname
                                    and module.bias is not None
                                    and not has_sequential_bias_quantizer
                                ):
                                    quantized_bias = module.get_quant_bias(module.bias)
                                    if uses_shared_storage(module.bias):
                                        module.bias.copy_(quantized_bias)
                                    else:
                                        module.bias.data = quantized_bias
                                    del quantized_bias

                            frozen_quantized_module = submodule.to_frozen_module(
                                frozen_params=False if is_gguf_quantizer else quantize
                            )

                            setattr_recursive(model, full_name, frozen_quantized_module)

            # TODO: Remove once ROCm 7.2 support is dropped.
            if (
                torch.cuda.is_available()
                and torch.version.hip is not None
                and torch.version.hip.startswith("7.2")
                and counter % 500 == 0
            ):
                # Workaround for segfaults: https://github.com/ROCm/rocm-systems/issues/5071
                # The patch https://github.com/ROCm/rocm-systems/pull/4066 is part of ROCm 7.14.
                torch.cuda.synchronize()

        # ----if model is quantized in fx.graph mode--------------
        if isinstance(model, torch.fx.GraphModule):
            # The graph may have `ScaledFakeQuantize` that are not leafs of
            # of `QuantMixin`, specifically the case for activation quantization.
            # See e.g. the test `test_pixel_shuffle_annotation`.
            for name, module in named_modules.items():
                if isinstance(module, FakeQuantizeBase) and name not in quantizer_names:
                    quantizer_names.add(name)

                    if not module.is_dynamic:
                        frozen_quantized_module = module.to_frozen_module(frozen_params=False)
                        setattr_recursive(model, name, frozen_quantized_module)
                        frozen_names.append(name)

            model = model.freeze_model()
            assert isinstance(model, torch.fx.GraphModule)
            model = post_quant_optimize(model=model, hw_constrain=True)  # TODO pass argument

        for module in model.modules():
            if isinstance(module, FunctionalParameterTarget):
                module.is_frozen = True

        if len(frozen_names) > 0:
            frozen_names = "\n- ".join(frozen_names)  # type: ignore
            logger.debug(f"Converted to frozen quantizers: \n- {frozen_names}")

        # Clear cache after freeze to release any remaining memory
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if runtime_options is not None:
            logger.info("Freeze: enabling native inference layers (direct from quantized linears)...")
            enable_native_inference(model, runtime_options=runtime_options)

        logger.info("Freeze model end.")
        return model

    def _check_hf_nondecoder_modules_resident(self, model: nn.Module, decoder_paths: list[str]) -> None:
        """Reject quantized modules outside the decoder blocks whose weights are offloaded.

        Only decoder blocks are loaded on demand, so every other quantized module must keep its weights.
        """
        _, quantized_names = resolve_model_layer_setup(model, self.config)
        for name in quantized_names:
            if any(name == path or name.startswith(path + ".") for path in decoder_paths):
                continue
            weight = getattr(model.get_submodule(name), "weight", None)
            if isinstance(weight, torch.Tensor) and weight.is_meta:
                raise ValueError(
                    f"HF per-block quantization requires quantized modules outside the decoder to be resident: {name}."
                )

    @profile_scope(ProfileStep.MODEL_PREPARATION)
    def _prepare_model(self, model: nn.Module) -> nn.Module:
        if self.config.quant_mode is QuantizationMode.eager_mode:
            functional_config = copy.deepcopy(self.config) if QUARK_ENABLE_FUNCTIONAL_QUANTIZATION else None
            adapter = getattr(model, "_quark_hf_per_block", None)
            if adapter is None:
                model = process_model_transformation(model, self.config)
            else:
                # Preserve the standard traversal order using names only;
                # retaining original modules here would keep old weights alive.
                excluded_names, _ = resolve_model_layer_setup(model, self.config)

                def prepare_block(view: nn.Module) -> None:
                    # Transformation expands exclusion patterns to exact names
                    # in-place. Each block must see the same original patterns.
                    block_config = copy.deepcopy(self.config)
                    process_model_transformation(view, block_config)

                adapter.apply(prepare_block)
                # Block views lack ``generate``, so post-RoPE KV cache quantization
                # is attached once to the original model after all blocks transform.
                _setup_cache_based_kv_quantization_post_quantization(model, self.config, {})
                self.config.exclude = excluded_names
            if functional_config is not None:
                prepare_functional_quantization(model, functional_config)
            # Cache the shared-layer mapping (built inside process_model_transformation)
            # so we can reuse it in _calibrate_all_params for scale sync.
            if self.config.shared_scale_groups:
                self._shared_layer_mapping = build_shared_layer_mapping(model, self.config.shared_scale_groups)
                named_modules = dict(model.named_modules())
                functional_shared_targets = [
                    name
                    for name in self._shared_layer_mapping
                    if isinstance(named_modules.get(name), FunctionalParameterTarget)
                ]
                if functional_shared_targets:
                    raise NotImplementedError(
                        "shared_scale_groups does not yet support functional nn.Parameter targets; "
                        f"matched {functional_shared_targets}."
                    )
            return model
        elif self.config.quant_mode is QuantizationMode.fx_graph_mode:
            # Quantization with torch.fx does not support some quantization config and some FX graphs.
            # This raises an error if the config / model used are not supported.
            check_supported_model_and_config(model, self.config)  # type: ignore [arg-type]

            return prepare_quant_model(model, self.config).eval()  # type: ignore [arg-type]

    @profile_scope(ProfileStep.ADVANCED_ALGORITHMS)
    def _apply_advanced_quant_algo(
        self,
        model: nn.Module,
        dataloader: DataLoader[torch.Tensor]
        | DataLoader[list[dict[str, torch.Tensor]]]
        | DataLoader[dict[str, torch.Tensor]]
        | DataLoader[list["BatchFeature"]]
        | None = None,
    ) -> nn.Module:
        return apply_advanced_quant_algo(model, self.config, self._is_accelerate, dataloader)

    def _validate_gguf_modules(self, model: nn.Module, before_algorithms: bool = False) -> None:
        """Reject layers whose input dimension cannot be split into whole GGUF blocks, and layers of a format that
        needs an importance matrix (``gguf_iq2_xxs``, ``gguf_iq2_xs``) without one.

        A GGUF format encodes each weight row in blocks of a fixed size along ``in_features`` (32, or 256 for the
        K-quants), e.g. ``down_proj`` with ``intermediate_size=29568`` cannot be encoded in ``gguf_q4_k``.

        Without this check, ``quantize_model`` still succeeds and the error is only raised later, inside the GGUF
        kernel, at the first forward of the layer (evaluation or export), and that error does not name the layer.
        ``quantize_model`` checks the layers before the algorithms, which can run for hours, with
        ``before_algorithms=True``, and again at its end, so the error names the layer and the user can exclude it or
        give it a format with a smaller block size. The tied weights and the importance matrix are checked at the end
        only: ``rotation`` unties the embedding, and ``imatrix_apply`` and GPTQ provide the importance matrix, which,
        like ``llama-quantize``, those formats need to encode.
        """
        embedding_dtypes = gguf_embedding_dtypes(model)
        modules = [
            m for algo in self.config.algo_config or [] for m in getattr(algo, "inside_layer_modules", None) or []
        ]
        packed_experts = any(module.endswith("experts.gate_up_proj") for module in modules)
        for name, module in model.named_modules():
            if not isinstance(module, QuantMixin):
                continue
            weight_quantizer = module._weight_quantizer
            if not isinstance(weight_quantizer, NonScaledFakeQuantize) or weight_quantizer.dtype not in GGUF_DTYPES:
                continue
            if isinstance(module, FunctionalParameterTarget):
                # The imatrix algorithms and the GGUF export read the weight and its input channels from a module.
                raise NotImplementedError(
                    f"`{name}` quantizes the parameter `{module.parameter_name}` to {weight_quantizer.dtype.value} "
                    "through experimental functional parameter quantization, which the GGUF formats do not support. "
                    "Disable QUARK_ENABLE_FUNCTIONAL_QUANTIZATION, or assign this parameter another format."
                )
            # Only the packed experts that the GPTQ family keeps are refused: the fused experts of a `transformers` 5
            # checkpoint (e.g. Qwen3.6-35B-A3B) are also batched modules, and the GGUF fake quantization and export
            # encode them per expert, so they must stay quantizable for the other algorithms.
            if packed_experts and isinstance(module, QuantBatchedExpertLinear):
                raise ValueError(
                    f"Layer '{name}' holds MoE experts fused into one weight (the GPTQ family keeps them packed), "
                    "which the GGUF formats do not support. Set QUARK_UNFUSED_MOE_ALGO=1, or give the experts another "
                    "format through `layer_quant_config`."
                )
            block_size = weight_quantizer.dtype.to_block_size()
            # The logical input width: the stored weight of a pre-quantized layer may be packed.
            in_features = getattr(module, "in_features", None) or module.weight.shape[-1]
            if in_features % block_size != 0:
                raise ValueError(
                    f"Layer '{name}' has in_features={in_features}, which is not a multiple of the "
                    f"{weight_quantizer.dtype.value} block size {block_size}. Exclude the layer or assign it a "
                    f"format with a smaller block size through `layer_quant_config`."
                )
            if before_algorithms:
                continue
            # The GGUF file stores a weight shared with an embedding once, as `token_embd`, in the embedding's format.
            tied_embedding_dtype = embedding_dtypes.get(id(getattr(module, "weight", None)))
            if tied_embedding_dtype is not None and tied_embedding_dtype != weight_quantizer.dtype:
                raise ValueError(
                    f"Layer '{name}' uses {weight_quantizer.dtype.value} but its weight is tied to an embedding quantized "
                    f"to {tied_embedding_dtype.value}. The exported GGUF file stores the shared weight once, as "
                    "`token_embd`, in the embedding's format, so both must use the same format: assign it the "
                    "embedding's format through `layer_quant_config`, or exclude it."
                )
            gguf_format = get_gguf_format(weight_quantizer.dtype.value.removeprefix("gguf_"))
            if gguf_format.requires_importance and weight_quantizer.observer.importance is None:
                raise ValueError(
                    f"Layer '{name}' uses {weight_quantizer.dtype.value}, which, like in llama.cpp, needs an importance "
                    "matrix, but none was given. Configure the `imatrix_apply` algorithm with an imatrix that covers "
                    "this layer, quantize it with GPTQ if it is in a decoder layer (GPTQ weights it by its Hessian), or "
                    "assign it another format through `layer_quant_config`."
                )

    def _check_token_distribution(
        self,
        model: nn.Module,
        dataloader: DataLoader[torch.Tensor]
        | DataLoader[list[dict[str, torch.Tensor]]]
        | DataLoader[dict[str, torch.Tensor]]
        | DataLoader[list["BatchFeature"]],
    ) -> None:
        """
        A helper function that warns when a MoE module
        received 0 token throughout the calibration process.
        """
        if not (0.0 <= TOKEN_DISTRIBUTION_THRESHOLD <= 1.0):
            raise ValueError(
                f"QUARK_TOKEN_DISTRIBUTION_THRESHOLD must be in [0.0, 1.0], got {TOKEN_DISTRIBUTION_THRESHOLD}."
            )
        total_token_count = count_calibration_tokens(dataloader)
        if total_token_count == 0:
            logger.warning("No tokens found in calibration dataset. Skipping token distribution check.")
            return

        # Get the observer token count for each module
        token_counts: Counter[str] = Counter()
        for name, module in model.named_modules():
            if isinstance(module, ScaledFakeQuantize):
                if ("_input_quantizer" in name or "_output_quantizer" in name) and not module.observer.is_dynamic:
                    short_name = name.replace("._input_quantizer", "").replace("._output_quantizer", "")
                    token_counts[short_name] = module.observer._num_observed_tokens

        # Track MoE experts with zero tokens for special warning
        moe_experts_zero_tokens: list[str] = []
        for module_name, token_count in token_counts.items():
            # Check if this is a MoE expert module
            is_moe_expert = "expert" in module_name.lower()

            if is_moe_expert and token_count == 0:
                moe_experts_zero_tokens.append(module_name)
            elif (token_count / float(total_token_count)) <= TOKEN_DISTRIBUTION_THRESHOLD:
                logger.warning(
                    f"The module: {module_name} "
                    f"received {token_count} tokens less than {TOKEN_DISTRIBUTION_THRESHOLD * 100:.1f}% "
                    f"of all {total_token_count} calibration tokens."
                )

        # Emit warning for MoE experts with incomplete coverage
        if moe_experts_zero_tokens:
            experts = moe_experts_zero_tokens[:10]
            more = f"  ... and {len(moe_experts_zero_tokens) - 10} more\n" if len(moe_experts_zero_tokens) > 10 else ""
            logger.warning(
                f"\nMoE EXPERT COVERAGE WARNING: {len(moe_experts_zero_tokens)} MoE expert(s) received 0 tokens during calibration.\n"
                f"Affected experts: {', '.join(experts)}.\n{more}"
                f"This may result in wrong quantization parameters (scale, etc.) for activations and degraded end-to-end performance.\n"
                f"Strongly consider using a larger or more diverse calibration dataset."
            )

        # Output the tokens distribution if enabled.
        if QUARK_TOKENS_DISTRIBUTION_PATH:
            token_stats = {
                "total_token_count": total_token_count,
                "token_counts": dict(token_counts),
                "threshold": TOKEN_DISTRIBUTION_THRESHOLD,
            }

            timestamp = int(time.time())
            filename = f"tokens_distribution_{timestamp}.json"
            try:
                with open(os.path.join(QUARK_TOKENS_DISTRIBUTION_PATH, filename), "w", encoding="utf-8") as f:
                    json.dump(token_stats, f, indent=2, ensure_ascii=False)
                logger.info(f"Token distribution statistics saved to {filename}")
            except Exception as e:
                logger.error(f"Failed to save token distribution statistics: {e}")

    # when using multi_device, you must add it here or offload will fail.
    # The gpu memory used for gradients cannot be cleaned up by torch.cuda.empty_cache()
    @torch.no_grad()
    @profile_scope(ProfileStep.CALIBRATION)
    def _do_calibration(
        self,
        model: nn.Module,
        dataloader: DataLoader[torch.Tensor]
        | DataLoader[list[dict[str, torch.Tensor]]]
        | DataLoader[dict[str, torch.Tensor]]
        | DataLoader[list["BatchFeature"]]
        | None = None,
    ) -> nn.Module:
        # just calib, turn off quantize
        if self.config_verifier.is_all_dynamic:  # TODO: to be deperated
            logger.info("Dynamic quantization, no calibration.")
        elif self.config_verifier.is_weight_only or (
            self.config_verifier.is_act_dynamic and not self.config_verifier.is_act_contain_scale_per_tensor
        ):
            logger.info("Weight calibration start.")
            for module in model.modules():
                if isinstance(module, ScaledFakeQuantize):
                    module.enable_observer()
                    module.disable_fake_quant()

            # Simply run through the observers to set min_val, max_val, scale and zero_point buffers for the weight and bias.
            self._calibrate_all_params(model)
            logger.info("Weight calibration end.")
        else:
            logger.info("Calibration start.")
            if dataloader is None:
                raise ValueError(
                    f"A dataloader is required for static activation calibration. Got dataloader={dataloader}."
                )

            target_device: torch.device | None = None
            # HF-dispatched models keep their accelerate placement; only the lazy loader needs one device.
            if self.config.quant_flow is QuantFlow.per_block and not hasattr(model, "_quark_hf_per_block"):
                _reject_multi_device_placement(model)
                target_device = _infer_calibration_device(dataloader)

            for module in model.modules():
                if isinstance(module, ScaledFakeQuantize):
                    module.enable_observer()
                    module.disable_fake_quant()

            # Calibrate all weights and biases by iterating through named_modules.
            # Disable observers for weight and bias quantizers after calibration
            if self.config.quant_mode is QuantizationMode.eager_mode:
                # as for fx graph mode: QuantizedConvBatchNorm2d, must perform calib during forward
                logger.info("Calibrating all weights and biases...")
                if target_device is None:
                    self._calibrate_all_params(model)
                else:
                    self._calibrate_all_params(model, target_device=target_device)
                for module in model.modules():
                    if isinstance(module, QuantMixin):
                        quantizers_to_disable = [module._weight_quantizer, module._bias_quantizer]
                        if isinstance(module, FunctionalParameterTarget):
                            quantizers_to_disable.extend(module.selector_weight_quantizers.values())
                        for quantizer in quantizers_to_disable:
                            if quantizer is None:
                                continue
                            # Only a `SequentialQuantize` holds several quantizers; a `NonScaledFakeQuantize`
                            # (MX, BFP16, GGUF) is a single one.
                            quantizers = quantizer if isinstance(quantizer, SequentialQuantize) else [quantizer]
                            for q in quantizers:
                                if isinstance(q, ScaledFakeQuantize):
                                    q.disable_observer()
                if self.config.quant_flow is QuantFlow.per_block and not hasattr(model, "_quark_hf_per_block"):
                    model_dir = getattr(getattr(model, "config", None), "_name_or_path", None)
                    if model_dir is None:
                        raise ValueError(
                            "quant_flow=QuantFlow.per_block requires model.config._name_or_path from from_pretrained()."
                        )

                    assert target_device is not None
                    logger.info("Installing per-block lazy loader on %s before activation calibration.", target_device)
                    loader = PerBlockLazyLoader(
                        model,
                        model_dir,
                        target_device=target_device,
                        n_gpu_blocks=self.config.gpu_resident_blocks,
                        # Advanced algorithms edit weights in place before calibration, so the
                        # model no longer matches the checkpoint that disk streaming reads from.
                        weights_modified_in_memory=bool(self.config.algo_config),
                        # Lets the per-block progress line say which batch it belongs to.
                        n_batches=len(dataloader) if hasattr(dataloader, "__len__") else 0,
                    )
                    clear_memory()
                    if not loader.patched:
                        raise RuntimeError("Failed to initialize per-block lazy loader.")
                    self._per_block_loader = loader
                logger.info("Running forward pass calibration for activations...")
            elif self.config.quant_mode is QuantizationMode.fx_graph_mode:
                logger.info("Calibrating for fx graph model...")

            # Forward pass calibration (mainly for activations)
            with torch.no_grad():
                for data in tqdm(dataloader, desc="Calibrating activations"):
                    if isinstance(data, dict):  # pragma: no cover
                        model(**data)
                    elif is_transformers_available() and isinstance(data, BatchFeature):  # pragma: no cover
                        _ = model(**data)
                    else:
                        model(data)

            clear_memory()
            logger.info("Calibration end.")

        self._validate_gguf_modules(model)
        logger.info("Model quantization has been completed.")

        # step5[optional]: do evaluation, turn on quantize

        # Some algorithms handle the quantization of weights, bypassing the attached quantizers.
        override_weight_quantizers = False
        if self.config.algo_config is not None:
            for algo_config in self.config.algo_config:
                if algo_config.name.lower() in ["gptq", "gptaq", "qronos"] and not algo_config.static_groups:  # type: ignore
                    override_weight_quantizers = True
                    break

        if override_weight_quantizers:
            logger.warning(
                f"The algorithm configuration {self.config.algo_config} with dynamic groups setting (static_groups=false) do not support FakeQuantize for export. "
                f"Turn off FakeQuantize for weight while keeping FakeQuantize enabled for activation to run evaluations. "
                f"The weights in a GGUF format keep it: they are encoded at each use, also for export."
            )
            named_modules = dict(model.named_modules(remove_duplicate=False))
            for _, module in tqdm(named_modules.items(), desc="Disabling weight quantizers"):
                if isinstance(module, QuantMixin):
                    # A GGUF weight is encoded by its quantizer at each use, whatever `static_groups` is: after GPTQ
                    # the layer holds the float weight that encodes into GPTQ's blocks, so its quantizer is turned on,
                    # as with static groups.
                    if (gguf_quantizer := gguf_weight_quantizer(module)) is not None:
                        gguf_quantizer.enable_fake_quant()
                    elif module._weight_quantizer is not None:
                        enable_or_disable_quantizer(module._weight_quantizer, enable=False)

                    if module._input_quantizer is not None:
                        enable_or_disable_quantizer(module._input_quantizer, enable=True)

                    if module._output_quantizer is not None:
                        enable_or_disable_quantizer(module._output_quantizer, enable=True)
        else:
            for name, module in model.named_modules():
                if isinstance(module, ScaledFakeQuantize):
                    if module.is_dynamic and not (
                        module.is_scale_quant and module.qscheme == QSchemeType.per_tensor
                    ):  # For dynamic quantization, observer should be enable and update qparam every time.
                        module.enable_observer()
                        module.enable_fake_quant()
                    else:
                        module.disable_observer()
                        module.enable_fake_quant()
                elif isinstance(module, NonScaledFakeQuantize):
                    module.enable_fake_quant()
        return model

    def _calibrate_all_params(self, model: nn.Module, target_device: torch.device | None = None) -> None:
        adapter = getattr(model, "_quark_hf_per_block", None)
        if adapter is not None:
            adapter.apply(self._calibrate_all_params)
            return
        named_modules = dict(model.named_modules(remove_duplicate=False))
        model_parameters = dict(model.named_parameters(remove_duplicate=False))

        counter = 0
        last_time = time.time()
        start_time = last_time
        for name, module in tqdm(named_modules.items(), desc="Calibrating all params"):
            current_time = time.time()

            if current_time > last_time + LOG_EVERY_SECONDS:
                last_time = current_time
                GlobalProfiler.log_torch_memory()
                logger.info(f"Elapsed: {current_time - start_time:.2f} s. Quantized layers: {counter}")

            if isinstance(module, QuantMixin):
                if isinstance(module, FunctionalParameterTarget) and module.selector_weight_quantizers:
                    parameter = model_parameters.get(module.parameter_name)
                    if parameter is None:
                        raise RuntimeError(
                            f"Functional quantization target refers to missing parameter {module.parameter_name!r}."
                        )
                    module.calibrate_selector_weights(parameter)
                    counter += 1
                    torch.cuda.empty_cache()
                    continue

                # Calibrate weight
                if module._weight_quantizer is not None and isinstance(
                    module._weight_quantizer, ScaledFakeQuantize | SequentialQuantize
                ):
                    weight_quantizers: list[ScaledFakeQuantize] | SequentialQuantize = (
                        [module._weight_quantizer]
                        if isinstance(module._weight_quantizer, ScaledFakeQuantize)
                        else module._weight_quantizer
                    )

                    # Check if weight has already been calibrated (scale != 1 indicates calibrated)
                    is_not_calibrated = all(hasattr(quantizer, "scale") for quantizer in weight_quantizers) and all(
                        quantizer.scale.numel() == 1 and quantizer.scale.item() == 1 for quantizer in weight_quantizers
                    )

                    if is_not_calibrated:
                        counter += 1

                        # Trigger calibration by calling get_quant_weight
                        if isinstance(module, FunctionalParameterTarget):
                            parameter = model_parameters.get(module.parameter_name)
                            if parameter is None:
                                raise RuntimeError(
                                    f"Functional quantization target refers to missing parameter {module.parameter_name!r}."
                                )
                            if parameter.ndim <= 2:
                                _ = module.get_quant_weight(parameter)
                        elif module.weight is not None and module.weight.device == torch.device("meta"):
                            # Offloaded model: get weight from hook
                            weight_data = module._hf_hook.weights_map["weight"].data
                            _ = module.get_quant_weight(weight_data.to(module._hf_hook.execution_device))
                            del weight_data
                        elif module.weight is not None:
                            # Other QuantMixin types require weight parameter
                            if target_device is None:
                                _ = module.get_quant_weight(module.weight)
                            else:
                                with _calibration_tensor_on_device(
                                    module.weight,
                                    (module._weight_quantizer, getattr(module, "_weight_quantizer_inv", None)),
                                    target_device,
                                ) as weight:
                                    quantized_weight = module.get_quant_weight(weight)
                                    del quantized_weight
                                    del weight

                # Calibrate bias
                if module._bias_quantizer is not None and isinstance(
                    module._bias_quantizer, ScaledFakeQuantize | SequentialQuantize
                ):
                    bias_quantizers: list[ScaledFakeQuantize] | SequentialQuantize = (
                        [module._bias_quantizer]
                        if isinstance(module._bias_quantizer, ScaledFakeQuantize)
                        else module._bias_quantizer
                    )

                    is_not_calibrated = all(hasattr(quantizer, "scale") for quantizer in bias_quantizers) and all(
                        quantizer.scale.numel() == 1 and quantizer.scale.item() == 1 for quantizer in bias_quantizers
                    )

                    if is_not_calibrated:
                        counter += 1

                        if module.bias is not None and module.bias.device == torch.device("meta"):
                            bias_data = module._hf_hook.weights_map["bias"].data
                            _ = module.get_quant_bias(bias_data.to(module._hf_hook.execution_device))
                            del bias_data
                        elif module.bias is not None:
                            if target_device is None:
                                _ = module.get_quant_bias(module.bias)
                            else:
                                with _calibration_tensor_on_device(
                                    module.bias, (module._bias_quantizer,), target_device
                                ) as bias:
                                    quantized_bias = module.get_quant_bias(bias)
                                    del quantized_bias
                                    del bias

                torch.cuda.empty_cache()

        # After all weights have been observed, synchronise scale/zero_point
        # buffers for layers that share an observer (shared_scale_groups).
        # Earlier layers in a shared group may hold stale values because the
        # observer had not yet seen all sibling weights when they were calibrated.
        if self._shared_layer_mapping:
            sync_shared_scales(model, self._shared_layer_mapping)
        _rank_imatrix_scales_at_deployed_global_scales(model, target_device)

        clear_memory()

    def _do_post_calib_optimization(self, model: nn.Module) -> nn.Module:
        """
        In some case:
            1. After calibration: get weight, activation and bias scale
            2. Some hw constrain need let: bias_scale = weight_scale * act_scale
        After calibration, we need to do some optimization, and then perform QAT/export.
        """
        adapter = getattr(model, "_quark_hf_per_block", None)
        if adapter is not None:
            adapter.apply(self._do_post_calib_optimization, state_only=True)
            return model
        if self.config.quant_mode is QuantizationMode.eager_mode:
            # remain this API TODO
            assert isinstance(model, nn.Module)
            if self.config.sync_moe_expert_input_amax:
                synchronized_count = sync_moe_expert_input_quantizer_qparams(model)
                synchronized_count += sync_functional_moe_input_quantizer_qparams(model)
                if synchronized_count > 0:
                    logger.info(
                        "Synchronized MoE expert input amax across %d quantizers.",
                        synchronized_count,
                    )
            return model
        elif self.config.quant_mode is QuantizationMode.fx_graph_mode:
            """
            In calibration: observer will record tensor's distribution. Scale and ZP will be calculated.
            In some hardware constrain case.
                e.g. b_scale = w_scale * a_scale  (we need to modify bias_scale after calibration)
            """
            assert isinstance(model, torch.fx.GraphModule)
            model = post_calib_optimize(model)
        return model  # type: ignore[no-any-return]


def get_name_and_info(model_info: dict[str, Any], parent_key: str = "") -> Iterable[tuple[str, dict[str, Any]]]:
    for key, value in model_info.items():
        new_key = f"{parent_key}.{key}" if parent_key else key
        if isinstance(value, dict):
            if value.get("type", None) is not None and value.get("weight", None) is not None:
                yield new_key, value
            else:
                yield from get_name_and_info(value, new_key)
        else:
            continue


# TODO: This function is only used in load_params, add support for SequentialQuantize later
def from_float_and_dict(
    float_module: nn.Module,
    quant_info: dict[str, Any],
    param_dict: dict[str, torch.Tensor],
    layer_name: str,
    compressed: bool = False,
    reorder: bool = True,
) -> nn.Module:
    input_tensors = None
    quant_params: dict[str, torch.Tensor | None] = {}
    if quant_info.get("input_quant") is not None:
        input_tensors = QTensorConfig.from_dict(quant_info["input_quant"])

        if input_tensors is not None and not input_tensors.is_dynamic:
            quant_params["input_scale"] = param_dict[layer_name + ".input_scale"]  # pragma: no cover
            quant_params["input_zero_point"] = param_dict[layer_name + ".input_zero_point"]  # pragma: no cover

    output_tensors = None
    if quant_info.get("output_quant") is not None:
        output_tensors = QTensorConfig.from_dict(quant_info["output_quant"])

        if output_tensors is not None and not output_tensors.is_dynamic:
            quant_params["output_scale"] = param_dict[layer_name + ".output_scale"]
            quant_params["output_zero_point"] = param_dict[layer_name + ".output_zero_point"]

    weight_qspec: QTensorConfig | None = None
    weight_key = quant_info.get("weight")
    if weight_key is None:
        raise KeyError("Missing 'weight' in quant_info")
    weight_tensor = param_dict[weight_key]
    if quant_info.get("weight_quant") is not None:
        weight_qspec = QTensorConfig.from_dict(quant_info["weight_quant"])
        weight_scale = param_dict[layer_name + ".weight_scale"]
        weight_zero_point = param_dict[layer_name + ".weight_zero_point"]
        if compressed:
            if not isinstance(weight_qspec, QTensorConfig):
                raise TypeError(
                    f"weight_qspec must be a QTensorConfig instance, got {type(weight_qspec).__name__}. "
                    "The quantization config JSON may be corrupted."
                )
            if not isinstance(weight_qspec.qscheme, QSchemeType):
                raise TypeError(
                    f"weight_qspec.qscheme must be a QSchemeType instance, got {type(weight_qspec.qscheme).__name__}."
                )
            if not isinstance(weight_qspec.dtype, Dtype):
                raise TypeError(
                    f"weight_qspec.dtype must be a Dtype instance, got {type(weight_qspec.dtype).__name__}."
                )
            pack_method = create_pack_method(qscheme=weight_qspec.qscheme.value, dtype=weight_qspec.dtype.value)
            weight_tensor = pack_method.unpack(
                weight_tensor,
                reorder,
                **({"origin_packed_axis_size": weight_scale.shape[-1]} if weight_scale.shape != torch.Size([]) else {}),
            )

            weight_tensor = quark.torch.kernel.dequantize(  # type: ignore[attr-defined]
                weight_qspec.dtype.value,
                weight_tensor,
                weight_scale,
                weight_zero_point,
                weight_qspec.ch_axis,
                weight_qspec.group_size,
                weight_qspec.qscheme.value,
            )

        quant_params["weight_scale"] = weight_scale
        quant_params["weight_zero_point"] = weight_zero_point

    module_config = QLayerConfig(input_tensors=input_tensors, output_tensors=output_tensors, weight=weight_qspec)

    bias_tensor = None
    bias_key = quant_info.get("bias")
    bias_tensor = param_dict[bias_key] if bias_key is not None else None

    # Embeddings exported with their quantizers applied in `forward` are rebuilt that way; without the key (legacy
    # embeddings and exports predating it) the plain-lookup behaviour is kept.
    from_float_kwargs: dict[str, Any] = {}
    if quant_info.get("quantize_in_forward", False):
        from_float_kwargs["quantize_in_forward"] = True

    quant_module: nn.Module
    if quant_info["type"] in QUARK_QUANT_OPS:
        quant_module = QUARK_QUANT_OPS[quant_info["type"]].from_float(
            float_module,
            module_config,
            reload=True,
            weight_tensor=weight_tensor,
            bias_tensor=bias_tensor,
            **from_float_kwargs,
        )
    else:
        raise ValueError(f"The type {quant_info['type']} dose not support in Quark now!")
    quant_module.load_quant_params(quant_params)
    return quant_module


# TODO: add support for SequentialQuantize later
# TODO: better `reorder` doc
# TODO: Consider deprecating this - is anybody really using it?
@log_errors
def load_params(
    model: nn.Module | None = None,
    json_path: str = "",
    safetensors_path: str = "",
    pth_path: str = "",
    quant_mode: QuantizationMode = QuantizationMode.eager_mode,
    compressed: bool = False,
    reorder: bool = True,
) -> nn.Module:
    """
    Instantiates a quantized model from saved model files, which is generated from the :py:func:`quark.torch.export.api.save_params` function.

    :param torch.nn.Module model: The original Pytorch model.
    :param str json_path: The path of the saved json file. Only available for eager mode quantization.
    :param str safetensors_path: The path of the saved safetensors file. Only available for eager mode quantization.
    :param str pth_path: The path of the saved ``.pth`` file. Only available for ``fx_graph`` mode quantization.
    :param QuantizationMode quant_mode: The quantization mode. The choice includes ``"QuantizationMode.eager_mode"`` and ``"QuantizationMode.fx_graph_mode"``. Default is ``"QuantizationMode.eager_mode"``.
    :param bool compressed: Whether the quantized model to load is stored using its compressed data type, or in a "fake quantized" format (QDQ).
    :param bool reorder: Reorder.

    :return: The reloaded quantized version of the input model.
    :rtype: torch.nn.Module

    Examples:

    .. code-block:: python

        # eager mode:
        from quark.torch import load_params
        model = load_params(model, json_path=json_path, safetensors_path=safetensors_path)

    .. code-block:: python

        # fx_graph mode:
        from quark.torch.quantization.api import load_params
        model = load_params(pth_path=model_file_path, quant_mode=QuantizationMode.fx_graph_mode)

    Note:
        This function does not support dynamic quantization for now.
    """

    if quant_mode is QuantizationMode.eager_mode:
        if not is_safetensors_available():
            raise ImportError(
                "The function `load_params` with `quant_mode=QuantizationMode.eager_mode` requires the package `safetensors` to be installed, but it was not found. Please install `safetensors`."
            )

        if model is None:
            raise ValueError("Model should not be none if loading eager_mode quantized model")
        if json_path == "" or safetensors_path == "":
            raise ValueError("Json_path and safetensors_path should not be empty if loading eager_mode quantized model")
        # load model structure and parameters
        with open(json_path) as file:
            model_dict = json.load(file)
        params_dict = load_file(safetensors_path)

        # verify exported model and float model have the same configuration
        model_config = model_dict["config"]
        if model_config:
            float_model_config: dict[str, Any] = {}
            if hasattr(model.config, "to_diff_dict"):
                float_model_config = model.config.to_diff_dict()
            elif hasattr(model.config, "items"):
                float_model_config = dict(model.config.items())

            if not deep_compare(model_config, float_model_config):
                raise RuntimeError("Exported model and float model are not the same model!")
        # assert ((json.dumps(model_config) == json.dumps(float_model_config)),
        #         "Exported model and float model are not the same model!")

        logger.info("In-place OPs replacement start.")
        for name, module_info in get_name_and_info(model_dict["structure"]):
            float_module = getattr_recursive(model, name)
            if module_info["type"] in QUARK_QUANT_OPS:
                module = from_float_and_dict(
                    float_module, module_info, params_dict, layer_name=name, compressed=compressed, reorder=reorder
                )
                setattr_recursive(model, name, module)
            else:
                device = float_module.weight.device
                weight_key = module_info.get("weight")
                if weight_key is not None:
                    float_module.weight.data = params_dict[weight_key].to(device)

                bias_key = module_info.get("bias")
                if bias_key is not None:
                    float_module.bias.data = params_dict[bias_key].to(device)

        # Convert to relevant quantizers to `FrozenScaledFakeQuantize`. This essentially removes the observers from weight quantizers. We disable running quantization, as loaded weights are already quantized.
        model = ModelQuantizer.freeze(model, quantize=False)

        logger.info("In-place OPs replacement end.")
    elif quant_mode is QuantizationMode.fx_graph_mode:
        if pth_path == "":
            raise ValueError("Pth_path should not be empty if loading eager_mode quantized model")
        loaded_quantized_ep = torch.export.load(pth_path)
        model = loaded_quantized_ep.module()

    return model
