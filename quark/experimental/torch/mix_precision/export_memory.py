# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Conservative aggregate memory estimates for known eager decoder loading paths.

Estimates do not query GPU capacity or choose device placement. They support
export routing, not a guarantee that the model fits on each individual device.
Unknown loaders and checkpoint layouts retain the legacy routing heuristic.
"""

from __future__ import annotations

import copy
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import torch

from quark.common.utils.import_utils import is_accelerate_available
from quark.torch.quantization.file2file_utils import CheckpointTensor
from quark.torch.utils import constants
from quark.torch.utils.llm.config import get_quantization_config
from quark.torch.utils.llm.device_mapping import get_no_split_modules

if is_accelerate_available():
    try:
        from accelerate.utils import find_tied_parameters

        _ACCELERATE_AVAILABLE = True
    except ImportError:
        _ACCELERATE_AVAILABLE = False
else:
    _ACCELERATE_AVAILABLE = False

_SUPPORTED_MODEL_TYPES = {"llama", "mixtral", "deepseek_v3"}
# Independent cold starts on MI350X used up to 333 MiB of kernel/runtime
# workspace. This allowance is separate from tensor-sized temporary storage.
_RUNTIME_WORKSPACE_BYTES = 512 * 1024**2


@dataclass(frozen=True)
class ExportWorkload:
    seq_len: int
    num_samples: int
    calibration: bool
    batch_size: int = 1


@dataclass(frozen=True)
class ActivationMemory:
    working_bytes: int
    cache_per_layer: int
    logits_bytes: int


def activation_memory(config: dict[str, Any], *, batch_size: int, seq_len: int, element_size: int) -> ActivationMemory:
    """Bound live eager activations for one decoder block, excluding its weights."""
    hidden = int(config["hidden_size"])
    heads = int(config["num_attention_heads"])
    head_dim = int(config.get("head_dim") or hidden // heads)
    tokens = batch_size * seq_len
    if config.get("kv_lora_rank") is not None:
        q_dim = heads * (int(config["qk_nope_head_dim"]) + int(config["qk_rope_head_dim"]))
        k_dim, v_dim = q_dim, heads * int(config["v_head_dim"])
        # HF eager MLA expands K/V before Cache.update; a serving latent-cache
        # formula would substantially underestimate calibration memory.
        projection = 2 * (q_dim + k_dim + v_dim) + int(config["kv_lora_rank"]) + int(config.get("q_lora_rank") or 0)
    else:
        q_dim = heads * head_dim
        k_dim = v_dim = int(config.get("num_key_value_heads") or heads) * head_dim
        projection = 2 * (q_dim + k_dim + v_dim) + 2 * q_dim  # GQA repeat and attention output
    intermediate = int(config.get("intermediate_size") or 0)
    top_k = int(config.get("num_experts_per_tok") or 1)
    experts = int(config.get("n_routed_experts") or config.get("num_local_experts") or 0)
    moe_intermediate = int(config.get("moe_intermediate_size") or intermediate)
    shared = int(config.get("n_shared_experts") or 0)
    mlp = max(3 * intermediate, 3 * moe_intermediate * (top_k + shared))
    # Residuals, norms, projections, gate/up/product, routing indices and scores.
    working = tokens * element_size * (8 * hidden + projection + mlp)
    working += tokens * (8 * top_k * experts + 4 * experts + 8 * top_k)
    # BF16/FP16 scores, FP32 softmax conversion and mask; also covers FP32 eager.
    working += batch_size * heads * seq_len**2 * 12
    cache = tokens * (k_dim + v_dim) * element_size if config.get("use_cache", True) else 0
    return ActivationMemory(working, cache, tokens * int(config["vocab_size"]) * 4)


def resident_tensor_bytes(
    inventory: dict[str, CheckpointTensor], config: dict[str, Any], element_size: int, *, fp8_supported: bool
) -> dict[str, int]:
    """Apply the get_model loader's storage policy, rejecting unknown semantics."""
    quant = get_quantization_config(config) or {}
    method = quant.get("quant_method")
    compressed = method == "compressed-tensors" and quant.get("quantization_status") == "compressed"
    if method not in {None, "fp8", "compressed-tensors"}:
        raise ValueError(f"unvalidated loader quantization method {method}")
    if method == "compressed-tensors" and (
        not compressed
        or quant.get("format")
        not in {"float-quantized", "int-quantized", "pack-quantized", "mxfp4-pack-quantized", "nvfp4-pack-quantized"}
    ):
        raise ValueError("unvalidated compressed-tensors loading format/status")
    preserve = compressed or (method == "fp8" and not quant.get("dequantize") and fp8_supported)
    result = {}
    for name, tensor in inventory.items():
        if tensor.logical_shape is None:
            raise ValueError(f"Unknown packed layout for {name}")
        if method is None and (tensor.dtype.startswith("F8") or name.endswith(".weight_packed")):
            raise ValueError(f"unknown loading semantics for {name}")
        # CT keeps weight_shape on CPU. Scalars/scales otherwise retain the
        # checkpoint dtype, including FP32 parameters restored by get_model.
        if compressed and name.endswith(".weight_shape"):
            result[name] = 0
        elif preserve or tensor.dtype in {"F16", "BF16", "F32", "F64", "I64", "BOOL"}:
            result[name] = (
                max(tensor.stored_bytes, math.prod(tensor.shape) * element_size)
                if tensor.dtype in {"F16", "BF16"}
                else tensor.stored_bytes
            )
        else:
            result[name] = tensor.restored_bytes(element_size)
    return result


@dataclass(frozen=True)
class ExportMemoryEstimate:
    """Estimated total live storage across devices, with no placement decisions."""

    resident_bytes: int = 0
    loading_workspace_bytes: int = 0
    quantization_workspace_bytes: int = 0
    activation_bytes: int = 0
    cache_bytes: int = 0
    calibration_data_bytes: int = 0
    fallback_reason: str | None = None

    @property
    def stage_peaks(self) -> dict[str, int]:
        if self.fallback_reason is not None:
            return {}
        # Tokenization temporarily holds both input_ids and an attention mask.
        calibration = max(
            self.activation_bytes + self.cache_bytes + self.calibration_data_bytes,
            2 * self.calibration_data_bytes,
        )
        return {
            "loading": self.resident_bytes + self.loading_workspace_bytes,
            "calibration": self.resident_bytes + self.quantization_workspace_bytes + calibration,
            "freeze": self.resident_bytes + self.quantization_workspace_bytes,
            "export": self.resident_bytes + self.quantization_workspace_bytes,
        }

    @property
    def peak_bytes(self) -> int:
        return max(self.stage_peaks.values(), default=0)


def estimate_export_memory(
    model: torch.nn.Module,
    inventory: dict[str, CheckpointTensor],
    workload: ExportWorkload,
    *,
    num_devices: int = 1,
    fp8_supported: bool = False,
) -> ExportMemoryEstimate:
    """Estimate stage peaks without allocating weights or planning their placement.

    Resident tensors and KV cache are counted once. Per-block working storage is
    conservatively allowed on every visible device, since placement and allocator
    lifetimes belong to the loader. This can overestimate a sequential export.
    The workspace factors cover validated eager paths, not arbitrary algorithms.
    """
    config = model.config.to_dict()
    try:
        if model.config.model_type not in _SUPPORTED_MODEL_TYPES or not type(model).__module__.startswith(
            "transformers.models."
        ):
            raise ValueError("unvalidated architecture or custom model implementation")
        if any(not p.is_meta for p in model.parameters()):
            raise ValueError("memory estimation requires a structural meta model")
        if not inventory or num_devices < 1:
            raise ValueError("no checkpoint inventory or devices")
        quant = get_quantization_config(config) or {}
        if quant.get("quant_method") == "compressed-tensors" and model.config.model_type != "llama":
            raise ValueError("unvalidated compressed MoE loading/conversion path")
        if constants.QUARK_ENABLE_FUNCTIONAL_QUANTIZATION or constants.QUARK_FUSED_MOE_ALGO:
            raise ValueError("unvalidated functional/fused quantization path")
        if not _ACCELERATE_AVAILABLE:
            raise ValueError("tied-parameter memory estimation requires accelerate with find_tied_parameters support")
        dtype = config.get("dtype") or config.get("torch_dtype") or "bfloat16"
        element_size = {"bfloat16": 2, "float16": 2, "float32": 4}[str(dtype).removeprefix("torch.")]
        sizes = resident_tensor_bytes(inventory, config, element_size, fp8_supported=fp8_supported)
        # init_empty_weights may break aliases. Reapply declared ties on a copy
        # for accounting, without modifying the caller's structural search model.
        structural = copy.deepcopy(model)
        structural.tie_weights()
        aliases = {name: group[0] for group in find_tied_parameters(structural) for name in group}
        parameter_names = set(dict(structural.named_parameters(remove_duplicate=False)))
        modules = dict(structural.named_modules())
        no_split = get_no_split_modules(structural)
        blocks = {name for name, module in modules.items() if type(module).__name__ in no_split}
        if not blocks:
            raise ValueError("no decoder blocks")
        ignored = getattr(model, "_keys_to_ignore_on_load_unexpected", None) or []
        unique: dict[str, str] = {}
        resident: dict[str, int] = {}
        restored: dict[str, int] = {}
        for name in inventory:
            if any(re.search(pattern, name) for pattern in ignored):
                continue  # exporter restores ignored source tensors on CPU
            owner = name.rsplit(".", 1)[0]
            while owner not in modules and "." in owner:
                owner = owner.rsplit(".", 1)[0]
            if owner not in modules or owner in {"model", "model.layers"}:
                raise ValueError(f"checkpoint tensor is absent from the structural model: {name}")
            canonical = aliases.get(name, name)
            unique.setdefault(canonical, name)
            resident[canonical] = max(resident.get(canonical, 0), sizes[name])
            restored[canonical] = max(restored.get(canonical, 0), inventory[name].restored_bytes(element_size))
        logical_elements = sum(
            math.prod(inventory[name].logical_shape or ())
            for name in unique.values()
            if name.endswith((".weight", ".weight_packed", ".bias")) or name in parameter_names
        )
        if logical_elements != sum(p.numel() for p in structural.parameters()):
            raise ValueError("checkpoint logical parameter count does not match the structural model")
        block_restored: dict[str, int] = defaultdict(int)
        for canonical, name in unique.items():
            block = next((b for b in blocks if name.startswith(b + ".")), None)
            if block:
                block_restored[block] += restored[canonical]
        largest_weight = max(restored.values())
        # The loader can assemble a block; eager quantization and packing work on
        # one weight at a time (restored input, QDQ result and FP32 scratch).
        loading_temp = _RUNTIME_WORKSPACE_BYTES + max(largest_weight, *block_restored.values())
        quant_temp = _RUNTIME_WORKSPACE_BYTES + 4 * largest_weight
        activation = (
            activation_memory(
                config, batch_size=workload.batch_size, seq_len=workload.seq_len, element_size=element_size
            )
            if workload.calibration
            else ActivationMemory(0, 0, 0)
        )
        return ExportMemoryEstimate(
            resident_bytes=sum(resident.values()),
            loading_workspace_bytes=num_devices * loading_temp,
            quantization_workspace_bytes=num_devices * quant_temp,
            activation_bytes=num_devices * activation.working_bytes + activation.logits_bytes,
            cache_bytes=activation.cache_per_layer * len(blocks),
            calibration_data_bytes=workload.num_samples * workload.seq_len * 8 if workload.calibration else 0,
        )
    except (ValueError, KeyError, TypeError, AttributeError, ImportError) as error:
        return ExportMemoryEstimate(fallback_reason=str(error))
