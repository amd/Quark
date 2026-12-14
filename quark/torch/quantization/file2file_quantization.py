#
# Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# MIT License
#
# Copyright (c) 2023 DeepSeek
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#

"""
File-to-file quantization utilities for large language models.

This module provides memory-efficient weight-only quantization by processing safetensors
files one at a time, without loading the full model into GPU memory. This is particularly
useful for quantizing very large models that exceed available GPU memory.
"""

import concurrent.futures
import contextlib
import copy
import dataclasses
import fnmatch
import json
import multiprocessing
import os
import re
import shutil
from collections.abc import Iterable, Mapping
from types import MappingProxyType
from typing import Any

import torch

import quark
from quark.common.config import BaseQLayerConfig
from quark.common.profiler import ProfileStep, profile_scope
from quark.common.utils.import_utils import (
    _compressed_tensors_version,
    is_compressed_tensors_available,
    is_package_lower_or_equal,
    is_safetensors_available,
    is_triton_available,
)
from quark.common.utils.log import ScreenLogger
from quark.torch.export.nn.modules.realquantizer import get_real_quantizer
from quark.torch.kernel import mx as _quark_mx
from quark.torch.quantization.config.config import QConfig, QLayerConfig, QTensorConfig
from quark.torch.quantization.config.template import FP4Block16ScaleE4M3Scheme, MXFP4Scheme
from quark.torch.quantization.config.type import Dtype, QSchemeType, ScaleType
from quark.torch.quantization.file2file.mistral import (
    MISTRAL_INDEX_FILE,
    MISTRAL_LARGE_4_MODEL_TYPE,
    MISTRAL_PARAMS_FILE,
    export_mistral_config,
    load_mistral_model_config,
)
from quark.torch.quantization.file2file_rotation import RotationPlan, apply_rotation_to_tensor, build_rotation_plan
from quark.torch.quantization.file2file_utils import (
    ShardTensorReader,
    _is_mxfp4_source_pattern,
    read_checkpoint_inventory,
)
from quark.torch.quantization.observer import PerBlock2DMinMaxObserver
from quark.torch.quantization.tensor_quantize import FakeQuantizeBase
from quark.torch.utils.llm.config import get_quantization_config
from quark.torch.utils.numerics import to_e8m0_uint8
from quark.torch.utils.pack import create_pack_method

logger = ScreenLogger(__name__)

_FILE2FILE_DEFAULT_MODEL_DTYPE = torch.bfloat16
_HF_INDEX_FILE = "model.safetensors.index.json"


if is_triton_available():
    import triton  # type: ignore[import-not-found, import-untyped]
    import triton.language as tl  # type: ignore[import-not-found, import-untyped]
if is_compressed_tensors_available():
    try:
        from compressed_tensors.compressors.base import BaseCompressor  # type: ignore[import-untyped,import-not-found]
        from compressed_tensors.quantization import (  # type: ignore[import-untyped,import-not-found]
            QuantizationArgs,
            QuantizationScheme,
        )
    except ImportError as e:
        logger.warning(
            "CompressedTensors may have some compatibility issues with other packages, disable compressed tensors model quantization support. Detailed error: %s",
            e,
        )

if is_safetensors_available():
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file


def _empty_cache_if_cuda(device: str | torch.device) -> None:
    """Call ``torch.cuda.empty_cache()`` only when using a CUDA device."""
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()


def _get_safetensor_files(model_dir_path: str) -> list[str]:
    """
    Recursively find all safetensors files in the given directory.

    :param str model_dir_path: Path to the model directory to search.

    :return: List of absolute paths to all ``.safetensors`` files found.
    :rtype: list[str]
    """
    safetensor_files = []
    for root, _, files in os.walk(model_dir_path):
        for file in files:
            if file.endswith(".safetensors"):
                file_path = os.path.join(root, file)
                safetensor_files.append(file_path)
    return safetensor_files


def _apply_weight_converters(
    tensors: dict[str, torch.Tensor],
    weight_converters: list[Any],
    converted_from: dict[str, str] | None = None,
    log: bool = True,
) -> dict[str, torch.Tensor]:
    """
    Apply ``WeightConverter`` rules to transform tensors after precision recovery.

    Each converter uses one source suffix pattern and one or more targets (e.g. ``Chunk``).
    Multi-source converters (e.g. merge) are not supported in file-to-file mode.

    :param dict[str, torch.Tensor] tensors: Input tensor dict (name -> tensor).
    :param list weight_converters: List of ``WeightConverter`` instances. Each must
        have ``source_patterns``, ``target_patterns``, and ``operations`` attributes.
    :param dict[str, str] | None converted_from: Optional output mapping, filled with
        ``generated name -> source name`` for every tensor a converter produced. Callers
        holding decisions keyed on source checkpoint names need this to follow the rename;
        the generated names cannot be derived from the patterns alone, since operations
        such as ``SplitFusedExperts`` mint one key per expert from the tensor's own shape.
    :param bool log: Whether to emit an info log line per converted tensor. Set ``False``
        when reusing this function purely to resolve generated names, so the name-resolution
        pass does not duplicate the quantize pass's logs.

    :return: New tensor dict with matched tensors replaced by converted results.
    :rtype: dict[str, torch.Tensor]
    """
    # File-to-file matches one tensor name at a time; ops like Concatenate need every
    # source present in one step, so only single-source converters are allowed here.
    if weight_converters:
        for idx, conv in enumerate(weight_converters):
            sp = getattr(conv, "source_patterns", None)
            if sp is None:
                raise ValueError("Weight converter missing source_patterns.")
            try:
                # WeightTransform normalizes a lone str to a one-element list.
                n_src = 1 if isinstance(sp, str) else len(sp)
            except TypeError as exc:
                raise ValueError("Weight converter source_patterns must be a str or sequence.") from exc
            if n_src != 1:
                msg = f"File-to-file quantization: one source pattern per converter only (index {idx}, got {n_src})."
                logger.error(msg)
                raise ValueError(msg)
    converted_tensors: dict[str, torch.Tensor] = {}
    for tensor_name, tensor in tensors.items():
        matched = False
        for converter in weight_converters:
            source_pattern = converter.source_patterns[0]
            if tensor_name.endswith(source_pattern):
                prefix = tensor_name[: -len(source_pattern)]
                result: dict[str, Any] = {source_pattern: [tensor]}
                for operation in converter.operations:
                    result = operation.convert(
                        result,
                        source_patterns=converter.source_patterns,
                        target_patterns=converter.target_patterns,
                    )
                for target_key, target_tensor in result.items():
                    full_key = prefix + target_key
                    converted_tensors[full_key] = target_tensor
                    if converted_from is not None:
                        converted_from[full_key] = tensor_name
                if log:
                    logger.info(f"Weight converter: {tensor_name} -> {[prefix + k for k in result]}")
                matched = True
                break
        if not matched:
            converted_tensors[tensor_name] = tensor
    return converted_tensors


#: safetensors dtype strings that mean "stored at high precision", i.e. not quantized.
_FLOATING_POINT_DTYPE_STRS = {"F16", "BF16", "F32"}


def _peek_dtype_str(f: Any, tensor_name: str) -> str | None:
    """Return the safetensors dtype string for ``tensor_name`` without loading
    the tensor, or ``None`` if peeking fails."""
    try:
        return f.get_slice(tensor_name).get_dtype()  # type: ignore[no-any-return]
    except Exception:
        return None


def _peek_shape(f: Any, tensor_name: str) -> tuple[int, ...] | None:
    """Return the safetensors shape for ``tensor_name`` without loading the
    tensor, or ``None`` if peeking fails."""
    try:
        return tuple(f.get_slice(tensor_name).get_shape())  # type: ignore[no-untyped-call]
    except Exception:
        return None


def _is_linear_weight_in_file(f: Any, tensor_name: str, allow_embed: bool = False) -> bool:
    """Return True if ``tensor_name`` is a Linear weight that should be quantized.

    Combines the name heuristic (:func:`_is_linear_weight_tensor`) with a shape check:
    1-D tensors (e.g. RMSNorm weights whose names pass the name filter) are excluded.
    Fails open when peeking is unavailable (``None`` shape is treated as >=2-D).
    ``allow_embed`` is forwarded to :func:`_is_linear_weight_tensor`.
    """
    if not _is_linear_weight_tensor(tensor_name.removesuffix("_packed"), allow_embed=allow_embed):
        return False
    shape = _peek_shape(f, tensor_name)
    return shape is None or len(shape) >= 2


def _is_linear_weight_tensor(tensor_name: str, allow_embed: bool = False) -> bool:
    """
    Check if a tensor is a Linear layer weight by its name.

    A tensor is considered a Linear weight if:
    - Its parameter name is "weight" (not bias, etc.)
    - Its module name does not end with "norm" (exclude LayerNorm, RMSNorm, etc.)
    - Its module name does not contain "embed", unless ``allow_embed`` is set

    :param str tensor_name: The full name of the tensor (e.g., "model.layers.0.self_attn.q_proj.weight").
    :param bool allow_embed: Accept module names containing ``"embed"``. The ``embed`` rule only keeps
        embedding tables away from the *global default* scheme, since name and shape cannot tell an
        ``nn.Embedding`` table from a Linear such as ``mtp.fc_embedding``. Resolving ``exclude`` must set
        it: an explicit exclude applies to every weight, and an excluded weight left unquantized has to
        be listed in the exported ``exclude`` whatever its name.

    :return: True if the tensor is a Linear weight, False otherwise.
    :rtype: bool
    """
    if "." not in tensor_name:
        return False
    module_name, param_name = tensor_name.rsplit(".", 1)
    if param_name != "weight":
        return False
    if module_name.endswith("norm") or (not allow_embed and "embed" in module_name):
        return False
    return True


def _convert_linear_weight_tensor_name_to_module_name(weight_tensor_name: str) -> str:
    """
    Convert a linear weight tensor name to module name.

    :param str weight_tensor_name: Tensor name ending with ``.weight``.

    :return: Module name without ``.weight`` suffix.
    :rtype: str
    """
    return weight_tensor_name.removesuffix(".weight")


def _convert_linear_weight_tensor_names_to_module_names(weight_tensor_names: Iterable[str]) -> set[str]:
    """
    Convert linear weight tensor names to module names.

    Only used to resolve ``exclude`` (an explicit exclude applies to every weight), so ``embed``-named
    weights are kept: see ``allow_embed`` in :func:`_is_linear_weight_tensor`.

    :param Iterable[str] weight_tensor_names: Iterable of tensor names.

    :return: Set of module names for tensors identified as linear weights.
    :rtype: set[str]
    """
    module_names: set[str] = set()
    for tensor_name in weight_tensor_names:
        if _is_linear_weight_tensor(tensor_name, allow_embed=True):
            module_names.add(_convert_linear_weight_tensor_name_to_module_name(tensor_name))
    return module_names


def _get_layer_quant_config_by_tensor_name(
    tensor_name: str,
    quant_config: QConfig,
    tensor_loaded: "torch.Tensor | None" = None,
) -> BaseQLayerConfig | None:
    """
    Get quantization configuration for a specific tensor by name.

    Layers matching exclusion patterns return None. ``layer_quant_config`` patterns take 2nd priority,
    applying to **any** weight (even non-Linear, like a named embedding, is quantizable). Any
    remaining linear weights fall through to the global config. norm/1-D weights are never quantized.

    :param str tensor_name: The full name of the tensor (e.g., "model.layers.0.self_attn.q_proj.weight").
    :param QConfig quant_config: Quantization configuration containing ``exclude`` patterns,
        ``layer_quant_config`` for layer-specific configs, and ``global_quant_config`` as default.
    :param tensor_loaded: Optional loaded tensor. When provided, 1-D tensors are rejected as
        non-Linear (catches RMSNorm/LayerNorm weights whose names pass the name heuristic).

    :return: The quantization configuration for the layer, or None if the layer should not be quantized.
    :rtype: BaseQLayerConfig | None
    """
    if not tensor_name.endswith(".weight"):
        return None
    # RMSNorm/LayerNorm weights are 1-D; Linear weights are always >=2-D.
    if tensor_loaded is not None and tensor_loaded.ndim < 2:
        return None

    module_name = _convert_linear_weight_tensor_name_to_module_name(tensor_name)

    if any(fnmatch.fnmatch(module_name, pattern) for pattern in quant_config.exclude):
        return None  # excluded

    # An explicit layer_quant_config entry overrides the Linear-only gate, so any named weight (non-excluded) is quantizable
    for pattern, config in quant_config.layer_quant_config.items():
        if fnmatch.fnmatch(module_name, pattern):
            return config

    # Unnamed weights use the global scheme, but only if they are Linear weights
    if not _is_linear_weight_tensor(tensor_name):
        return None

    return quant_config.global_quant_config


def _is_bf16_weight_config(layer_config: BaseQLayerConfig | None) -> bool:
    """Return whether ``layer_config`` is the ``bf16`` scheme: a plain bfloat16 weight and nothing else.

    File-to-file writes such a weight as its recovered (dequantized) value in bfloat16, without a scale.
    """
    if layer_config is None:
        return False
    weight = layer_config.weight
    return (
        isinstance(weight, QTensorConfig)
        and weight.dtype == Dtype.bfloat16
        and layer_config.input_tensors is None
        and layer_config.output_tensors is None
    )


def _finalize_bf16_quant_config(
    quant_config: QConfig,
    output_weight_map: dict[str, str],
    source_quantization_config: dict[str, Any] | None = None,
) -> QConfig | dict[str, Any] | None:
    """Describe the weights written by the ``bf16`` scheme as unquantized in the exported config.

    Modules written as bfloat16 move to ``exclude``, so the exported ``quantization_config`` only
    describes the weights that are still quantized (by another scheme, or kept in their source format).
    A ``bf16`` global config is cleared for the same reason.

    When ``source_quantization_config`` is given, the excluded layers were kept in the source checkpoint
    format: the source ``quantization_config`` is returned with the bfloat16 modules added to its own skip
    list (``ignored_layers``, ``modules_to_not_convert`` or ``ignore``), so the output loads like the source.
    A MoE ``<...>.experts`` block whose experts are all bfloat16 is added as well, since loaders such as
    Transformers check the fused experts module rather than each expert.

    :param QConfig quant_config: Configuration of the run (exclude-aware unless ``source_quantization_config`` is given).
    :param dict[str, str] output_weight_map: Tensor names written to the output checkpoint.
    :param dict[str, Any] | None source_quantization_config: ``quantization_config`` of the source checkpoint.
    :return: The configuration to export, or ``None`` when no quantized weight is left.
    :rtype: QConfig | dict[str, Any] | None
    """
    bf16_module_names = {
        _convert_linear_weight_tensor_name_to_module_name(tensor_name)
        for tensor_name in output_weight_map
        if _is_bf16_weight_config(_get_layer_quant_config_by_tensor_name(tensor_name, quant_config))
    }
    if source_quantization_config is not None:
        source_quantization_config = copy.deepcopy(source_quantization_config)
        skip_key = next(
            (
                key
                for key in ("ignored_layers", "modules_to_not_convert", "ignore")
                if key in source_quantization_config
            ),
            "ignore"
            if source_quantization_config.get("quant_method") == "compressed-tensors"
            else "modules_to_not_convert",
        )
        skipped = set(source_quantization_config.get(skip_key) or [])
        expert_blocks = {
            match.group(1) for name in bf16_module_names if (match := re.match(r"(.+\.experts)\.\d+\.", name))
        }
        output_module_names = {tensor_name.rsplit(".", 1)[0] for tensor_name in output_weight_map}
        bf16_expert_blocks = {
            block
            for block in expert_blocks
            if all(name in bf16_module_names for name in output_module_names if name.startswith(f"{block}."))
        }
        source_quantization_config[skip_key] = sorted(skipped | bf16_module_names | bf16_expert_blocks)
        return source_quantization_config
    if not bf16_module_names:
        return quant_config

    quant_config = copy.deepcopy(quant_config)
    quant_config.exclude = sorted(set(quant_config.exclude) | bf16_module_names)
    quant_config.layer_quant_config = {
        pattern: layer_config
        for pattern, layer_config in quant_config.layer_quant_config.items()
        if not _is_bf16_weight_config(layer_config)
    }
    quant_config.layer_type_quant_config = {
        layer_type: layer_config
        for layer_type, layer_config in quant_config.layer_type_quant_config.items()
        if not _is_bf16_weight_config(layer_config)
    }
    if _is_bf16_weight_config(quant_config.global_quant_config):
        if not quant_config.layer_quant_config and not quant_config.layer_type_quant_config:
            return None
        quant_config.global_quant_config = QLayerConfig()
    return quant_config


def _shared_group_module_key(tensor_name: str) -> str:
    """Return the logical module key shared by all members of a sharded weight group.

    A sharded weight stores one logical tensor as ``<module>.shard_<i>.weight`` params
    that must share a single scale exported at ``<module>.weight_scale``. Collapsing the
    ``.shard_<i>`` segment maps every shard to the same ``<module>`` key. A member with no
    ``.shard_`` segment falls back to its ``.weight``-stripped module name.
    """
    marker = ".shard_"
    idx = tensor_name.find(marker)
    if idx != -1:
        return tensor_name[:idx]
    return tensor_name.removesuffix(".weight")


def _is_scale_group_member(tensor_name: str, weight_scale_groups: list[str]) -> bool:
    """Return True if ``tensor_name`` matches any shared-scale group glob."""
    return any(fnmatch.fnmatch(tensor_name, pattern) for pattern in weight_scale_groups)


if is_triton_available():

    @triton.jit
    def _weight_dequant_kernel(  # type: ignore[no-untyped-def]
        x_ptr,
        s_ptr,
        y_ptr,
        M,
        N,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        TILE_M: tl.constexpr,
        TILE_N: tl.constexpr,
    ):  # type: ignore[no-untyped-def]
        """
        Triton kernel for dequantizing FP8 weights using scaling factors.

        This kernel is provided by deepseek-ai for efficient FP8 weight dequantization.
        """
        pid_m = tl.program_id(axis=0)
        pid_n = tl.program_id(axis=1)
        n = (N + BLOCK_N - 1) // BLOCK_N
        rows = tl.arange(0, TILE_M)
        cols = tl.arange(0, TILE_N)
        offs_m = pid_m * BLOCK_M + rows
        offs_n = pid_n * BLOCK_N + cols
        offs = offs_m[:, None] * N + offs_n[None, :]
        mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        mask &= (rows[:, None] < BLOCK_M) & (cols[None, :] < BLOCK_N)
        x = tl.load(x_ptr + offs, mask=mask).to(tl.float32)
        s = tl.load(s_ptr + pid_m * n + pid_n)
        y = x * s
        tl.store(y_ptr + offs, y, mask=mask)

    def _weight_dequant_fp8(
        x: torch.Tensor,
        s: torch.Tensor,
        block_size: int | tuple[int, int] = 128,
        *,
        chunk_rows: int | None = None,
    ) -> torch.Tensor:
        """
        Dequantize FP8 weight tensor using inverse scale with Triton kernel.

        :param block_size: Scale block dimensions ``(rows, columns)``. An integer
            specifies a square block. Supports square FP8 blocks and row-wise
            MXFP8 blocks such as ``(1, 32)``, including E8M0 scales.
        :param chunk_rows: When set, treat ``x`` as the row-wise concatenation
            of ``x.size(0) // chunk_rows`` independently-quantized presharded
            TP chunks and dequantize each chunk with its own scale slice.
            Required for checkpoints whose ``chunk_rows`` is not a multiple
            of ``block_size`` (e.g. MiMo-V2.5-Pro fused QKV with
            ``chunk_rows=3392``, ``block_size=128``) — otherwise scale
            blocks straddling chunk boundaries silently apply the wrong
            chunk's scale to the next chunk's first rows. Default ``None``
            preserves the previous (full-tensor) behavior.
        """
        assert x.is_contiguous(), "Input weight tensor must be contiguous"
        assert x.dim() == 2 and s.dim() == 2, "Input tensors must have 2 dimensions"
        # Upcast UE8M0 (float8_e8m0fnu) scales to fp32 for the Triton kernel
        # for DSV4 FP8 attention weights that ship with e8m0 sibling scales
        if hasattr(torch, "float8_e8m0fnu") and s.dtype == torch.float8_e8m0fnu:
            s = s.to(torch.float32).contiguous()
        assert s.is_contiguous(), "Scale tensor must be contiguous"
        M, N = x.size()
        block_m, block_n = _resolve_fp8_weight_block_size({"weight_block_size": block_size})
        kernel_kwargs = {
            "BLOCK_M": block_m,
            "BLOCK_N": block_n,
            "TILE_M": triton.next_power_of_2(block_m),
            "TILE_N": triton.next_power_of_2(block_n),
        }
        assert s.size(1) == triton.cdiv(N, block_n), "Scale columns must match the FP8 column block size"

        # Triton launches against whichever CUDA device is "current" for this
        # process/thread, not the device the input tensors live on. A freshly
        # spawned worker process always starts with device 0 as current, so a
        # worker handling e.g. "cuda:3" would launch against device 0's context
        # while x/s/y_fp32 live on device 3; Triton then rejects the pointers as
        # inaccessible, misreporting them as CPU tensors. Pin the current device
        # to match before launching (see QUARK-1287). Tests that fake out triton
        # to run on CPU tensors take the no-op branch.
        kernel_launch_device_context = torch.cuda.device(x.device) if x.is_cuda else contextlib.nullcontext()

        if chunk_rows is not None:
            assert M % chunk_rows == 0, (
                f"x rows ({M}) must be a multiple of chunk_rows ({chunk_rows}) for presharded dequant"
            )
            n_chunks = M // chunk_rows
            chunk_scale_rows = triton.cdiv(chunk_rows, block_m)
            assert s.size(0) == n_chunks * chunk_scale_rows, (
                f"scale rows ({s.size(0)}) must equal n_chunks ({n_chunks}) * "
                f"ceil(chunk_rows / block_m) ({chunk_scale_rows}) "
                f"for presharded dequant"
            )
            y_fp32 = torch.empty_like(x, dtype=torch.float32)

            def chunk_grid(meta: dict[str, int]) -> tuple[int, int]:
                return (
                    triton.cdiv(chunk_rows, meta["BLOCK_M"]),
                    triton.cdiv(N, meta["BLOCK_N"]),
                )

            with kernel_launch_device_context:
                for ci in range(n_chunks):
                    cw = x[ci * chunk_rows : (ci + 1) * chunk_rows].contiguous()
                    cs = s[ci * chunk_scale_rows : (ci + 1) * chunk_scale_rows].contiguous()
                    cy_fp32 = torch.empty_like(cw, dtype=torch.float32)
                    _weight_dequant_kernel[chunk_grid](cw, cs, cy_fp32, chunk_rows, N, **kernel_kwargs)
                    y_fp32[ci * chunk_rows : (ci + 1) * chunk_rows] = cy_fp32
            return y_fp32

        assert s.size(0) == triton.cdiv(M, block_m), "Scale rows must match the FP8 row block size"
        y_fp32 = torch.empty_like(x, dtype=torch.float32)

        def grid(meta: dict[str, int]) -> tuple[int, int]:
            return (triton.cdiv(M, meta["BLOCK_M"]), triton.cdiv(N, meta["BLOCK_N"]))

        with kernel_launch_device_context:
            _weight_dequant_kernel[grid](x, s, y_fp32, M, N, **kernel_kwargs)
        return y_fp32

else:

    def _weight_dequant_fp8(*_args: Any, **_kwargs: Any) -> torch.Tensor:  # type: ignore[override]
        raise ImportError("FP8 dequantization requires Triton; please install Triton to use FP8 inputs.")


def _get_hf_model_config(pretrained_model_path: str) -> MappingProxyType[str, Any]:
    """
    Get model config from model directory.

    Returns an immutable (read-only) view of the config to prevent accidental modification.
    Use ``copy.deepcopy(config)`` if a mutable copy is needed.
    """
    hf_config_path = os.path.join(pretrained_model_path, "config.json")
    params_path = os.path.join(pretrained_model_path, MISTRAL_PARAMS_FILE)
    try:
        with open(hf_config_path) as f:
            config = json.load(f)
    except FileNotFoundError:
        if not os.path.isfile(params_path):
            raise
        config = None

    # Let the native loader report missing sidecars and reject older exports that omitted them.
    # With a sidecar, only opt Mistral Large 4 into native dispatch, even if both indexes exist.
    if config is None or (
        config.get("model_type") == MISTRAL_LARGE_4_MODEL_TYPE
        and os.path.isfile(params_path)
        and os.path.isfile(os.path.join(pretrained_model_path, MISTRAL_INDEX_FILE))
    ):
        config = load_mistral_model_config(pretrained_model_path, config)
        config["_quark_native_mistral"] = True
    return MappingProxyType(config)


def _get_checkpoint_index(config: Mapping[str, Any] | None) -> str:
    return MISTRAL_INDEX_FILE if config and config.get("_quark_native_mistral") else _HF_INDEX_FILE


def _get_model_dtype_from_hf_model_config(
    hf_model_config: MappingProxyType[str, Any] | dict[str, Any] | None,
) -> torch.dtype:
    """
    Resolve the model compute dtype from Hugging Face config without mutating global state.

    Priority:

    1. ``text_config["dtype"]`` for nested text backbones.
    2. ``text_config["torch_dtype"]`` for nested text backbones.
    3. Root ``torch_dtype`` for standard Hugging Face checkpoints.
    4. Root ``dtype`` for legacy or alternate checkpoints.

    If the config does not provide a concrete dtype string, or provides ``"auto"``,
    this function falls back to explicit ``torch.bfloat16``: every LLM checkpoint
    Quark targets is served in a 16-bit format, so bf16 is the useful guess when the
    config declares nothing. Note this only sets the *pass-through* dtype -- FP8 and
    compressed-tensors recovery still dequantizes through fp32 internally.

    :param MappingProxyType[str, Any] | dict[str, Any] | None hf_model_config: Hugging Face
        model config loaded from ``config.json``.

    :return: Dtype to use for local tensor allocations during file-to-file processing.
    :rtype: torch.dtype
    """
    if hf_model_config is None:
        return _FILE2FILE_DEFAULT_MODEL_DTYPE

    text_config = hf_model_config.get("text_config")
    text_config = text_config if isinstance(text_config, dict) else {}
    huggingface_config_dtype_string = (
        text_config.get("dtype")
        or text_config.get("torch_dtype")
        or hf_model_config.get("torch_dtype")
        or hf_model_config.get("dtype")
    )
    if isinstance(huggingface_config_dtype_string, str) and huggingface_config_dtype_string.lower() != "auto":
        torch_dtype = getattr(torch, huggingface_config_dtype_string.lower(), None)
        if isinstance(torch_dtype, torch.dtype):
            return torch_dtype
        return Dtype.from_str(huggingface_config_dtype_string).to_torch_packed_dtype()
    return _FILE2FILE_DEFAULT_MODEL_DTYPE


def _recover_compressed_tensors_weights(
    safetensor_path: str,
    quant_config: QConfig,
    hf_quant_config_dict: dict[str, Any],
    device: str | torch.device,
    keep_excluded_layers_as_original_model_state: bool,
    keep_original_model_state_tensor_names_set: set[str] | None = None,
) -> dict[str, torch.Tensor]:
    """
    Recover weights from compressed_tensors format.

    Supports multiple compression formats determined by the ``format`` field
    in the quantization config:

    - **pack-quantized**: weights stored with ``.weight_packed``, ``.weight_scale``,
      ``.weight_shape``, ``.weight_zero_point``, and ``.weight_g_idx`` suffixes.
    - **float-quantized** / **int-quantized** / **naive-quantized**: weights stored as
      ``.weight`` (quantized dtype) with ``.weight_scale``, ``.weight_zero_point``,
      and ``.weight_g_idx`` suffixes.

    Quantized modules are identified by the presence of a ``.weight_scale`` tensor.
    All tensors not belonging to a quantized module are copied as-is.

    :param str safetensor_path: Path to the safetensor file.
    :param QConfig quant_config: Quark quantization configuration used for layer-level
        include/exclude policy during recovery.
    :param dict hf_quant_config_dict: Source model quantization configuration dictionary with
        ``quant_method: "compressed-tensors"``.
    :param str | torch.device device: Device to load tensors onto (e.g., ``"cuda"``, ``"cuda:0"``, ``"cpu"``).
    :param bool keep_excluded_layers_as_original_model_state: If ``True``, excluded layers retain their original
        (pre-quantized) weights during recovery instead of being skipped or zeroed out.
        Defaults to ``True``.
    :param set[str] | None keep_original_model_state_tensor_names_set: Tensor names that should
        keep source model format and bypass decompression. Defaults to ``None``.

    :return: Dictionary of tensor name to tensor with decompressed weights.
    :rtype: dict[str, torch.Tensor]
    """
    if is_package_lower_or_equal("compressed-tensors", "0.18.99"):  # pragma: no cover
        raise ImportError(
            f"compressed-tensors integration requires `compressed-tensors>=0.19` but found the version compressed-tensors=={_compressed_tensors_version} in the environment. Please update compressed-tensors."
        )

    # Determine compression format from config (e.g., "pack-quantized", "float-quantized")
    compression_format = hf_quant_config_dict.get("format", "dense")

    # Build QuantizationArgs from config
    weights_config = hf_quant_config_dict["config_groups"]["group_0"]["weights"]
    quant_args = QuantizationArgs(
        num_bits=weights_config["num_bits"],
        type=weights_config["type"],
        strategy=weights_config["strategy"],
        group_size=weights_config["group_size"],
        symmetric=weights_config["symmetric"],
    )

    compressor_cls = BaseCompressor.get_value_from_registry(compression_format)
    compressor = compressor_cls()

    # Known per-module parameter suffixes for compressed-tensors formats.
    compression_param_suffixes = {
        "weight_packed",
        "weight_scale",
        "weight_zero_point",
        "weight_g_idx",
        "weight_shape",
        "weight_global_scale",
        "weight",
    }

    recovered_tensors: dict[str, torch.Tensor] = {}
    keep_input_model_format_tensor_name_set = keep_original_model_state_tensor_names_set or set()

    device_str = str(device)
    with safe_open(safetensor_path, framework="pt", device=device_str) as f:  # type: ignore[no-untyped-call]
        all_keys = set(f.keys())

        # Identify quantized modules by the presence of weight_scale.
        quantized_module_paths: set[str] = set()
        for key in all_keys:
            if key.endswith(".weight_scale"):
                module_path = key.rsplit(".weight_scale", 1)[0]
                tensor_name = f"{module_path}.weight"
                if (
                    keep_excluded_layers_as_original_model_state
                    and tensor_name in keep_input_model_format_tensor_name_set
                ):
                    continue
                quantized_module_paths.add(module_path)

        # Build per-module state dicts and collect non-quantized tensors.
        module_state_dicts: dict[str, dict[str, torch.Tensor]] = {
            module_path: {} for module_path in quantized_module_paths
        }
        quantized_tensor_keys: set[str] = set()
        for module_path in quantized_module_paths:
            for suffix in compression_param_suffixes:
                full_key = f"{module_path}.{suffix}"
                if full_key in all_keys:
                    quantized_tensor_keys.add(full_key)
                    module_state_dicts[module_path][suffix] = f.get_tensor(full_key)

        for key in all_keys:
            if key not in quantized_tensor_keys:
                recovered_tensors[key] = f.get_tensor(key)

    if compression_format == "mxfp4-pack-quantized":
        # MXFP4 shares Quark's packed bytes and E8M0 scales; only the weight
        # suffix differs. Normalize preserved weights without dequantizing them.
        for key in list(recovered_tensors):
            if key.endswith(".weight_packed"):
                recovered_tensors[key.removesuffix("_packed")] = recovered_tensors.pop(key)

    logger.info(f"Decompressing {len(quantized_module_paths)} compressed_tensors quantized weights...")

    # Decompress each module's state dict individually via the public
    # ``BaseCompressor.decompress`` API.
    # Upcast weight_scale to fp32 before decompression: the compressor's dequantize
    # step does `x_q.to(scale.dtype) * scale`, so the multiply precision is
    # determined by scale.dtype.  Upcasting scale here ensures the INT4 × scale
    # multiply runs in fp32 rather than bf16/fp16.
    scheme = QuantizationScheme(targets=[], weights=quant_args)
    for module_path, module_state_dict in module_state_dicts.items():
        if "weight_scale" in module_state_dict and module_state_dict["weight_scale"].is_floating_point():
            module_state_dict = {
                **module_state_dict,
                "weight_scale": module_state_dict["weight_scale"].to(torch.float32),
            }
        recovered_tensors[f"{module_path}.weight"] = compressor.decompress(state_dict=module_state_dict, scheme=scheme)[
            "weight"
        ]

    logger.info(f"Decompressed {len(quantized_module_paths)} weights, total tensors: {len(recovered_tensors)}")

    return recovered_tensors


def _load_weight_map(model_dir_path: str, index_name: str = _HF_INDEX_FILE) -> dict[str, str] | None:
    """
    Load weight_map from model.safetensors.index.json.

    :param str model_dir_path: Path to the model directory.

    :return: Dictionary mapping tensor names to safetensor filenames, or None if not found.
    :rtype: dict[str, str] | None
    """
    index_file = os.path.join(model_dir_path, index_name)
    if os.path.isfile(index_file):
        with open(index_file) as f:
            return json.load(f).get("weight_map", {})
    return None


def _dequantize_mxfp4_source(
    weight_packed: torch.Tensor,
    scale_e8m0: torch.Tensor,
    model_dtype: torch.dtype,
) -> torch.Tensor:
    """Dequantize an MXFP4-packed weight (DSV4 convention) to ``model_dtype``.

    ``weight_packed`` is the raw byte buffer (I8 or U8) holding 2 FP4 nibbles
    per byte. ``scale_e8m0`` is the F8_E8M0 sibling scale at 1×32 block ratio.
    Output shape doubles along the inner dim (unpacked FP4 elements).
    """
    weight_packed = weight_packed.contiguous()
    if weight_packed.dtype == torch.int8:
        weight_packed = weight_packed.view(torch.uint8)
    # The HIP MX kernel does not yet accept ``torch.float8_e8m0fnu``;
    # bit-reinterpret the e8m0 scale to uint8
    scale_e8m0 = scale_e8m0.contiguous()
    if hasattr(torch, "float8_e8m0fnu") and scale_e8m0.dtype == torch.float8_e8m0fnu:
        scale_e8m0 = scale_e8m0.view(torch.uint8)
    return _quark_mx.dq_mxfp4(weight_packed, scale_e8m0, model_dtype)


# Dot-separated sibling scale suffix (DeepSeek-V4): ``<module>.weight`` has a
# companion ``<module>.scale`` rather than ``<module>.weight_scale_inv``.
_SIBLING_SCALE_SUFFIX = ".scale"


def _quantized_module_key(tensor_name: str) -> str | None:
    """
    Return the key identifying the quantized module a tensor belongs to, or
    ``None`` if the tensor is an independent (non-companion) weight.

    All companion tensors of one quantized module hang off a single ``.weight``
    parameter, regardless of format:

    - FP8 (DeepSeek-V3):   ``m.weight`` + ``m.weight_scale_inv``
    - compressed-tensors:  ``m.weight_packed`` + ``m.weight_scale`` +
                           ``m.weight_shape`` + ``m.weight_zero_point`` +
                           ``m.weight_g_idx`` + ``m.weight_global_scale``
    - NVFP4/scale-quant:   ``m.weight`` + ``m.weight_scale`` + ``m.weight_scale_2``

    Every such name contains the token ``.weight``; truncating at (and including)
    ``.weight`` collapses the whole family to the same key ``m.weight``. This is
    robust to nested suffixes (``_scale`` vs ``_weight_global_scale``) because it
    does not strip suffixes — it anchors on the ``.weight`` token.

    The dot-sibling convention (``m.weight`` + ``m.scale``) is the one case where
    the companion has no ``.weight`` token; it is mapped explicitly to ``m.weight``.

    Independent weights with no companion (e.g. fused ``m.mlp.experts.gate_up_proj``
    / ``down_proj`` in a MoE block, which carry no scale/packed tensors) contain no
    ``.weight`` token and are not a dot-sibling, so they return ``None`` and never
    group with anything.

    :param str tensor_name: Full tensor name from the weight map.

    :return: The ``<module>.weight`` key, or ``None`` for an independent weight.
    :rtype: str | None
    """
    weight_token = ".weight"
    index = tensor_name.find(weight_token)
    if index != -1:
        return tensor_name[: index + len(weight_token)]
    # Dot-separated sibling scale: "<module>.scale" belongs to "<module>.weight".
    if tensor_name.endswith(_SIBLING_SCALE_SUFFIX):
        return tensor_name[: -len(_SIBLING_SCALE_SUFFIX)] + weight_token
    if tensor_name.endswith((".input_global_scale", ".input_scale_2")):
        return tensor_name.rsplit(".", 1)[0] + weight_token
    return None


def _weight_map_has_cross_shard_dependency(weight_map: dict[str, str]) -> bool:
    """
    Return ``True`` if any quantized module has its tensors (the base weight plus
    its companion dequantization tensors such as scale, packed weight, shape,
    zero-point) spread across more than one safetensors shard file.

    Tensors are grouped by their quantized-module key (:func:`_quantized_module_key`),
    which collapses every member of a quantized module — across FP8, compressed-tensors,
    NVFP4, and sibling-scale layouts — to a single ``<module>.weight`` key. Independent
    weights that carry no companion tensors (e.g. fused ``gate_up_proj`` / ``down_proj``
    in a MoE FFN block) return ``None`` and are never grouped, so they are never falsely
    flagged.

    :param dict[str, str] weight_map: Tensor name to shard filename mapping from
        ``model.safetensors.index.json``.

    :return: ``True`` if at least one quantized module spans multiple shards.
    :rtype: bool
    """
    # module key -> set of shard files that hold any tensor of this module.
    module_to_shard_files: dict[str, set[str]] = {}
    for tensor_name, shard_filename in weight_map.items():
        module_key = _quantized_module_key(tensor_name)
        if module_key is None:
            continue
        module_to_shard_files.setdefault(module_key, set()).add(shard_filename)

    return any(len(shard_files) > 1 for shard_files in module_to_shard_files.values())


def _build_cross_file_scale_inv_cache(
    model_dir_path: str,
    weight_map: dict[str, str],
    device: str | torch.device,
) -> dict[str, torch.Tensor]:
    """
    Pre-load scale_inv tensors that are stored in different files from their weights.

    This function analyzes the weight_map to identify weight/scale_inv pairs that are
    stored in different safetensor files, then pre-loads those scale_inv tensors into
    a cache for efficient access during dequantization.

    :param str model_dir_path: Path to the model directory containing safetensor files.
    :param dict[str, str] weight_map: Dictionary mapping tensor names to safetensor filenames.

    :return: Dictionary mapping scale_inv tensor names to their tensors (only for cross-file cases).
    :rtype: dict[str, torch.Tensor]
    """
    # Find all scale_inv tensors that are in different files from their weights
    cross_file_scale_invs: dict[str, str] = {}  # scale_inv_name -> file_name

    for tensor_name, file_name in weight_map.items():
        if tensor_name.endswith("_scale_inv"):
            # This is a scale_inv tensor, find its corresponding weight
            weight_name = tensor_name[:-10]  # Remove "_scale_inv" suffix
            if weight_name in weight_map:
                weight_file = weight_map[weight_name]
                if weight_file != file_name:
                    # Weight and scale_inv are in different files
                    cross_file_scale_invs[tensor_name] = file_name

    if not cross_file_scale_invs:
        return {}

    logger.info(f"Found {len(cross_file_scale_invs)} scale_inv tensors in different files from their weights")

    # Group scale_inv tensors by their file for efficient loading
    file_to_scale_invs: dict[str, list[str]] = {}
    for scale_inv_name, file_name in cross_file_scale_invs.items():
        if file_name not in file_to_scale_invs:
            file_to_scale_invs[file_name] = []
        file_to_scale_invs[file_name].append(scale_inv_name)

    # Load scale_inv tensors from each file (to CPU to save GPU memory)
    scale_inv_cache: dict[str, torch.Tensor] = {}
    for file_name, scale_inv_names in file_to_scale_invs.items():
        file_path = os.path.join(model_dir_path, file_name)
        logger.info(f"Pre-loading {len(scale_inv_names)} scale_inv tensors from {file_name}")
        try:
            with safe_open(file_path, framework="pt", device="cpu") as f:  # type: ignore[no-untyped-call]
                for scale_inv_name in scale_inv_names:
                    scale_inv_cache[scale_inv_name] = f.get_tensor(scale_inv_name)
        except Exception:
            logger.error(f"Failed to pre-load scale_inv tensors from {file_name}")

    logger.info(f"Pre-loaded {len(scale_inv_cache)} cross-file scale_inv tensors into cache (CPU)")
    return scale_inv_cache


def _get_non_quantized_tensor_names_from_model_safetensors(
    pretrained_model_path: str,
) -> set[str]:
    """
    Collect non-quantized (floating-point) tensor names from all safetensor files in a model directory.

    Scans each ``.safetensors`` file and returns tensor names whose dtype
    is one of ``torch.float16``, ``torch.bfloat16``, or ``torch.float32``, excluding any
    tensor whose name contains ``"scale"``.

    :param str pretrained_model_path: Path to the pretrained model directory.

    :return: A set of non-quantized tensor names across all safetensor shards.
    :rtype: set[str]
    """

    def _get_non_quantized_tensors_from_safetensor(file_path: str) -> list[str] | None:
        """
        Retrieve the names of non-quantized (floating-point) tensors from a safetensor file.

        Iterates over all tensors in the file and returns those whose dtype is one of
        ``torch.float16``, ``torch.bfloat16``, or ``torch.float32``, excluding any
        tensor whose name contains ``"scale"``.

        :param str file_path: Path to the ``.safetensors`` file.

        :return: A list of tensor names that are not quantized, or ``None`` if the file
            could not be read.
        """
        non_quantized_tensors = []
        try:
            with safe_open(file_path, framework="pt") as f:  # type: ignore[no-untyped-call]
                all_tensor_names = f.keys()  # noqa: SIM118 - SafeOpen requires .keys()
                for tensor_name in all_tensor_names:
                    tensor_dtype = f.get_slice(tensor_name).get_dtype()
                    if "scale" not in tensor_name and tensor_dtype in _FLOATING_POINT_DTYPE_STRS:
                        non_quantized_tensors.append(tensor_name)
        except Exception as e:
            logger.error(f"Error reading safetensor: {e}")
            return None
        return non_quantized_tensors

    safetensor_files = _get_safetensor_files(pretrained_model_path)
    non_quantized_tensor_names: set[str] = set()
    for safetensor_path in safetensor_files:
        shard_result = _get_non_quantized_tensors_from_safetensor(safetensor_path)
        if shard_result is not None:
            non_quantized_tensor_names.update(shard_result)
    return non_quantized_tensor_names


def _collect_rotation_tensor_names(pretrained_model_path: str) -> tuple[set[str], set[str]]:
    """Collect Linear weight and bias tensor names in a single shard pass.

    Combines :func:`_collect_linear_weight_tensor_names` and
    :func:`_collect_bias_tensor_names` to avoid opening every shard twice
    when the rotation planner needs both sets.

    :param str pretrained_model_path: Path to the pretrained model directory.

    :return: ``(linear_weight_names, bias_tensor_names)`` where
        ``linear_weight_names`` contains ``*.weight`` tensors that pass
        the Linear heuristic and are >=2-D (used by the rotation planner to
        resolve rotation targets), and ``bias_tensor_names`` contains all
        ``*.bias`` tensors (used to guard R2 output-channel rotation on
        biased ``v_proj`` layers).
    :rtype: tuple[set[str], set[str]]
    """
    linear_weight_names: set[str] = set()
    bias_tensor_names: set[str] = set()
    for safetensor_path in _get_safetensor_files(pretrained_model_path):
        try:
            with safe_open(safetensor_path, framework="pt") as f:  # type: ignore[no-untyped-call]
                for tensor_name in f.keys():  # noqa: SIM118 - SafeOpen requires .keys()
                    if _is_linear_weight_in_file(f, tensor_name):
                        linear_weight_names.add(tensor_name)
                    elif tensor_name.endswith(".bias"):
                        bias_tensor_names.add(tensor_name)
        except Exception as e:
            logger.error(f"Error reading safetensor while collecting rotation tensor names: {e}")
    return linear_weight_names, bias_tensor_names


def _collect_tensor_names_matching_quark_exclude(
    pretrained_model_path: str,
    quant_config: QConfig,
    source_floating_names: set[str] | None = None,
) -> set[str]:
    """
    Collect tensor names matching ``quant_config.exclude`` patterns from all safetensor files.

    Scans each ``.safetensors`` file in the model directory and filters Linear
    weight tensor names that match any exclusion pattern specified in the
    quantization configuration.

    :param str pretrained_model_path: Path to the pretrained model directory.
    :param QConfig quant_config: Quantization configuration containing ``exclude`` patterns.
    :param set[str] | None source_floating_names: Optional output set, filled with the
        subset of the returned names that the source checkpoint stores at floating-point
        precision. Peeked from the same open shard, so asking for it costs no extra pass.
        Classifying the excluded weight by its own dtype is what keeps a module whose name
        merely contains ``"scale"`` (``rescale_proj``) from being mistaken for a companion
        scale tensor.

    :return: Tensor names that match the exclusion patterns.
    :rtype: set[str]
    """

    def _get_safetensor_excluded_module_names(
        safetensor_path: str,
        quant_config: QConfig,
    ) -> tuple[list[str], list[str]] | None:
        """
        Get excluded tensor names from a single safetensor file.

        Iterates over all tensors in the file and returns tensor names of Linear
        weight tensors that match any pattern in ``quant_config.exclude``.

        :param str safetensor_path: Path to the ``.safetensors`` file.
        :param QConfig quant_config: Quantization configuration containing ``exclude`` patterns.

        :return: ``(excluded names, those of them stored floating point)``, or ``None`` if
            the file could not be read.
        :rtype: tuple[list[str], list[str]] | None
        """
        excluded_tensor_names = []
        floating_tensor_names = []
        try:
            with safe_open(safetensor_path, framework="pt") as f:  # type: ignore[no-untyped-call]
                all_tensor_names = f.keys()  # noqa: SIM118 - SafeOpen requires .keys()
                for tensor_name in all_tensor_names:
                    if not _is_linear_weight_in_file(f, tensor_name, allow_embed=True):
                        continue
                    weight_name = tensor_name.removesuffix("_packed")
                    module_name = _convert_linear_weight_tensor_name_to_module_name(weight_name)
                    if any(fnmatch.fnmatch(module_name, pattern) for pattern in quant_config.exclude):
                        excluded_tensor_names.append(weight_name)
                        if _peek_dtype_str(f, tensor_name) in _FLOATING_POINT_DTYPE_STRS:
                            floating_tensor_names.append(tensor_name)
        except Exception as e:
            logger.error(f"Error reading safetensor: {e}")
            return None
        return excluded_tensor_names, floating_tensor_names

    safetensor_files = _get_safetensor_files(pretrained_model_path)
    excluded_tensor_names: set[str] = set()
    for safetensor_path in safetensor_files:
        shard_result = _get_safetensor_excluded_module_names(safetensor_path, quant_config)
        if shard_result is None:
            continue
        shard_excluded, shard_floating = shard_result
        excluded_tensor_names.update(shard_excluded)
        if source_floating_names is not None:
            source_floating_names.update(shard_floating)
    return excluded_tensor_names


def _converted_weight_names(
    f: Any,
    tensor_name: str,
    weight_converters: list[Any] | None,
) -> list[tuple[str, int]] | None:
    """Obtain the post-weight-conversion names a source tensor produces.

    If ``tensor_name`` matches a ``WeightConverter`` source pattern, run the
    same converter operations the quantize path runs on a ``meta`` tensor of
    the peeked shape (no weight data is loaded), and return ``(generated name,
    ndim)`` for each output.

    :return: List of ``(generated_name, ndim)`` pairs if a converter transforms this
        tensor, else ``None``.
    :rtype: list[tuple[str, int]] | None
    """
    if not weight_converters:
        return None
    if not any(tensor_name.endswith(c.source_patterns[0]) for c in weight_converters):
        return None
    shape = _peek_shape(f, tensor_name)
    if shape is None:
        return None
    meta = torch.empty(shape, device="meta")
    converted = _apply_weight_converters({tensor_name: meta}, weight_converters, log=False)
    return [(name, tensor.ndim) for name, tensor in converted.items()]


def _resolve_excluded_module_names(
    pretrained_model_path: str,
    quant_config: QConfig,
    weight_converters: list[Any] | None = None,
) -> set[str]:
    """Resolve ``quant_config.exclude`` patterns to exact post-weight-conversion
    module names (same names the quantize path matches on).

    The quantize pass applies ``weight_converters`` (splitting fused MoE experts into
    per-expert Linears) before checking exclusion, but the source checkpoint only
    stores the fused tensor names that can fail the plain-Linear name filter (in
    ``_is_linear_weight_tensor``). Resolving exclusion against the fused source names
    can therefore incorrectly drop some excluded tensors from the exported config. This
    resolver expands fused tensors through the converters first, to keep ``config.json``
    consistent with the quantized weights.

    :param str pretrained_model_path: Path to the source model directory.
    :param QConfig quant_config: Quantization config holding the ``exclude`` patterns.
    :param list | None weight_converters: Converters applied before quantization, if any.

    :return: Resolved excluded module names (post weight conversion).
    :rtype: set[str]
    """
    exclude = quant_config.exclude
    module_names: set[str] = set()
    for safetensor_path in _get_safetensor_files(pretrained_model_path):
        try:
            with safe_open(safetensor_path, framework="pt") as f:  # type: ignore[no-untyped-call]
                for tensor_name in f.keys():  # noqa: SIM118 - SafeOpen requires .keys()
                    converted = _converted_weight_names(f, tensor_name, weight_converters)
                    if converted is None:
                        if not _is_linear_weight_in_file(f, tensor_name, allow_embed=True):
                            continue
                        candidates: list[str] = [tensor_name.removesuffix("_packed")]
                    else:
                        # Transformed: consider each generated Linear weight
                        candidates = [
                            name
                            for name, ndim in converted
                            if _is_linear_weight_tensor(name, allow_embed=True) and ndim >= 2
                        ]
                    for weight_name in candidates:
                        module_name = _convert_linear_weight_tensor_name_to_module_name(weight_name)
                        if any(fnmatch.fnmatch(module_name, pattern) for pattern in exclude):
                            module_names.add(module_name)
        except Exception as e:
            logger.error(f"Error reading safetensor: {e}")
    return module_names


def _expand_converted_module_names(
    source_tensor_names: set[str],
    weight_converters: list[Any] | None,
    pretrained_model_path: str,
) -> set[str]:
    """Post-weight-conversion module names for the subset of ``source_tensor_names`` that a
    ``WeightConverter`` splits.

    Plain tensors that no converter transforms contribute nothing (covered by
    `_convert_linear_weight_tensor_names_to_module_names`. This only recovers the modules that
    the plain-Linear name filter drops, so callers can ``union`` it into a source-name-derived
    module set to make that set converter-aware. Returns an empty set when no converters.

    :param set[str] source_tensor_names: Source tensor names to expand (only those a converter
        matches are expanded; the rest are ignored).
    :param list | None weight_converters: Converters applied before quantization, if any.
    :param str pretrained_model_path: Path to the source model directory (for shape peeking).

    :return: Per-expert module names split from the matched fused tensors.
    :rtype: set[str]
    """
    if not weight_converters:
        return set()
    wanted = set(source_tensor_names)
    module_names: set[str] = set()
    for safetensor_path in _get_safetensor_files(pretrained_model_path):
        try:
            with safe_open(safetensor_path, framework="pt") as f:  # type: ignore[no-untyped-call]
                for tensor_name in f.keys():  # noqa: SIM118 - SafeOpen requires .keys()
                    if tensor_name not in wanted:
                        continue
                    converted = _converted_weight_names(f, tensor_name, weight_converters)
                    if converted is None:
                        continue
                    for weight_name, ndim in converted:
                        if _is_linear_weight_tensor(weight_name, allow_embed=True) and ndim >= 2:
                            module_names.add(_convert_linear_weight_tensor_name_to_module_name(weight_name))
        except Exception as e:
            logger.error(f"Error reading safetensor: {e}")
    return module_names


def _non_quantized_module_names(
    pretrained_model_path: str,
    weight_converters: list[Any] | None = None,
) -> set[str]:
    """Module names of source weights stored unquantized in source, including fused tensors
    expanded to individual modules.

    :param str pretrained_model_path: Path to the source model directory.
    :param list | None weight_converters: Converters applied before quantization, if any.

    :return: Module names that are floating-point in the source checkpoint.
    :rtype: set[str]
    """
    non_quantized_tensor_names = _get_non_quantized_tensor_names_from_model_safetensors(pretrained_model_path)
    module_names = _convert_linear_weight_tensor_names_to_module_names(non_quantized_tensor_names)
    module_names |= _expand_converted_module_names(non_quantized_tensor_names, weight_converters, pretrained_model_path)
    return module_names


def _assert_no_fused_quantized_experts(
    pretrained_model_path: str,
    weight_converters: list[Any] | None,
) -> None:
    """Reject keep_excluded_layers_as_original_model_state=True re-export of a source that stores MoE
    experts *fused and already quantized*.

    Both recovery (``_recover_fp8_weights`` pairs a scale only with a ``{base}.weight`` sibling) and
    keep-original preservation assume the split per-expert ``.weight``/``.scale`` layout. A fused
    quantized expert would not be dequantized or preserved (its scale is dropped), so any emitted
    per-layer config could not match the on-disk bytes. A fused weight is detected by a
    converter-matched tensor that has either scale convention as a sibling: ``{name}.scale``
    (MXFP4, DeepSeek-style FP8) or ``{name}_scale_inv`` (standard HF block FP8).

    :raises NotImplementedError: if any converter-matched fused weight has a sibling scale.
    """
    if not weight_converters:
        return
    # Gather names from every shard first (a fused weight and its scale may be written to
    # different shards)
    all_tensor_names: set[str] = set()
    for safetensor_path in _get_safetensor_files(pretrained_model_path):
        try:
            with safe_open(safetensor_path, framework="pt") as f:  # type: ignore[no-untyped-call]
                all_tensor_names.update(f.keys())  # noqa: SIM118 - SafeOpen requires .keys()
        except Exception as e:
            logger.error(f"Error reading safetensor: {e}")
    for tensor_name in sorted(all_tensor_names):
        if not any(tensor_name.endswith(c.source_patterns[0]) for c in weight_converters):
            continue
        scale_name = next(
            (
                f"{tensor_name}{suffix}"
                for suffix in (".scale", "_scale_inv")
                if f"{tensor_name}{suffix}" in all_tensor_names
            ),
            None,
        )
        if scale_name is not None:
            raise NotImplementedError(
                "file2file quantization with keep_excluded_layers_as_original_model_state=True does "
                "not support a source that stores MoE experts fused and already quantized (found "
                f"'{tensor_name}' with sibling '{scale_name}'). Recovery and keep-original "
                "preservation require the split '.weight'/'.scale' layout; split the fused experts "
                "in the source first, or export without keep_excluded_layers_as_original_model_state."
            )


def _collect_mxfp4_source_module_names(
    pretrained_model_path: str,
    excluded_tensor_names: set[str],
) -> set[str]:
    """Collect module names from ``excluded_tensor_names`` whose on-disk weights
    use the MXFP4 wire format.

    A single source ``quantization_config["fmt"]`` field describes the whole
    checkpoint with one dtype, but mixed-format checkpoints (e.g. DeepSeek-V4
    with Block FP8 shared experts and MXFP4 routed experts) violate that assumption.
    This inspects each excluded Linear weight's actual (weight, sibling ``.scale``)
    dtype pair via ``_is_mxfp4_source_pattern`` so an excluded MXFP4 layer is
    described as MXFP4 in the emitted config instead of inheriting the source ``fmt``.

    :param str pretrained_model_path: Path to the source checkpoint directory.
    :param set[str] excluded_tensor_names: Tensor names (with ``.weight`` suffix)
        to check; typically the result of ``_collect_tensor_names_matching_quark_exclude``.
    :return: Module names (stripped ``.weight``) from ``excluded_tensor_names``
        that are MXFP4 on disk.
    :rtype: set[str]
    """
    mxfp4_module_names: set[str] = set()
    for safetensor_path in _get_safetensor_files(pretrained_model_path):
        try:
            with safe_open(safetensor_path, framework="pt") as f:  # type: ignore[no-untyped-call]
                all_keys = set(f.keys())  # noqa: SIM118 - SafeOpen requires .keys()
                # Only check the subset of weights in excluded_tensor_names that
                # are present in this shard.
                excluded_in_this_shard = excluded_tensor_names & all_keys
                for weight_name in excluded_in_this_shard:
                    sibling_scale_name = f"{weight_name.removesuffix('.weight')}.scale"
                    if sibling_scale_name not in all_keys:
                        continue
                    if _is_mxfp4_source_pattern(
                        _peek_dtype_str(f, weight_name),
                        _peek_dtype_str(f, sibling_scale_name),
                        _peek_shape(f, weight_name),
                        _peek_shape(f, sibling_scale_name),
                    ):
                        mxfp4_module_names.add(_convert_linear_weight_tensor_name_to_module_name(weight_name))
        except Exception as e:
            logger.error(f"Error reading safetensor: {e}")
    return mxfp4_module_names


def _resolve_presharded_chunk_rows(
    weight_name: str,
    presharded_weights: dict[str, int] | None,
) -> int | None:
    """Look up the presharded ``chunk_rows`` for ``weight_name``.

    ``presharded_weights`` maps fnmatch-style globs to per-chunk row counts.
    Used to thread layout information into ``_weight_dequant_fp8`` for
    presharded TP checkpoints whose chunk row count is not a multiple of
    the FP8 block size (e.g. MiMo-V2.5-Pro fused QKV: chunk_rows=3392,
    block_size=128, 3392 % 128 = 64 != 0). Without this, ``_weight_dequant_fp8``
    silently corrupts the rows on each side of every chunk boundary.
    """
    if not presharded_weights:
        return None
    for pattern, cr in presharded_weights.items():
        if fnmatch.fnmatch(weight_name, pattern):
            return int(cr)
    return None


def _resolve_fp8_weight_block_size(hf_quant_config_dict: dict[str, Any]) -> tuple[int, int]:
    """Resolve positive row and column block sizes, defaulting to legacy 128x128 FP8."""
    weight_block_size = hf_quant_config_dict.get("weight_block_size")
    if weight_block_size is None:
        return (128, 128)
    if type(weight_block_size) is int:
        weight_block_size = (weight_block_size, weight_block_size)
    if (
        isinstance(weight_block_size, list | tuple)
        and len(weight_block_size) == 2
        and all(type(size) is int and size > 0 for size in weight_block_size)
    ):
        return (weight_block_size[0], weight_block_size[1])
    raise ValueError(
        "FP8 file-to-file dequantization expects weight_block_size to be a positive int "
        "or a length-2 sequence of positive ints, "
        f"but got {weight_block_size!r}."
    )


def _validate_block_fp8_sibling_scale(f: Any, weight_name: str, scale_name: str, block_size: tuple[int, int]) -> None:
    weight_shape = _peek_shape(f, weight_name)
    if _peek_dtype_str(f, weight_name) != "F8_E4M3" or weight_shape is None or len(weight_shape) != 2:
        raise ValueError(f"FP8 scale '{scale_name}' requires a 2-D E4M3 weight '{weight_name}'.")
    expected = tuple((size + block - 1) // block for size, block in zip(weight_shape, block_size, strict=True))
    scale_shape = _peek_shape(f, scale_name)
    scale_dtype = _peek_dtype_str(f, scale_name)
    if scale_dtype != "F32" or scale_shape != expected:
        raise ValueError(
            f"FP8 scale '{scale_name}' must be float32 with shape {expected}, got {scale_dtype} with shape {scale_shape}."
        )


def _recover_fp8_weights(
    safetensor_path: str,
    quant_config: QConfig,
    hf_quant_config_dict: dict[str, Any],
    device: str | torch.device,
    keep_excluded_layers_as_original_model_state: bool,
    *,
    model_dtype: torch.dtype,
    weight_map: dict[str, str] | None = None,
    scale_inv_cache: dict[str, torch.Tensor] | None = None,
    keep_original_model_state_tensor_names_set: set[str] | None = None,
    presharded_weights: dict[str, int] | None = None,
) -> dict[str, torch.Tensor]:
    """
    Recover weights from FP8 quantized format.

    This function handles the dequantization of weights stored in FP8 format.
    FP8 Linear weights are identified by having a corresponding ``_scale_inv`` tensor
    in the weight_map.

    When ``scale_inv_cache`` is provided, the function can retrieve ``_scale_inv`` tensors
    from the cache if they are not in the same file as the weight.

    Memory efficient: loads and processes tensors one at a time using safe_open,
    avoiding loading the entire file into GPU memory at once.

    :param str safetensor_path: Path to the safetensor file.
    :param QConfig quant_config: Quark quantization configuration used for layer-level
        include/exclude policy during recovery.
    :param dict hf_quant_config_dict: Source model quantization configuration dictionary.
        Its ``weight_block_size`` specifies the source FP8 scale layout.
    :param dict[str, str] | None weight_map: Dictionary mapping tensor names to safetensor
        filenames. Used to determine if a weight has a corresponding scale_inv tensor.
        Defaults to ``None``.
    :param dict[str, torch.Tensor] | None scale_inv_cache: Pre-loaded cache of scale_inv
        tensors that are stored in different files from their weights. Defaults to ``None``.
    :param str | torch.device device: Device to load tensors onto (e.g., ``"cuda"``, ``"cuda:0"``, ``"cpu"``).
    :param bool keep_excluded_layers_as_original_model_state: If ``True``, excluded layers retain their original
        (pre-quantized) weights during recovery instead of being skipped or zeroed out.
    :param set[str] | None keep_original_model_state_tensor_names_set: Tensor names that must bypass FP8
        dequantization and keep source tensors unchanged. Defaults to ``None``.
    :param torch.dtype model_dtype: Floating-point dtype used for pass-through tensors
        (excluded layers not re-quantized by Quark). Dequantized FP8 weights are
        always returned as ``float32`` to preserve precision for downstream quantizers.
    :param dict[str, int] | None presharded_weights: Optional ``{glob: chunk_rows}``
        map identifying weight tensors stored in a presharded TP layout
        (i.e. row-wise concatenation of ``n_chunks`` chunks of
        ``chunk_rows`` rows each, with each chunk's ``_scale_inv``
        computed independently). Required when ``chunk_rows`` is not a
        multiple of the FP8 block size — without this hint,
        ``_weight_dequant_fp8`` corrupts the rows around every chunk
        boundary. Globs are matched via ``fnmatch.fnmatch`` against the
        full safetensor weight name (e.g.
        ``"*.self_attn.qkv_proj.weight"``).

    :return: Dictionary of tensor name to tensor with dequantized weights.
    :rtype: dict[str, torch.Tensor]
    """
    if hf_quant_config_dict.get("quant_method") != "fp8":
        raise ValueError(
            f"Expected FP8 quantization config, but got quant_method='{hf_quant_config_dict.get('quant_method')}'."
        )

    recovered_tensors: dict[str, torch.Tensor] = {}
    fp8_weight_count = 0
    fp4_weight_count = 0
    device_str = str(device)
    keep_input_model_format_tensor_name_set = keep_original_model_state_tensor_names_set or set()
    fp8_weight_block_size = _resolve_fp8_weight_block_size(hf_quant_config_dict)
    # A source adapter can declare a strict, single-format sibling-scale layout.
    strict_sibling_suffix = hf_quant_config_dict.get("_quark_fp8_sibling_scale_suffix")
    sibling_suffix = strict_sibling_suffix or _SIBLING_SCALE_SUFFIX

    # Fall back to a hint embedded in the source model's quantization_config
    # if the caller did not pass one explicitly. This lets model authors
    # advertise presharded layouts via config.json without any API change.
    if presharded_weights is None:
        embedded = hf_quant_config_dict.get("presharded_weights")
        if isinstance(embedded, dict):
            presharded_weights = {str(k): int(v) for k, v in embedded.items()}

    with safe_open(safetensor_path, framework="pt", device=device_str) as f:  # type: ignore[no-untyped-call]
        all_keys = set(f.keys())

        for weight_name in all_keys:
            scale_inv_name = f"{weight_name}_scale_inv"
            sibling_scale_name = (
                weight_name.removesuffix(".weight") + sibling_suffix if weight_name.endswith(".weight") else None
            )
            if strict_sibling_suffix is not None:
                # Native Mistral scales must be paired with their weights in this shard.
                if weight_name.endswith(strict_sibling_suffix):
                    owner = weight_name.removesuffix(strict_sibling_suffix) + ".weight"
                    if owner not in all_keys:
                        raise ValueError(f"FP8 scale '{weight_name}' has no matching weight in '{safetensor_path}'.")
                    continue
                if sibling_scale_name is None or sibling_scale_name not in all_keys:
                    if _peek_dtype_str(f, weight_name) == "F8_E4M3":
                        scale_shard = (weight_map or {}).get(sibling_scale_name) if sibling_scale_name else None
                        detail = f" (indexed in '{scale_shard}')" if scale_shard is not None else ""
                        raise ValueError(
                            f"FP8 weight '{weight_name}' is missing a same-shard '{sibling_suffix}' scale "
                            f"in '{safetensor_path}'{detail}."
                        )
                    recovered_tensors[weight_name] = f.get_tensor(weight_name)
                    continue
                _validate_block_fp8_sibling_scale(f, weight_name, sibling_scale_name, fp8_weight_block_size)
                local_fp8_scale_name = sibling_scale_name
                is_mxfp4_source = False
            else:
                if weight_name.endswith("_scale_inv"):
                    continue
                if weight_name.endswith(_SIBLING_SCALE_SUFFIX):
                    owner = weight_name.removesuffix(_SIBLING_SCALE_SUFFIX) + ".weight"
                    if owner in all_keys:
                        continue

                # DeepSeek-V4 can store packed MXFP4 weights with a sibling `.scale`.
                is_mxfp4_source = (
                    sibling_scale_name is not None
                    and sibling_scale_name in all_keys
                    and _is_mxfp4_source_pattern(
                        _peek_dtype_str(f, weight_name),
                        _peek_dtype_str(f, sibling_scale_name),
                        _peek_shape(f, weight_name),
                        _peek_shape(f, sibling_scale_name),
                    )
                )
                local_fp8_scale_name = scale_inv_name

            # Keep excluded layers in original model format (e.g., FP8 weight + scale_inv)
            if keep_excluded_layers_as_original_model_state and weight_name in keep_input_model_format_tensor_name_set:
                if is_mxfp4_source:
                    # MXFP4 packed bytes + e8m0 sibling scale:
                    # Bit-reinterpret I8 to U8 so downstream MXFP4 consumers see
                    # the standard U8 container, and rename the scale to
                    # `<weight>_scale` without dequantize.
                    weight_tensor = f.get_tensor(weight_name)
                    if weight_tensor.dtype == torch.int8:
                        weight_tensor = weight_tensor.contiguous().view(torch.uint8)
                    recovered_tensors[weight_name] = weight_tensor
                    quark_scale_name = f"{weight_name}_scale"
                    recovered_tensors[quark_scale_name] = f.get_tensor(sibling_scale_name)
                    continue
                recovered_tensors[weight_name] = f.get_tensor(weight_name)
                quark_scale_name = f"{weight_name}_scale"
                if local_fp8_scale_name in all_keys:
                    recovered_tensors[quark_scale_name] = f.get_tensor(local_fp8_scale_name)
                elif sibling_scale_name is not None and sibling_scale_name in all_keys:
                    # DeepSeek-V4: scale stored as "{base}.scale" alongside "{base}.weight"
                    recovered_tensors[quark_scale_name] = f.get_tensor(sibling_scale_name)
                elif scale_inv_cache is not None and scale_inv_name in scale_inv_cache:
                    # Cross-shard _scale_inv: pre-loaded by _build_cross_file_scale_inv_cache;
                    # mirrors the same cache lookup in the dequantization branch below.
                    # .to(device) is required: cache tensors are pre-loaded independently of
                    # safe_open, so they may be on a different device than the target.
                    recovered_tensors[quark_scale_name] = scale_inv_cache[scale_inv_name].to(device)
                continue
            if strict_sibling_suffix is not None or _is_linear_weight_in_file(f, weight_name):
                chunk_rows = _resolve_presharded_chunk_rows(weight_name, presharded_weights)
                # Pass ``chunk_rows`` only when explicitly set; block size always
                # follows the source checkpoint's FP8 layout.
                _extra_kwargs: dict[str, Any] = {"block_size": fp8_weight_block_size}
                if chunk_rows is not None:
                    _extra_kwargs["chunk_rows"] = chunk_rows

                if is_mxfp4_source:
                    # Non-excluded MXFP4 source weight: dequantize to ``model_dtype``
                    assert sibling_scale_name is not None
                    weight = f.get_tensor(weight_name)
                    scale = f.get_tensor(sibling_scale_name)
                    recovered_tensors[weight_name] = _dequantize_mxfp4_source(weight, scale, model_dtype)
                    fp4_weight_count += 1
                    del weight, scale
                    _empty_cache_if_cuda(device)
                elif local_fp8_scale_name in all_keys:
                    # Load the local scale and dequantize.
                    weight = f.get_tensor(weight_name)
                    scale_inv = f.get_tensor(local_fp8_scale_name)
                    recovered_tensors[weight_name] = _weight_dequant_fp8(
                        weight,
                        scale_inv,
                        **_extra_kwargs,
                    )
                    fp8_weight_count += 1
                    # Free tensors immediately after dequantization
                    del weight, scale_inv
                    _empty_cache_if_cuda(device)
                elif sibling_scale_name is not None and sibling_scale_name in all_keys:
                    # DeepSeek-V4 naming: scale stored as "{base}.scale" alongside "{base}.weight"
                    weight = f.get_tensor(weight_name)
                    scale_inv = f.get_tensor(sibling_scale_name)
                    recovered_tensors[weight_name] = _weight_dequant_fp8(
                        weight,
                        scale_inv,
                        **_extra_kwargs,
                    )
                    fp8_weight_count += 1
                    del weight, scale_inv
                    _empty_cache_if_cuda(device)
                elif scale_inv_cache is not None and scale_inv_name in scale_inv_cache:
                    # Load scale_inv from pre-loaded cache -> target device
                    weight = f.get_tensor(weight_name)
                    scale_inv = scale_inv_cache[scale_inv_name].to(device)
                    recovered_tensors[weight_name] = _weight_dequant_fp8(
                        weight,
                        scale_inv,
                        **_extra_kwargs,
                    )
                    fp8_weight_count += 1
                    del weight, scale_inv
                    _empty_cache_if_cuda(device)
                elif weight_map is not None and scale_inv_name not in weight_map:
                    # scale_inv not in weight_map means this weight is not FP8 quantized
                    # Just copy the weight as-is (e.g., bf16/fp16 linear weight)
                    recovered_tensors[weight_name] = f.get_tensor(weight_name)
                else:
                    # scale_inv should exist (in weight_map) but not found - error
                    raise ValueError(
                        f"FP8 weight '{weight_name}' found in '{os.path.basename(safetensor_path)}' "
                        f"but its scale_inv '{scale_inv_name}' is not in the same file "
                        f"and not found in pre-loaded cache. "
                        f"Please ensure model.safetensors.index.json exists and is correct."
                    )
            else:
                # Copy non-linear tensors as-is, preserving sibling scales when present.
                recovered_tensors[weight_name] = f.get_tensor(weight_name)
                if sibling_scale_name is not None and sibling_scale_name in all_keys:
                    recovered_tensors[f"{weight_name}_scale"] = f.get_tensor(sibling_scale_name)

    logger.info(
        f"Dequantized {fp8_weight_count} FP8 weights and {fp4_weight_count} MXFP4 weights, "
        f"total tensors: {len(recovered_tensors)}"
    )

    return recovered_tensors


def _recover_mxfp8_weights(
    safetensor_path: str,
    quant_config: QConfig,
    device: str | torch.device,
    keep_excluded_layers_as_original_model_state: bool,
    *,
    model_dtype: torch.dtype,
    hf_quant_config: dict[str, Any],
    weight_map: dict[str, str] | None,
) -> dict[str, torch.Tensor]:
    """Recover scaled FP8 payloads while keeping companions with their weight owner."""
    recovered: dict[str, torch.Tensor] = {}
    consumed: set[str] = set()

    def preserve(name: str) -> bool:
        return (
            keep_excluded_layers_as_original_model_state
            and _get_layer_quant_config_by_tensor_name(name, quant_config) is None
        )

    with ShardTensorReader(safetensor_path, weight_map, device) as reader:

        def inverse_global_scale(name: str) -> torch.Tensor:
            scale = reader.get_tensor(name).float()
            if not bool(torch.isfinite(scale).all()) or bool((scale <= 0).any()):
                raise ValueError(f"Invalid NVFP4 global scale '{name}': expected finite positive values")
            return scale.reciprocal()

        for packed_name in reader.local_keys:
            if not packed_name.endswith(".weight_packed"):
                continue
            if hf_quant_config.get("moe_quant_format") != "nvfp4-pack-quantized":
                raise ValueError(f"Unsupported packed source format for '{packed_name}'")
            name = packed_name.removesuffix("_packed")
            scale_name, global_name = name + "_scale", name + "_global_scale"
            packed, scale = reader.get_tensor(packed_name), reader.get_tensor(scale_name)
            global_scale = inverse_global_scale(global_name)
            input_name = name.removesuffix(".weight") + ".input_global_scale"
            if preserve(name):
                recovered.update({name: packed, scale_name: scale, name + "_scale_2": global_scale})
                if reader.exists(input_name):
                    recovered[name.removesuffix(".weight") + ".input_scale_2"] = inverse_global_scale(input_name)
            else:
                quantizer = get_real_quantizer(
                    qspec=FP4Block16ScaleE4M3Scheme().config.weight,
                    quantizer=None,
                    reorder=True,
                    real_quantized=True,
                    float_dtype=torch.float32,
                    device=torch.device(device),
                    scale_shape=[tuple(scale.shape), tuple(global_scale.shape)],
                )
                quantizer[0].scale, quantizer[1].scale = scale, global_scale
                recovered[name] = quantizer(packed)
            consumed.update((packed_name, scale_name, global_name, input_name))
        for name in reader.local_keys:
            if not name.endswith(".weight") or not reader.exists(name + "_scale_inv"):
                continue
            if _peek_dtype_str(reader.local_file, name) not in {"F8_E4M3", "F8_E5M2"}:
                continue
            if preserve(name):
                recovered[name] = reader.get_tensor(name)
                recovered[name + "_scale"] = reader.get_tensor(name + "_scale_inv")
                consumed.update((name, name + "_scale_inv"))
                continue
            weight = reader.get_tensor(name)
            scale = reader.get_tensor(name + "_scale_inv")
            spec = QTensorConfig(
                dtype=Dtype.fp8_e5m2 if weight.dtype == torch.float8_e5m2 else Dtype.fp8_e4m3,
                qscheme=QSchemeType.per_block,
                block_size=list(_resolve_fp8_weight_block_size(hf_quant_config)),
                observer_cls=PerBlock2DMinMaxObserver,
                symmetric=True,
                scale_type=ScaleType.float8_e8m0fnu,
                scale_format="e8m0",
                is_dynamic=False,
            )
            quantizer = get_real_quantizer(
                qspec=spec,
                quantizer=None,
                reorder=True,
                real_quantized=True,
                float_dtype=model_dtype,
                device=torch.device(device),
                scale_shape=tuple(scale.shape),
            )
            quantizer.scale = scale
            recovered[name] = quantizer(weight).to(model_dtype)
            consumed.update((name, name + "_scale_inv"))
        for name in reader.local_keys - consumed:
            owner = _quantized_module_key(name)
            if owner is not None and (reader.exists(owner) or reader.exists(owner + "_packed")):
                owner_shard = (weight_map or {}).get(owner, (weight_map or {}).get(owner + "_packed"))
                if owner_shard is not None and owner_shard != reader.local_shard:
                    continue
            recovered[name] = reader.get_tensor(name)
    return recovered


def _load_safetensor_with_recover(
    safetensor_path: str,
    quant_config: QConfig,
    device: str | torch.device,
    keep_excluded_layers_as_original_model_state: bool,
    *,
    model_dtype: torch.dtype,
    hf_model_config: dict[str, Any] | None = None,
    weight_map: dict[str, str] | None = None,
    scale_inv_cache: dict[str, torch.Tensor] | None = None,
    keep_original_model_state_tensor_names_set: set[str] | None = None,
    presharded_weights: dict[str, int] | None = None,
) -> dict[str, torch.Tensor]:
    """
    Load tensors from a safetensor file, automatically recovering quantized weights if needed.

    Source formats are determined by ``quant_method`` in hf_model_config:

    1. **compressed_tensors format** (``quant_method: "compressed-tensors"``):
       Weights stored with ``.weight_packed``, ``.weight_scale``, ``.weight_shape``,
       and ``.weight_zero_point`` suffixes. Requires hf_model_config with ``quantization_config``.

    2. **FP8 format** (``quant_method: "fp8"``):
       FP8 weights with ``_scale_inv`` suffix for scale tensors. Dequantized using Triton kernel.

    3. **MXFP8 format** (``quant_method: "mxfp8"``):
       E8M0-scaled FP8 weights and optional NVFP4 experts. Companions are read
       through the source index and normalized to Quark's scale convention.

    :param str safetensor_path: Path to the safetensor file.
    :param dict | None hf_model_config: Model config dict containing quantization configuration.
        Supports both ``hf_model_config["quantization_config"]`` (pure LLM) and
        ``hf_model_config["text_config"]["quantization_config"]`` (VLM/multimodal).
        Defaults to ``None``.
    :param dict[str, str] | None weight_map: Dictionary mapping tensor names to safetensor
        filenames. Used to determine if a weight has a corresponding scale_inv tensor.
        Defaults to ``None``.
    :param dict[str, torch.Tensor] | None scale_inv_cache: Pre-loaded cache of scale_inv
        tensors that are stored in different files from their weights. Used for FP8 format
        when weight and scale_inv are in different safetensor files. Defaults to ``None``.
    :param str | torch.device device: Device to load tensors onto (e.g., ``"cuda"``, ``"cuda:0"``, ``"cpu"``).
    :param bool keep_excluded_layers_as_original_model_state: If ``True``, excluded layers retain their original
        (pre-quantized) weights during recovery instead of being skipped or zeroed out.
        Defaults to ``True``.
    :param set[str] | None keep_original_model_state_tensor_names_set: Tensor names that must keep original
        source data and bypass recovery logic. Defaults to ``None``.
    :param torch.dtype model_dtype: Floating-point dtype used for pass-through tensors
        that are not re-quantized by Quark. Dequantized FP8 weights are always
        ``float32`` to preserve precision for downstream quantizers.

    :return: Dictionary of tensor name to tensor with decompressed/dequantized weights.
    :rtype: dict[str, torch.Tensor]
    """
    hf_quant_config_dict = get_quantization_config(hf_model_config)

    if hf_quant_config_dict is not None:
        hf_quant_method = hf_quant_config_dict.get("quant_method")

        if hf_quant_method == "mxfp8":
            return _recover_mxfp8_weights(
                safetensor_path,
                quant_config,
                device,
                keep_excluded_layers_as_original_model_state,
                model_dtype=model_dtype,
                hf_quant_config=hf_quant_config_dict,
                weight_map=weight_map,
            )

        if hf_quant_method == "fp8":
            # FP8 format: quant_method == "fp8"
            return _recover_fp8_weights(
                safetensor_path=safetensor_path,
                quant_config=quant_config,
                hf_quant_config_dict=hf_quant_config_dict,
                device=device,
                keep_excluded_layers_as_original_model_state=keep_excluded_layers_as_original_model_state,
                keep_original_model_state_tensor_names_set=keep_original_model_state_tensor_names_set,
                model_dtype=model_dtype,
                weight_map=weight_map,
                scale_inv_cache=scale_inv_cache,
                presharded_weights=presharded_weights,
            )

        elif hf_quant_method == "compressed-tensors":
            # compressed_tensors format: quant_method == "compressed-tensors"
            return _recover_compressed_tensors_weights(
                safetensor_path,
                quant_config,
                hf_quant_config_dict,
                device=device,
                keep_excluded_layers_as_original_model_state=keep_excluded_layers_as_original_model_state,
                keep_original_model_state_tensor_names_set=keep_original_model_state_tensor_names_set,
            )

    # No quantization config or unknown quant_method, load normally
    return load_file(safetensor_path, device=str(device))


def _single_stage_quantize_weight(
    tensor: torch.Tensor,
    tensor_name: str,
    layer_name: str,
    weight_config: QTensorConfig,
    quantized_tensors: dict[str, torch.Tensor],
    safetensor_filename: str,
) -> None:
    """
    Perform single-stage weight quantization and store the results.

    This function quantizes a weight tensor using a single ``QTensorConfig``,
    packs the quantized weight, and stores both the packed weight and its scale
    into ``quantized_tensors``.

    :param torch.Tensor tensor: The weight tensor to quantize.
    :param str tensor_name: The full tensor name (e.g., ``"model.layers.0.self_attn.q_proj.weight"``).
    :param str layer_name: The layer name (e.g., ``"model.layers.0.self_attn.q_proj"``).
    :param QTensorConfig weight_config: Quantization configuration for the weight.
    :param dict[str, torch.Tensor] quantized_tensors: Output dictionary to store quantized tensors (modified in-place).
    :param str safetensor_filename: The safetensor filename for weight map entries.

    :return: None
    """
    weight_config = copy.deepcopy(weight_config)
    if weight_config.scale_format != "e8m0" and weight_config.scale_type == ScaleType.float:
        weight_config.scale_type = ScaleType.float32

    dtype = weight_config.dtype
    quantizer = FakeQuantizeBase.get_fake_quantize(weight_config)
    quantizer.enable_observer()
    quantizer.disable_fake_quant()
    _ = quantizer(tensor)  # Initialize quantizer parameters
    qscheme = weight_config.qscheme
    round_method = weight_config.round_method
    axis = weight_config.ch_axis
    group_size = weight_config.group_size
    assert qscheme is not None, f"qscheme for {layer_name} must not be None"
    assert round_method is not None, f"round_method for {layer_name} must not be None"
    quantized_weight = quark.torch.kernel.scaled_real_quantize(
        dtype.value,
        tensor,
        quantizer.scale,
        quantizer.zero_point,
        axis,
        group_size,
        quantizer.quant_min,
        quantizer.quant_max,
        round_method.value,
        qscheme.value,
    )
    pack_method = create_pack_method(qscheme=qscheme.value, dtype=dtype.value)
    quantized_tensors[tensor_name] = pack_method.pack(quantized_weight, False)

    if weight_config.scale_format == "e8m0":
        # Convert scale to e8m0 format (MXFP4 standard).
        quantized_tensors[tensor_name + "_scale"] = to_e8m0_uint8(quantizer.scale).contiguous()
    else:
        quantized_tensors[tensor_name + "_scale"] = quantizer.scale.contiguous()


def _normalize_weight_scale_type(weight_config: QTensorConfig) -> QTensorConfig:
    """Deep-copy ``weight_config`` and pin a concrete float scale dtype (matches single-stage)."""
    weight_config = copy.deepcopy(weight_config)
    if weight_config.scale_format != "e8m0" and weight_config.scale_type == ScaleType.float:
        weight_config.scale_type = ScaleType.float32
    return weight_config


# The group pre-pass observes raw source weights, pre-quantized sources are not yet supported
_GROUP_OBSERVABLE_DTYPES = (torch.bfloat16, torch.float16, torch.float32, torch.float64)


def _require_per_tensor_group_weight_config(weight_config: Any, name: str) -> QTensorConfig:
    """Validate a shared-scale group's weight config: single-stage and per-tensor only."""
    if not isinstance(weight_config, QTensorConfig):
        raise ValueError(
            f"Shared-scale groups support single-stage weight configs only; got {type(weight_config)} for '{name}'."
        )
    if weight_config.qscheme != QSchemeType.per_tensor:
        raise NotImplementedError(
            f"Shared-scale groups currently support only per-tensor schemes; '{name}' uses "
            f"{weight_config.qscheme}. Block/per-channel formats (MXFP4, per-channel FP8) are not "
            f"yet supported."
        )
    return weight_config


def _grouped_quantize_weight(
    tensor: torch.Tensor,
    tensor_name: str,
    weight_config: QTensorConfig,
    scale: torch.Tensor,
    export_scale_name: str | None,
    quantized_tensors: dict[str, torch.Tensor],
) -> None:
    """Real-quantize a shared-scale group member using a precomputed group scale.

    Mirrors :func:`_single_stage_quantize_weight`, but injects the ``scale`` shared by all
    members of the logical weight instead of observing this shard alone -- so all shards of
    a sharded embedding table dequantize against one scale. The group's ``weight_scale`` is
    exported exactly once, on the anchor member (``export_scale_name`` not ``None``).

    :param torch.Tensor scale: The shared per-tensor scale computed over all group members.
    :param str | None export_scale_name: Full name to store the shared scale under, or
        ``None`` for non-anchor members (which store only the packed weight).
    """
    weight_config = _normalize_weight_scale_type(weight_config)
    dtype = weight_config.dtype
    qscheme = weight_config.qscheme
    round_method = weight_config.round_method
    assert qscheme is not None, f"qscheme for {tensor_name} must not be None"
    assert round_method is not None, f"round_method for {tensor_name} must not be None"

    # A throwaway forward initializes the static qparams (quant_min/quant_max, zero_point);
    # its per-shard scale is discarded in favor of the injected shared ``scale``.
    quantizer = FakeQuantizeBase.get_fake_quantize(weight_config)
    quantizer.enable_observer()
    quantizer.disable_fake_quant()
    _ = quantizer(tensor)

    shared_scale = scale.to(tensor.device)
    quantized_weight = quark.torch.kernel.scaled_real_quantize(
        dtype.value,
        tensor,
        shared_scale,
        quantizer.zero_point,
        weight_config.ch_axis,
        weight_config.group_size,
        quantizer.quant_min,
        quantizer.quant_max,
        round_method.value,
        qscheme.value,
    )
    pack_method = create_pack_method(qscheme=qscheme.value, dtype=dtype.value)
    quantized_tensors[tensor_name] = pack_method.pack(quantized_weight, False)

    if export_scale_name is not None:
        # Export the per-tensor scale as a rank-1 ``[1]`` tensor
        export_scale = shared_scale.reshape(1) if shared_scale.numel() == 1 else shared_scale
        if weight_config.scale_format == "e8m0":
            quantized_tensors[export_scale_name] = to_e8m0_uint8(export_scale).contiguous()
        else:
            quantized_tensors[export_scale_name] = export_scale.contiguous()


def _build_shared_group_scales(
    safetensor_files: list[str],
    quant_config: QConfig,
    weight_scale_groups: list[str],
    device: str | torch.device,
) -> dict[str, tuple[torch.Tensor, str | None]]:
    """Pre-pass: compute one shared scale per logical sharded-weight group.

    Each glob in ``weight_scale_groups`` selects the member weights of one or more logical
    weights (grouped by :func:`_shared_group_module_key`). Every member is streamed through a
    single :class:`FakeQuantizeBase` observer so the whole logical weight shares one scale,
    which is what a sharded embedding table (``<module>.shard_<i>.weight`` + one
    ``<module>.weight_scale``) requires and what per-shard quantization cannot express.

    Full-precision source weights and per-tensor schemes only. The scheme comes from the
    member's ``layer_quant_config`` entry (looked up via ``_get_layer_quant_config_by_tensor_name``,
    which lets an explicitly-named embedding past the Linear-only gate); a matched group with no
    such entry raises (skipping would let the main loop quantize each shard independently). A
    pre-quantized source is unsupported.

    :return: ``{member_tensor_name: (shared_scale, export_scale_name | None)}``. Exactly one
        member per logical weight (the anchor -- lexicographically smallest name) carries the
        export scale name; the rest carry ``None``.
    """
    # Collect member tensor names per logical module, remembering their source shard file.
    module_to_members: dict[str, list[tuple[str, str]]] = {}
    for path in safetensor_files:
        with safe_open(path, framework="pt", device="cpu") as f:  # type: ignore[no-untyped-call]
            for name in f.keys():  # noqa: SIM118 - SafeOpen requires .keys()
                if _is_scale_group_member(name, weight_scale_groups):
                    module_to_members.setdefault(_shared_group_module_key(name), []).append((name, path))

    group_scale_dict: dict[str, tuple[torch.Tensor, str | None]] = {}
    for module_key, members in module_to_members.items():
        sample_name = members[0][0]
        layer_config = _get_layer_quant_config_by_tensor_name(sample_name, quant_config)
        if layer_config is None:
            raise ValueError(
                f"Shared-scale group '{module_key}' matched weight_scale_groups but has no "
                f"layer_quant_config entry (or is excluded). Add a layer_quant_config pattern for "
                f"it and keep it out of exclude."
            )
        weight_config = _normalize_weight_scale_type(
            _require_per_tensor_group_weight_config(layer_config.weight, module_key)
        )

        quantizer = FakeQuantizeBase.get_fake_quantize(weight_config)
        quantizer.enable_observer()
        quantizer.disable_fake_quant()
        # Open each source shard once; a logical weight's members may span many shard files.
        file_to_names: dict[str, list[str]] = {}
        for name, path in members:
            file_to_names.setdefault(path, []).append(name)
        for path, names in file_to_names.items():
            with safe_open(path, framework="pt", device=str(device)) as f:  # type: ignore[no-untyped-call]
                for name in names:
                    member = f.get_tensor(name)
                    if member.dtype not in _GROUP_OBSERVABLE_DTYPES:
                        raise NotImplementedError(
                            f"Shared-scale group '{module_key}': source weight '{name}' has dtype "
                            f"{member.dtype}, which the observer cannot read. weight_scale_groups "
                            f"supports only full-precision source weights; a pre-quantized source "
                            f"needs source recovery before observation, which is not yet supported."
                        )
                    quantizer(member)

        shared_scale = quantizer.scale.detach().clone()
        anchor = min(name for name, _ in members)
        export_scale_name = module_key + ".weight_scale"
        logger.info(
            "Shared-scale group '%s': %d members share one scale, exported at '%s'.",
            module_key,
            len(members),
            export_scale_name,
        )
        for name, _ in members:
            group_scale_dict[name] = (shared_scale, export_scale_name if name == anchor else None)
    return group_scale_dict


def _scale_quantize_weight(
    tensor: torch.Tensor,
    tensor_name: str,
    layer_name: str,
    weight_config_stages: list[QTensorConfig],
    quantized_tensors: dict[str, torch.Tensor],
    safetensor_filename: str,
    device: str | torch.device,
) -> None:
    """
    Quantize a weight with a two-stage *scale-quant* spec and store the packed result.

    Unlike progressive (cascaded) quantization, the second stage of a scale-quant
    spec does not re-quantize the weight; it quantizes the first stage's per-group
    scale. This is the NVFP4 wire format used by NVIDIA Model-Optimizer and
    ``amd/Kimi-K2.6-NVFP4``:

    - first stage: FP4 per-group weight quantization (group_size 16, fp32 scale).
    - second stage: that per-group scale is itself quantized to FP8-E4M3, tied
      together by a single per-tensor global scale (scale-of-scale).

    To stay byte-identical with the regular (non file-to-file) export and avoid
    re-deriving the two-level scaling math, this reuses the same export machinery
    the regular path uses: build a :class:`SequentialRealQuantizer` from an
    observed :class:`SequentialQuantize` via :func:`get_real_quantizer`, then call
    ``to_real_quantize_params`` (packs the FP4 weight using the f32 block scale)
    followed by ``maybe_convert_and_transpose_scale`` (quantizes the block scale to
    FP8). This is the same order :meth:`ExportBuilder._real_quantize` uses.

    The output tensors stored are:

    - ``tensor_name``: U8-packed FP4 nibbles (2 codes per byte, inner dim halved).
    - ``tensor_name + "_scale"``: F8_E4M3 per-group block scale (the scale itself,
      quantized to FP8).
    - ``tensor_name + "_scale_2"``: F32 per-tensor global scale (scale-of-scale).

    :param torch.Tensor tensor: The weight tensor to quantize.
    :param str tensor_name: The full tensor name (e.g., ``"layers.0.ffn.experts.0.w1.weight"``).
    :param str layer_name: The layer name (e.g., ``"layers.0.ffn.experts.0.w1"``).
    :param list[QTensorConfig] weight_config_stages: List of exactly 2 ``QTensorConfig`` objects
        from ``ScaleQuantSpec.to_quantization_spec()`` (second stage has ``is_scale_quant=True``).
    :param dict[str, torch.Tensor] quantized_tensors: Output dictionary to store quantized tensors (modified in-place).
    :param str safetensor_filename: The safetensor filename for weight map entries.
    :param str | torch.device device: Device used for tensor operations, needed for cache cleanup.

    :return: None
    """
    assert len(weight_config_stages) == 2, (
        f"Scale-quant quantization for {layer_name} requires exactly 2 stages, got {len(weight_config_stages)}"
    )

    # Observe the weight with Quark's SequentialQuantize so all scales (including
    # the global combined-division scale set up in its __init__) are computed
    # exactly as the regular NVFP4 path does.
    sequential_quantizer = FakeQuantizeBase.get_fake_quantize(weight_config_stages, device=device)
    sequential_quantizer = sequential_quantizer.to(device)
    sequential_quantizer.enable_observer()
    sequential_quantizer.disable_fake_quant()
    with torch.no_grad():
        _ = sequential_quantizer(tensor.to(device))

    # Reuse the regular export path: build a SequentialRealQuantizer from the
    # observed quantizer, then pack the weight and the block scale in the same
    # order ExportBuilder._real_quantize uses.
    real_quantizer = get_real_quantizer(
        qspec=weight_config_stages,
        quantizer=sequential_quantizer,
        reorder=True,
        real_quantized=True,
        float_dtype=tensor.dtype,
        device=device,
    )

    # The global per-tensor scale (scale-of-scale) is the second stage's scale;
    # capture it as F32 before maybe_convert_and_transpose_scale mutates state.
    weight_scale_2 = real_quantizer[1].scale.contiguous()

    # to_real_quantize_params packs the FP4 weight using the still-f32 block scale;
    # maybe_convert_and_transpose_scale then quantizes the block scale to FP8.
    packed_weight = real_quantizer.to_real_quantize_params(tensor.to(device))
    real_quantizer.maybe_convert_and_transpose_scale()
    weight_scale_fp8 = real_quantizer[0].scale

    quantized_tensors[tensor_name] = packed_weight.contiguous()
    quantized_tensors[tensor_name + "_scale"] = weight_scale_fp8.contiguous()
    quantized_tensors[tensor_name + "_scale_2"] = weight_scale_2

    del packed_weight, weight_scale_fp8, real_quantizer, sequential_quantizer
    _empty_cache_if_cuda(device)


def _progressive_quantize_weight(
    tensor: torch.Tensor,
    tensor_name: str,
    layer_name: str,
    weight_config_stages: list[QTensorConfig],
    quantized_tensors: dict[str, torch.Tensor],
    safetensor_filename: str,
    device: str | torch.device,
) -> None:
    """
    Perform progressive (two-step) weight quantization and store the results.

    This function implements progressive quantization where the weight tensor is
    quantized in two stages. For example:

    1. First stage: quantize the original weight to FP8 using per-tensor quantization.
    2. Second stage: quantize the FP8 result to INT4 using per-channel quantization.

    The output tensors stored are:

    - ``tensor_name``: packed weight from the second stage.
    - ``tensor_name + "_scale"``: scale from the first stage (e.g., FP8 scale).
    - ``tensor_name + "_scale_2"``: scale from the second stage (e.g., INT4 scale).

    :param torch.Tensor tensor: The weight tensor to quantize.
    :param str tensor_name: The full tensor name (e.g., ``"model.layers.0.self_attn.q_proj.weight"``).
    :param str layer_name: The layer name (e.g., ``"model.layers.0.self_attn.q_proj"``).
    :param list[QTensorConfig] weight_config_stages: List of exactly 2 ``QTensorConfig`` objects
        from ``ProgressiveSpec.to_quantization_spec()``.
    :param dict[str, torch.Tensor] quantized_tensors: Output dictionary to store quantized tensors (modified in-place).
    :param str safetensor_filename: The safetensor filename for weight map entries.
    :param str | torch.device device: Device used for tensor operations, needed for cache cleanup.

    :return: None
    """
    assert len(weight_config_stages) == 2, (
        f"Progressive quantization for {layer_name} requires exactly 2 stages, got {len(weight_config_stages)}"
    )
    first_stage_config = copy.deepcopy(weight_config_stages[0])
    second_stage_config = copy.deepcopy(weight_config_stages[1])
    assert isinstance(first_stage_config, QTensorConfig), (
        f"First stage weight config for {layer_name} must be QTensorConfig"
    )
    assert isinstance(second_stage_config, QTensorConfig), (
        f"Second stage weight config for {layer_name} must be QTensorConfig"
    )

    for stage_config in (first_stage_config, second_stage_config):
        if stage_config.scale_format != "e8m0" and stage_config.scale_type == ScaleType.float:
            stage_config.scale_type = ScaleType.float32

    # Stage 1: Quantize the original weight (e.g., FP16/BF16 -> FP8)
    first_stage_quantizer = FakeQuantizeBase.get_fake_quantize(first_stage_config)
    first_stage_quantizer.enable_observer()
    first_stage_quantizer.disable_fake_quant()
    _ = first_stage_quantizer(tensor)  # Initialize first stage quantizer parameters

    assert first_stage_config.qscheme is not None, f"First stage qscheme for {layer_name} must not be None"
    assert first_stage_config.round_method is not None, f"First stage round_method for {layer_name} must not be None"

    first_stage_quantized_weight = quark.torch.kernel.scaled_real_quantize(
        first_stage_config.dtype.value,
        tensor,
        first_stage_quantizer.scale,
        first_stage_quantizer.zero_point,
        first_stage_config.ch_axis,
        first_stage_config.group_size,
        first_stage_quantizer.quant_min,
        first_stage_quantizer.quant_max,
        first_stage_config.round_method.value,
        first_stage_config.qscheme.value,
    )
    first_stage_scale = first_stage_quantizer.scale.contiguous()

    # Stage 2: Quantize the first stage output (e.g., FP8 -> INT4)
    # Convert to float for the second stage quantization
    first_stage_weight_as_float = first_stage_quantized_weight.float()
    second_stage_quantizer = FakeQuantizeBase.get_fake_quantize(second_stage_config)
    second_stage_quantizer.enable_observer()
    second_stage_quantizer.disable_fake_quant()
    _ = second_stage_quantizer(first_stage_weight_as_float)  # Initialize second stage quantizer parameters

    assert second_stage_config.qscheme is not None, f"Second stage qscheme for {layer_name} must not be None"
    assert second_stage_config.round_method is not None, f"Second stage round_method for {layer_name} must not be None"

    second_stage_quantized_weight = quark.torch.kernel.scaled_real_quantize(
        second_stage_config.dtype.value,
        first_stage_weight_as_float,
        second_stage_quantizer.scale,
        second_stage_quantizer.zero_point,
        second_stage_config.ch_axis,
        second_stage_config.group_size,
        second_stage_quantizer.quant_min,
        second_stage_quantizer.quant_max,
        second_stage_config.round_method.value,
        second_stage_config.qscheme.value,
    )

    # Pack the final quantized weight using second stage settings
    pack_method = create_pack_method(
        qscheme=second_stage_config.qscheme.value,
        dtype=second_stage_config.dtype.value,
    )
    quantized_tensors[tensor_name] = pack_method.pack(second_stage_quantized_weight, True)
    # Store first stage scale (e.g., FP8 scale)
    quantized_tensors[tensor_name + "_scale"] = first_stage_scale
    # Store second stage scale (e.g., INT4 scale)
    quantized_tensors[tensor_name + "_scale_2"] = second_stage_quantizer.scale.contiguous()

    # Free intermediate tensors
    del first_stage_quantized_weight, first_stage_weight_as_float, second_stage_quantized_weight
    _empty_cache_if_cuda(device)


def _quantize_and_save_safetensor_shard(
    safetensor_path: str,
    export_path: str,
    quant_config: QConfig,
    device: str | torch.device,
    *,
    keep_excluded_layers_as_original_model_state: bool,
    model_dtype: torch.dtype,
    keep_original_model_state_tensor_names_set: set[str] | None = None,
    excluded_source_floating_tensor_names: set[str] | None = None,
    weight_converters: list[Any] | None = None,
    input_scale_dict: dict[str, torch.Tensor] | None = None,
    hf_model_config: dict[str, Any] | None = None,
    source_weight_map: dict[str, str] | None = None,
    scale_inv_cache: dict[str, torch.Tensor] | None = None,
    presharded_weights: dict[str, int] | None = None,
    rotation_plan: RotationPlan | None = None,
    group_scale_dict: dict[str, tuple[torch.Tensor, str | None]] | None = None,
) -> dict[str, str]:
    """
    Quantize weights in a single safetensors shard file and save the result.

    This function loads tensors from the input safetensors file, quantizes weight tensors
    according to the quantization configuration, packs them, and exports to the output directory.
    Non-weight tensors (e.g., biases, layernorm parameters) are copied as-is.

    :param str safetensor_path: Path to the input safetensors file.
    :param str export_path: Directory path to export the quantized safetensors file.
    :param QConfig quant_config: Quantization configuration containing ``exclude`` patterns,
        ``layer_quant_config`` for layer-specific configs, and ``global_quant_config`` as default.
    :param bool keep_excluded_layers_as_original_model_state: If ``True``, excluded layers that
        must stay in the input checkpoint format bypass recovery and export rewriting.
    :param dict[str, torch.Tensor] | None input_scale_dict: Optional dictionary mapping
        layer names to their input scales. If provided and a matching key is found,
        the input scale will be exported alongside the weight. Defaults to ``None``.
    :param dict[str, Any] | None hf_model_config: Optional HuggingFace model config dictionary
        containing model metadata (e.g., architecture, hidden_size, num_layers).
        This config is stored for potential future use such as model-specific
        optimizations or metadata export. Defaults to ``None``.
    :param dict[str, str] | None source_weight_map: Dictionary mapping tensor names to safetensor
        filenames. Used to determine if a weight has a corresponding scale_inv tensor.
        Defaults to ``None``.
    :param dict[str, torch.Tensor] | None scale_inv_cache: Pre-loaded cache of scale_inv
        tensors that are stored in different files from their weights. Defaults to ``None``.
    :param torch.dtype model_dtype: Floating-point dtype to use for recovered FP8
        tensors in this shard. Defaults to explicit ``torch.bfloat16``.
    :param set[str] | None keep_original_model_state_tensor_names_set: Tensor names that must keep original
        source data and bypass recovery logic. Defaults to ``None``.
    :param set[str] | None excluded_source_floating_tensor_names: Names of excluded Linear
        weights that are already floating point in the source checkpoint. These are never
        dequantized, so they are written out at their source dtype instead of being
        normalized to ``model_dtype``. Defaults to ``None``.
    :param list | None weight_converters: Optional list of ``WeightConverter`` instances
        applied after recovery and before quantization. File-to-file mode supports
        only single-source converters.

    :return: Dictionary mapping every output tensor name produced by this shard to the
        safetensors filename it was written into.
    :rtype: dict[str, str]
    """
    safetensor_filename = os.path.basename(safetensor_path)
    logger.info(f"Loading {safetensor_filename}...")
    tensors = _load_safetensor_with_recover(
        safetensor_path=safetensor_path,
        quant_config=quant_config,
        device=device,
        keep_excluded_layers_as_original_model_state=keep_excluded_layers_as_original_model_state,
        hf_model_config=hf_model_config,
        weight_map=source_weight_map,
        scale_inv_cache=scale_inv_cache,
        keep_original_model_state_tensor_names_set=keep_original_model_state_tensor_names_set,
        model_dtype=model_dtype,
        presharded_weights=presharded_weights,
    )

    converted_from: dict[str, str] = {}
    if weight_converters:
        tensors = _apply_weight_converters(tensors, weight_converters, converted_from=converted_from)

    # Apply Hadamard rotation (model-free) to recovered weights before quantization.
    # Online rotations (R1/R4) additionally emit an ``input_rotation`` buffer that is
    # written into the shard so inference can reconstruct the matching activation
    # transform. R2 is a pure weight edit (no extra buffer).
    if rotation_plan is not None:
        rotated_tensors: dict[str, torch.Tensor] = {}
        rotation_buffers: dict[str, torch.Tensor] = {}
        for tensor_name, tensor in tensors.items():
            rotated, extra_buffers = apply_rotation_to_tensor(tensor_name, tensor, rotation_plan)
            rotated_tensors[tensor_name] = rotated
            rotation_buffers.update(extra_buffers)
        tensors = rotated_tensors
        # Merge in the rotation buffers so they are copied through as-is by the loop below.
        tensors.update(rotation_buffers)

    # Both name sets were resolved against the source checkpoint, so a converter that
    # renamed or split a tensor takes its outputs out of them. Follow the rename instead,
    # or an excluded weight loses its provenance the moment a converter touches it.
    preserved_names = set(keep_original_model_state_tensor_names_set or ())
    source_floating_names = set(excluded_source_floating_tensor_names or ())
    for generated_name, source_name in converted_from.items():
        if source_name in preserved_names:
            preserved_names.add(generated_name)
        if source_name in source_floating_names:
            source_floating_names.add(generated_name)

    quantized_tensors: dict[str, torch.Tensor] = {}
    shard_weight_map: dict[str, str] = {}

    # A run that only dequantizes (``bf16`` everywhere) and keeps the excluded layers writes those
    # layers in the source checkpoint format, so the output loads like the source model (e.g. with
    # Transformers). Their recovered tensors are replaced by the source tensors, original names included.
    keep_source_format = keep_excluded_layers_as_original_model_state and all(
        _is_bf16_weight_config(layer_config)
        for layer_config in (quant_config.global_quant_config, *quant_config.layer_quant_config.values())
    )

    for tensor_name, tensor in tensors.items():
        if keep_source_format and tensor_name.rsplit(".", 1)[0] + ".weight" in preserved_names:
            continue
        if tensor_name.endswith((".input_scale", ".input_global_scale")):
            # BF16 modules have no activation quantizer. Resolve the owning weight's config
            # even when the scale lives in another shard or precedes the weight in this one.
            weight_tensor_name = tensor_name.rsplit(".", 1)[0] + ".weight"
            if _is_bf16_weight_config(_get_layer_quant_config_by_tensor_name(weight_tensor_name, quant_config)):
                continue
        if tensor_name.endswith((".weight_packed", ".weight_shape")):
            continue
        if tensor_name.endswith((".weight_scale",)):
            # Force convert to quark format, no need to quantize
            quantized_tensors[tensor_name] = tensor
            weight_tensor_name = tensor_name[: -len("_scale")]
            quantized_tensors[weight_tensor_name] = tensors[weight_tensor_name]

        # Shared-scale group member: quantize with the scale precomputed over all
        # members in the pre-pass. The group's weight_scale is emitted once, on the
        # anchor member.
        if group_scale_dict is not None and tensor_name in group_scale_dict:
            group_layer_config = _get_layer_quant_config_by_tensor_name(
                tensor_name=tensor_name,
                quant_config=quant_config,
                tensor_loaded=tensor,
            )
            if group_layer_config is not None:
                group_weight_config = _require_per_tensor_group_weight_config(group_layer_config.weight, tensor_name)
                shared_scale, export_scale_name = group_scale_dict[tensor_name]
                _grouped_quantize_weight(
                    tensor=tensor,
                    tensor_name=tensor_name,
                    weight_config=group_weight_config,
                    scale=shared_scale,
                    export_scale_name=export_scale_name,
                    quantized_tensors=quantized_tensors,
                )
                continue

        layer_name = ".".join(tensor_name.split(".")[:-1])
        layer_config = _get_layer_quant_config_by_tensor_name(
            tensor_name=tensor_name,
            quant_config=quant_config,
            tensor_loaded=tensor,
        )

        if layer_config is not None:
            if _is_bf16_weight_config(layer_config):
                # ``bf16`` scheme: write the recovered (dequantized) weight as bfloat16, without a scale.
                if tensor.dtype not in (torch.float32, torch.float16, torch.bfloat16):
                    raise ValueError(
                        f"Cannot write '{tensor_name}' as bfloat16: it is stored as {tensor.dtype} and the "
                        "source checkpoint format is not recovered by file-to-file quantization "
                        f"(quant_method={(get_quantization_config(hf_model_config) or {}).get('quant_method')!r}). "
                        "Expected a recovered float32, float16 or bfloat16 weight."
                    )
                quantized_tensors[tensor_name] = tensor.to(torch.bfloat16)
                continue

            weight_config = layer_config.weight

            if isinstance(weight_config, list):
                # Two-stage weight config (a list[QTensorConfig]). Two distinct
                # semantics share this shape, distinguished by is_scale_quant on
                # the second stage:
                #   - scale-quant (NVFP4): the second stage quantizes the first
                #     stage's per-group scale, not the weight. Emits the packed
                #     NVFP4 wire format via _scale_quantize_weight.
                #   - progressive (e.g. FP8 -> INT4): the weight is quantized in
                #     two cascaded stages via _progressive_quantize_weight.
                if len(weight_config) == 2 and getattr(weight_config[1], "is_scale_quant", False):
                    _scale_quantize_weight(
                        tensor=tensor,
                        tensor_name=tensor_name,
                        layer_name=layer_name,
                        weight_config_stages=weight_config,
                        quantized_tensors=quantized_tensors,
                        safetensor_filename=safetensor_filename,
                        device=device,
                    )
                else:
                    _progressive_quantize_weight(
                        tensor=tensor,
                        tensor_name=tensor_name,
                        layer_name=layer_name,
                        weight_config_stages=weight_config,
                        quantized_tensors=quantized_tensors,
                        safetensor_filename=safetensor_filename,
                        device=device,
                    )
            else:
                # Single-stage quantization
                assert isinstance(weight_config, QTensorConfig), f"weight config for {layer_name} must be QTensorConfig"
                _single_stage_quantize_weight(
                    tensor=tensor,
                    tensor_name=tensor_name,
                    layer_name=layer_name,
                    weight_config=weight_config,
                    quantized_tensors=quantized_tensors,
                    safetensor_filename=safetensor_filename,
                )

            # Export input scale if provided (common for both progressive and single-stage)
            if input_scale_dict is not None:
                if layer_name in input_scale_dict:
                    input_scale = input_scale_dict[layer_name]
                    input_scale_key = layer_name + ".input_scale"
                    quantized_tensors[input_scale_key] = input_scale.contiguous()
                else:
                    logger.warning(f"Input scale not found for layer: {layer_name}")
        else:
            # Only recovered Linear weights (dequantized to a higher precision and
            # not re-quantized this pass) are brought back to model_dtype here.
            # Non-Linear tensors that never go through quantization -- embeddings
            # and norms -- pass through untouched, as do excluded-layer weights and
            # their scales preserved verbatim in the source quantized wire format.
            # Excluded weights that were already floating point in the source went
            # through no dequantization at all, so they keep their source dtype: a
            # single model_dtype cannot represent a checkpoint that mixes, say, bf16
            # projections with an fp32 router.
            is_preserved_original = keep_excluded_layers_as_original_model_state and (
                tensor_name in preserved_names
                or (tensor_name.endswith("_scale") and tensor_name[: -len("_scale")] in preserved_names)
            )
            if (
                not is_preserved_original
                and tensor_name not in source_floating_names
                and _is_linear_weight_tensor(tensor_name)
                and tensor.is_floating_point()
                and tensor.dtype != model_dtype
            ):
                tensor = tensor.to(model_dtype)
            quantized_tensors[tensor_name] = tensor

    if keep_source_format:
        with safe_open(safetensor_path, framework="pt", device="cpu") as source_shard:  # type: ignore[no-untyped-call]
            for tensor_name in source_shard.keys():  # noqa: SIM118 - safe_open requires .keys()
                if tensor_name.rsplit(".", 1)[0] + ".weight" in preserved_names:
                    quantized_tensors[tensor_name] = source_shard.get_tensor(tensor_name)

    # Free device memory before saving
    del tensors
    _empty_cache_if_cuda(device)

    # Every tensor actually written to this shard -- weights plus all quantization
    # companions (_scale, _scale_2, input_scale, ...) produced above -- must be
    # recorded in the weight_map so the output index mirrors the saved file exactly.
    for output_tensor_name in quantized_tensors:
        shard_weight_map[output_tensor_name] = safetensor_filename

    output_path = os.path.join(export_path, safetensor_filename)
    save_file(quantized_tensors, output_path)
    output_size_mb = os.path.getsize(output_path) / (1024 * 1024)
    logger.info(f"Saved {safetensor_filename} ({output_size_mb:.1f}MB)")
    return shard_weight_map


@dataclasses.dataclass
class _QuantizeWorkerArgs:
    """
    Arguments passed to each worker process in the multi-device quantization path.

    Bundling all parameters into a dataclass eliminates the fragile positional
    argument list that ``concurrent.futures.ProcessPoolExecutor.submit`` would
    otherwise require, making call-site mismatches a type-checker error rather
    than a silent runtime bug.
    """

    safetensor_paths: list[str]
    export_path: str
    quant_config: QConfig
    device: str | torch.device
    keep_excluded_layers_as_original_model_state: bool
    model_dtype: torch.dtype
    keep_original_model_state_tensor_names_set: set[str]
    excluded_source_floating_tensor_names: set[str]
    weight_converters: list[Any] | None
    hf_model_config: dict[str, Any] | None
    source_weight_map: dict[str, str] | None
    scale_inv_cache: dict[str, torch.Tensor] | None
    presharded_weights: dict[str, int] | None
    rotation_plan: RotationPlan | None
    total_shards: int
    shard_global_indices: list[int]


def _quantize_shards_on_device(worker_args: "_QuantizeWorkerArgs") -> dict[str, str]:
    """
    Process a subset of safetensors shards on a single device.

    Intended to run inside a worker process spawned by
    ``quantize_model_per_safetensor`` when multiple devices are available.
    Each worker receives a non-overlapping slice of the full shard list.

    :param _QuantizeWorkerArgs worker_args: All arguments for this worker,
        bundled to avoid a fragile positional argument list across the
        process boundary.

    :return: Merged weight_map covering all shards processed by this worker.
    :rtype: dict[str, str]
    """
    merged_weight_map: dict[str, str] = {}
    for local_index, safetensor_path in enumerate(worker_args.safetensor_paths):
        global_index = worker_args.shard_global_indices[local_index]
        logger.info(
            "Processing %d/%d: %s",
            global_index + 1,
            worker_args.total_shards,
            os.path.basename(safetensor_path),
        )
        shard_weight_map = _quantize_and_save_safetensor_shard(
            safetensor_path=safetensor_path,
            export_path=worker_args.export_path,
            quant_config=worker_args.quant_config,
            device=worker_args.device,
            keep_excluded_layers_as_original_model_state=worker_args.keep_excluded_layers_as_original_model_state,
            model_dtype=worker_args.model_dtype,
            keep_original_model_state_tensor_names_set=worker_args.keep_original_model_state_tensor_names_set,
            excluded_source_floating_tensor_names=worker_args.excluded_source_floating_tensor_names,
            weight_converters=worker_args.weight_converters,
            hf_model_config=worker_args.hf_model_config,
            source_weight_map=worker_args.source_weight_map,
            scale_inv_cache=worker_args.scale_inv_cache,
            presharded_weights=worker_args.presharded_weights,
            rotation_plan=worker_args.rotation_plan,
        )
        merged_weight_map.update(shard_weight_map)
    return merged_weight_map


def _resolve_legacy_positional_device_arg(
    legacy_device_args: tuple[str | torch.device, ...],
    device: str | torch.device | None,
    function_name: str,
) -> str | torch.device:
    """
    Preserve older positional ``device`` callers after adding keyword-only options.

    :param tuple[str | torch.device, ...] legacy_device_args: Extra positional args after
        ``keep_excluded_layers_as_original_model_state``.
    :param str | torch.device | None device: Keyword ``device`` value.
    :param str function_name: Name used in error messages.

    :return: Resolved device value.
    :rtype: str | torch.device
    """
    if not legacy_device_args:
        return "cuda" if device is None else device
    if len(legacy_device_args) > 1:
        raise TypeError(
            f"{function_name} accepts at most one positional argument after "
            "'keep_excluded_layers_as_original_model_state'; pass weight_converters and device by keyword."
        )
    if device is not None:
        raise TypeError(f"{function_name} got device specified both positionally and by keyword.")
    return legacy_device_args[0]


@profile_scope(ProfileStep.FILE_TO_FILE_QUANTIZATION)
def quantize_model_per_safetensor(
    pretrained_model_path: str,
    quant_config: QConfig,
    save_path: str,
    keep_excluded_layers_as_original_model_state: bool = False,
    *legacy_device_args: str | torch.device,
    weight_converters: list[Any] | None = None,
    device: str | torch.device | list[str | torch.device] | None = None,
    presharded_weights: dict[str, int] | None = None,
) -> None:
    """
    Quantize model weights by processing each safetensors file independently.

    This function enables memory-efficient quantization of large models by processing
    one safetensors shard at a time, rather than loading the entire model into memory.
    The quantized shards and all configuration files (``config.json``,
    ``model.safetensors.index.json``, tokenizer files, etc.) are written to ``save_path``.

    When ``device`` is a list of more than one device, shards are distributed evenly across
    the devices and processed in parallel using ``concurrent.futures.ProcessPoolExecutor``,
    one worker process per device.  Each worker writes its output shards directly to
    ``save_path`` (no inter-process tensor transfer), and the per-shard weight-map dicts
    are merged in the main process after all workers finish.

    For FP8 models where weight and scale_inv tensors may be stored in different files,
    this function pre-loads the cross-file scale_inv tensors into a cache before processing.

    :param str pretrained_model_path: Path to the pretrained model directory
        containing safetensors files.
    :param QConfig quant_config: Quantization configuration specifying dtype, exclusions,
        and per-layer settings.
    :param str save_path: Directory path to save the quantized safetensors files.
    :param bool keep_excluded_layers_as_original_model_state: If ``True``, tensors already
        quantized in the source checkpoint but excluded from Quark quantization retain
        their original model-state format in the export.
    :param list | None weight_converters: Optional list of ``WeightConverter`` instances
        to transform tensors after precision recovery (e.g., split fused ``gate_up_proj``
        into ``gate_proj`` + ``up_proj``). Applied per-shard before quantization.
        File-to-file mode supports only single-source converters.
        Defaults to ``None``.
    :param str | torch.device | list | None device: Device(s) for tensor operations.
        Pass a single device (e.g., ``"cuda"``, ``"cuda:0"``, ``"cpu"``) for single-device
        mode (the default, ``"cuda"`` when ``None``). Pass a list (e.g.,
        ``["cuda:0", "cuda:1"]``) to distribute shards round-robin across those devices and
        quantize them in parallel, one worker process per device.
        Legacy positional callers may still pass ``device`` after
        ``keep_excluded_layers_as_original_model_state``.
    :param dict[str, int] | None presharded_weights: Optional ``{glob: chunk_rows}``
        map for presharded TP checkpoints. Defaults to ``None``.
    """
    if isinstance(device, list):
        if legacy_device_args:
            raise TypeError(
                "quantize_model_per_safetensor: cannot combine a device list with legacy positional device args."
            )
        if len(device) == 0:
            raise ValueError("quantize_model_per_safetensor: 'device' list must not be empty.")
        effective_devices: list[str | torch.device] = list(device)
    else:
        resolved_device: str | torch.device = _resolve_legacy_positional_device_arg(
            legacy_device_args,
            device,
            "quantize_model_per_safetensor",
        )
        effective_devices = [resolved_device]

    # Pre-load cross-file scale_inv tensors into cache (only for FP8 models)
    source_weight_map: dict[str, str] | None = None
    scale_inv_cache: dict[str, torch.Tensor] | None = None
    hf_model_config = _get_hf_model_config(pretrained_model_path)
    index_name = _get_checkpoint_index(hf_model_config)
    is_native_mistral = index_name == MISTRAL_INDEX_FILE
    if is_native_mistral and any(
        _is_bf16_weight_config(layer_config)
        for layer_config in (quant_config.global_quant_config, *quant_config.layer_quant_config.values())
    ):
        raise NotImplementedError("Native Mistral file-to-file does not support BF16 export.")
    model_dtype = _get_model_dtype_from_hf_model_config(hf_model_config)

    quant_config_dict = get_quantization_config(hf_model_config)
    is_fp8_model = quant_config_dict is not None and quant_config_dict.get("quant_method") == "fp8"

    if is_fp8_model and any(not str(d).startswith("cuda") for d in effective_devices):
        logger.error(
            "FP8 model dequantization requires a CUDA device (Triton kernel), "
            f"but got device='{effective_devices[0]}'. Please use device='cuda' or 'cuda:<id>'."
        )
        return

    # Multi-device FP8 is not supported yet. Reject it at entry so an FP8 job is never
    # accepted on a path that cannot complete, instead of failing partway through.
    # (Internal tracking: issue #6219.)
    if is_fp8_model and len(effective_devices) > 1:
        error_message = (
            "Multi-device (parallel) quantization is not supported for FP8 source models yet. "
            "Please quantize this FP8 model on a single device, e.g. device='cuda:0'."
        )
        logger.error(error_message)
        raise ValueError(error_message)

    # Guard: save_path must differ from the source model directory to prevent
    # accidentally overwriting the original checkpoint.
    if os.path.realpath(save_path) == os.path.realpath(pretrained_model_path):
        raise ValueError(f"save_path '{save_path}' must differ from pretrained_model_path '{pretrained_model_path}'.")

    # Resolve the (optional) Hadamard rotation plan once, model-free, before the shard
    # loop. Raises for unsupported rotation modes (trainable/offline-R1/r3/random) or when
    # an online rotation target is also excluded from quantization.
    rotation_plan: RotationPlan | None = None
    if quant_config.get_rotation_config() is not None:
        _linear_names, _bias_names = _collect_rotation_tensor_names(pretrained_model_path)
        rotation_plan = build_rotation_plan(
            quant_config,
            dict(hf_model_config),
            _linear_names,
            _bias_names,
        )

    output_weight_map: dict[str, str] = {}
    safetensor_files = _get_safetensor_files(pretrained_model_path)
    logger.info(f"Found {len(safetensor_files)} safetensors files to process")

    if not safetensor_files:
        logger.warning("No safetensors files found in '%s'; nothing to quantize.", pretrained_model_path)
        return

    # Reject an unsupported source before anything is written
    if keep_excluded_layers_as_original_model_state:
        _assert_no_fused_quantized_experts(pretrained_model_path, weight_converters)

    # Start from a clean output directory. This guarantees that partial results
    # from a previous interrupted run are never mixed with the current one,
    # making the output predictable and failure cleanup trivial.
    if os.path.exists(save_path):
        shutil.rmtree(save_path)
    os.makedirs(save_path)

    # Split the excluded Linear weights by what the source checkpoint actually holds:
    # already-quantized ones may need their original wire format preserved, while
    # floating-point ones are never dequantized and must keep their source dtype. One
    # shard pass answers both, since the split is a property of each weight's own dtype.
    excluded_source_floating_tensor_names: set[str] = set()
    excluded_tensor_names = _collect_tensor_names_matching_quark_exclude(
        pretrained_model_path, quant_config, source_floating_names=excluded_source_floating_tensor_names
    )
    keep_original_model_state_tensor_names_set: set[str] = (
        excluded_tensor_names - excluded_source_floating_tensor_names
        if keep_excluded_layers_as_original_model_state
        else set()
    )

    num_devices = len(effective_devices)
    # Clamp active device count to number of shards: extra devices would get no work.
    active_device_count = min(num_devices, len(safetensor_files))
    if active_device_count < num_devices:
        logger.warning(
            "%d devices requested but only %d shards available; %d device(s) will not be used.",
            num_devices,
            len(safetensor_files),
            num_devices - active_device_count,
        )
    active_devices = effective_devices[:active_device_count]

    # Load the index once for recovery and the cross-shard dependency check.
    source_weight_map = _load_weight_map(pretrained_model_path, index_name)
    if source_weight_map is not None:
        logger.info(f"Loaded weight_map with {len(source_weight_map)} entries from {index_name}")

    if is_fp8_model and not is_native_mistral and source_weight_map is not None:
        scale_inv_cache = _build_cross_file_scale_inv_cache(
            pretrained_model_path, source_weight_map, device=active_devices[0]
        )

    # Some recovery paths cannot read companions from shards assigned to another worker.
    if active_device_count > 1 and (not source_weight_map or _weight_map_has_cross_shard_dependency(source_weight_map)):
        logger.warning(
            "Cross-shard tensor dependencies detected (or no index file found); "
            "falling back to single-device quantization to ensure data completeness."
        )
        active_device_count = 1
        active_devices = active_devices[:1]

    # Shared-scale groups (``QConfig.weight_scale_groups``) need every member of a logical weight
    # (e.g. all shards of a sharded embedding, which may span many shard files) to be observed
    # together to derive one scale. Force single-device so the pre-pass and the quantize pass share
    # one process, then precompute the per-member scales once up front.
    weight_scale_groups = quant_config.weight_scale_groups
    group_scale_dict: dict[str, tuple[torch.Tensor, str | None]] | None = None
    if weight_scale_groups:
        if active_device_count > 1:
            logger.warning(
                "weight_scale_groups requires a shared observer across shards; "
                "falling back to single-device quantization."
            )
            active_device_count = 1
            active_devices = active_devices[:1]
        group_scale_dict = _build_shared_group_scales(
            safetensor_files, quant_config, weight_scale_groups, active_devices[0]
        )

    if active_device_count <= 1:
        # Single-device path: process shards serially. Covers both device="cuda" and
        # device=["cuda:0"] (single-element list) to keep one stable code path.
        try:
            for index, safetensor_path in enumerate(safetensor_files):
                logger.info(f"Processing {index + 1}/{len(safetensor_files)}: {os.path.basename(safetensor_path)}")
                shard_weight_map = _quantize_and_save_safetensor_shard(
                    safetensor_path=safetensor_path,
                    export_path=save_path,
                    quant_config=quant_config,
                    device=active_devices[0],
                    keep_excluded_layers_as_original_model_state=keep_excluded_layers_as_original_model_state,
                    model_dtype=model_dtype,
                    keep_original_model_state_tensor_names_set=keep_original_model_state_tensor_names_set,
                    excluded_source_floating_tensor_names=excluded_source_floating_tensor_names,
                    weight_converters=weight_converters,
                    hf_model_config=hf_model_config,
                    source_weight_map=source_weight_map,
                    scale_inv_cache=scale_inv_cache,
                    presharded_weights=presharded_weights,
                    rotation_plan=rotation_plan,
                    group_scale_dict=group_scale_dict,
                )
                output_weight_map.update(shard_weight_map)
        except Exception:
            try:
                shutil.rmtree(save_path)
            except OSError:
                logger.warning("Failed to remove partial output directory: %s", save_path)
            raise
    else:
        # Multi-device path: distribute shards round-robin across devices and run one
        # worker process per device.
        logger.info(f"Launching {active_device_count} worker processes for {len(safetensor_files)} shards")
        # shard_global_indices[w] holds the global shard indices for worker w,
        # used for accurate progress logging inside each worker.
        shard_buckets: list[list[str]] = [[] for _ in range(active_device_count)]
        shard_global_indices: list[list[int]] = [[] for _ in range(active_device_count)]
        for shard_index, safetensor_path in enumerate(safetensor_files):
            worker_index = shard_index % active_device_count
            shard_buckets[worker_index].append(safetensor_path)
            shard_global_indices[worker_index].append(shard_index)

        # ``hf_model_config`` is a read-only ``MappingProxyType`` (see
        # ``_get_hf_model_config``), which cannot be pickled for the "spawn" workers.
        # Convert it to a plain, deep-copied dict once so every worker receives a
        # picklable, independent copy.
        picklable_hf_model_config = copy.deepcopy(dict(hf_model_config)) if hf_model_config is not None else None

        # Use "spawn" to avoid forking a process that may already have an
        # initialised CUDA context; forking after CUDA init is undefined behaviour.
        _spawn_context = multiprocessing.get_context("spawn")
        worker_futures = []
        try:
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=active_device_count, mp_context=_spawn_context
            ) as executor:
                for worker_index, (worker_device, worker_shards) in enumerate(
                    zip(active_devices, shard_buckets, strict=True)
                ):
                    worker_args = _QuantizeWorkerArgs(
                        safetensor_paths=worker_shards,
                        export_path=save_path,
                        quant_config=quant_config,
                        device=worker_device,
                        keep_excluded_layers_as_original_model_state=keep_excluded_layers_as_original_model_state,
                        model_dtype=model_dtype,
                        keep_original_model_state_tensor_names_set=keep_original_model_state_tensor_names_set,
                        excluded_source_floating_tensor_names=excluded_source_floating_tensor_names,
                        weight_converters=weight_converters,
                        hf_model_config=picklable_hf_model_config,
                        source_weight_map=source_weight_map,
                        scale_inv_cache=scale_inv_cache,
                        presharded_weights=presharded_weights,
                        rotation_plan=rotation_plan,
                        total_shards=len(safetensor_files),
                        shard_global_indices=shard_global_indices[worker_index],
                    )
                    future = executor.submit(_quantize_shards_on_device, worker_args)
                    worker_futures.append(future)

                for future in concurrent.futures.as_completed(worker_futures):
                    worker_weight_map = future.result()
                    output_weight_map.update(worker_weight_map)
        except Exception:
            # save_path was created empty at the start of this run, so removing
            # it entirely on failure leaves no partial state behind.
            try:
                shutil.rmtree(save_path)
            except OSError:
                logger.warning("Failed to remove partial output directory: %s", save_path)
            raise

    # Free the cache after processing
    if scale_inv_cache is not None:
        del scale_inv_cache
        _empty_cache_if_cuda(active_devices[0])

    # Same condition as in ``_quantize_and_save_safetensor_shard``: a ``bf16``-only run that keeps the
    # excluded layers writes them in the source format, so its config stays in the source format too.
    keep_source_format = keep_excluded_layers_as_original_model_state and all(
        _is_bf16_weight_config(layer_config)
        for layer_config in (quant_config.global_quant_config, *quant_config.layer_quant_config.values())
    )
    export_quant_config: QConfig | dict[str, Any] | None
    if keep_source_format:
        export_quant_config = (
            _finalize_bf16_quant_config(quant_config, output_weight_map, quant_config_dict)
            if keep_original_model_state_tensor_names_set and quant_config_dict is not None
            else None
        )
    else:
        quant_config = _build_exclude_aware_quant_config(
            pretrained_model_path,
            quant_config,
            hf_model_config,
            keep_excluded_layers_as_original_model_state,
            weight_converters=weight_converters,
        )
        export_quant_config = _finalize_bf16_quant_config(quant_config, output_weight_map)

    _export_config(
        pretrained_model_path,
        export_quant_config,
        save_path,
        output_weight_map,
        hf_model_config,
    )


def _copy_json_and_py_files(
    src_dir: str, dst_dir: str, *, skip_names: tuple[str, ...] = (), skip_private: bool = False
) -> None:
    """
    Copy all non-safetensors files and directories from source to destination directory.

    This function copies configuration files (e.g., ``config.json``, ``tokenizer.json``),
    custom Python files (e.g., ``modeling_*.py``), and subdirectories required for model loading.
    It excludes ``.safetensors`` files and README markdown files.

    :param str src_dir: Source directory containing files to copy.
    :param str dst_dir: Destination directory to copy files to. Created if not exists.
    :param tuple[str, ...] skip_names: Top-level files or directories to exclude by name.
    :param bool skip_private: Omit top-level dot entries and the bytecode directory.

    :return: None
    """
    os.makedirs(dst_dir, exist_ok=True)
    for filename in os.listdir(src_dir):
        if filename in skip_names or (skip_private and (filename.startswith(".") or filename == "__pycache__")):
            continue
        src_path = os.path.join(src_dir, filename)
        dst_path = os.path.join(dst_dir, filename)
        # Handle directories
        if os.path.isdir(src_path):
            shutil.copytree(src_path, dst_path, dirs_exist_ok=True)
            continue
        # Skip .safetensors files
        if filename.endswith(".safetensors"):
            continue
        # Skip readme markdown files
        if filename.lower().endswith(".md") and "readme" in filename.lower():
            continue
        shutil.copy2(src_path, dst_path)


def _export_safetensors_index(save_path: str, weight_map: dict[str, str], index_name: str = _HF_INDEX_FILE) -> None:
    """
    Export the safetensors index for the selected checkpoint layout.

    This function creates the HuggingFace-compatible index file that maps tensor names
    to their corresponding safetensors shard files, along with metadata about total size.

    :param str save_path: Directory path containing the safetensors files.
    :param dict[str, str] weight_map: Dictionary mapping tensor names to safetensors filenames.

    :return: None
    """
    total_size = 0
    for safetensor_file in set(weight_map.values()):
        file_path = os.path.join(save_path, safetensor_file)
        if os.path.exists(file_path):
            total_size += os.path.getsize(file_path)

    index_data = {"metadata": {"total_size": total_size}, "weight_map": weight_map}
    with open(os.path.join(save_path, index_name), "w") as f:
        json.dump(index_data, f, ensure_ascii=False, indent=4)


def _remove_quantization_config(config: dict[str, Any]) -> None:
    """
    Recursively remove all quantization_config entries regardless of format.

    This removes any key named "quantization_config" found at any level
    of the config dictionary, supporting compressed-tensors, GPTQ, AWQ,
    and any other quantization formats.

    :param dict config: Model config dictionary to modify in-place.
    :return: None
    """
    keys_to_delete = []
    for key, value in config.items():
        if key == "quantization_config":
            keys_to_delete.append(key)
        elif isinstance(value, dict):
            _remove_quantization_config(value)

    for key in keys_to_delete:
        del config[key]


def _serialize_file2file_quant_config(quant_config: QConfig) -> dict[str, Any]:
    config = quant_config.to_dict()
    config["export"] = {
        "kv_cache_group": [],
        "min_kv_scale": 0.0,
        "pack_method": "reorder",
        "weight_format": "real_quantized",
        "weight_merge_groups": None,
    }
    # File-to-file resolves exclude to exact module names before export.
    config["exclude"] = sorted(quant_config.exclude)
    return config


def _export_quant_config(
    hf_model_config: dict[str, Any],
    quant_config: QConfig | dict[str, Any] | None,
    save_path: str,
) -> None:
    """
    Export the model configuration with quantization settings.

    This function takes the HuggingFace model config, adds quantization configuration
    and export settings, then saves the updated config to the output directory.

    :param dict[str, Any] hf_model_config: HuggingFace model config dictionary (passed from caller).
    :param QConfig | dict | None quant_config: Quantization configuration to embed in the model config.
        A ``dict`` is a source-format ``quantization_config`` written as-is; ``None`` writes the config
        without ``quantization_config`` (no quantized weight left).
    :param str save_path: Directory path to save the updated ``config.json``.

    :return: None
    """
    hf_model_config = copy.deepcopy(dict(hf_model_config))
    _remove_quantization_config(hf_model_config)

    if not isinstance(quant_config, QConfig):
        if quant_config is not None:
            hf_model_config["quantization_config"] = quant_config
        with open(os.path.join(save_path, "config.json"), "w", encoding="utf-8") as f:
            json.dump(hf_model_config, f, ensure_ascii=False, indent=4)
        return

    hf_model_config["quantization_config"] = _serialize_file2file_quant_config(quant_config)

    with open(os.path.join(save_path, "config.json"), "w", encoding="utf-8") as f:
        json.dump(hf_model_config, f, ensure_ascii=False, indent=4)


def _build_exclude_aware_from_quark_source(
    quant_config: QConfig,
    source_quantization_config: dict[str, Any],
    excluded_module_names: set[str],
    pretrained_model_path: str,
    weight_converters: list[Any] | None = None,
) -> QConfig:
    """Refine ``quant_config`` from a Quark-exported source.

    For each excluded module, look up its description in the source's
    ``layer_quant_config`` / ``global_quant_config`` / ``exclude`` and propagate
    verbatim.

    :param QConfig quant_config: The Quark quant config being refined (mutated in place).
    :param dict[str, Any] source_quantization_config: The source ``quantization_config``
        dict; must have ``quant_method == "quark"``.
    :param set[str] excluded_module_names: Resolved-exact module names that this Quark
        run wants excluded from re-quantization.
    :param str pretrained_model_path: Path to the source checkpoint directory.
    :return: The refined ``quant_config`` with ``exclude`` and ``layer_quant_config``
        updated for each excluded module.
    :rtype: QConfig
    """
    source_layer_qc = source_quantization_config.get("layer_quant_config") or {}
    source_global_qc = source_quantization_config.get("global_quant_config")
    source_exclude = source_quantization_config.get("exclude") or []

    non_quantized_module_names = _non_quantized_module_names(pretrained_model_path, weight_converters)

    retained_exclude_names: list[str] = []
    layer_quant_config: dict[str, QLayerConfig] = {}

    for module_name in excluded_module_names:
        if any(fnmatch.fnmatch(module_name, pattern) for pattern in source_exclude) or (
            module_name in non_quantized_module_names
        ):
            # Source already kept this module unquantized
            retained_exclude_names.append(module_name)
        else:
            source_layer_config = next(
                (config for pattern, config in source_layer_qc.items() if fnmatch.fnmatch(module_name, pattern)),
                None,
            )
            if source_layer_config is not None:
                # Source has a matching per-layer entry; copy it verbatim.
                layer_quant_config[module_name] = QLayerConfig.from_dict(source_layer_config)
            elif source_global_qc is not None:
                layer_quant_config[module_name] = QLayerConfig.from_dict(source_global_qc)
            else:
                # No description available, fall back to plain exclude (loader sees raw bytes).
                retained_exclude_names.append(module_name)

    quant_config.exclude = sorted(retained_exclude_names)
    if quant_config.layer_quant_config is None:
        quant_config.layer_quant_config = {}
    quant_config.layer_quant_config.update(layer_quant_config)
    return quant_config


def _build_exclude_aware_quant_config(
    pretrained_model_path: str,
    quant_config: QConfig,
    hf_model_config: dict[str, Any],
    keep_excluded_layers_as_original_model_state: bool,
    weight_converters: list[Any] | None = None,
) -> QConfig:
    """
    Refine ``quant_config`` by resolving exclude patterns to exact module names and
    optionally splitting already-quantized excluded layers into ``layer_quant_config``.

    For layers listed in ``quant_config.exclude``, this function first resolves
    regex/wildcard patterns to exact module names. Then, depending on
    ``keep_excluded_layers_as_original_model_state``:

    - If ``True``: already-quantized layers (fp8/int8/etc.) are moved from
      ``quant_config.exclude`` into ``quant_config.layer_quant_config`` so they are
      described with a configuration derived from the model's existing
      ``quantization_config``. Non-quantized layers (fp16/bf16/fp32) remain in
      ``quant_config.exclude``.
    - If ``False``: all excluded layers have been dequantized to fp16/bf16, so they
      all remain in ``quant_config.exclude`` with resolved exact names.

    :param str pretrained_model_path: Path to the pretrained model directory containing
        ``.safetensors`` files and ``config.json``.
    :param QConfig quant_config: The base quantization configuration. A deep copy is made
        internally so the original object is not modified.
    :param dict[str, Any] hf_model_config: HuggingFace model config dictionary (from
        ``config.json``), expected to contain a ``"quantization_config"`` key.
    :param bool keep_excluded_layers_as_original_model_state: If ``True``, already-quantized
        excluded layers are kept in their original format and moved to
        ``layer_quant_config``. If ``False``, all excluded layers stay in ``exclude``.
    :param list | None weight_converters: Converters applied to the checkpoint before
        quantization. When set, the exported ``exclude`` list is resolved against the
        post-conversion module names so ``config.json`` stays consistent with thequantize
        path.

    :return: A new ``QConfig`` with resolved ``exclude`` and optionally updated
        ``layer_quant_config``.
    :rtype: QConfig
    """
    quant_config = copy.deepcopy(quant_config)

    if not keep_excluded_layers_as_original_model_state:
        excluded_module_names = _resolve_excluded_module_names(pretrained_model_path, quant_config, weight_converters)
        quant_config.exclude = sorted(excluded_module_names)
        return quant_config

    # keep_excluded_layers_as_original_model_state=True: already-quantized source path.
    # (Fused *and quantized* MoE experts are unsupported; quantize_model_per_safetensor rejects
    # them up front via _assert_no_fused_quantized_experts, before any output is written.)

    # ``excluded_tensor_names`` (source tensor names) is still needed for downstream
    # MXFP4/dtype detection (``_collect_mxfp4_source_module_names``), which re-opens the
    # source shards and must key on names that physically exist on disk.
    excluded_tensor_names = _collect_tensor_names_matching_quark_exclude(pretrained_model_path, quant_config)
    excluded_module_names = _convert_linear_weight_tensor_names_to_module_names(excluded_tensor_names)
    if weight_converters:
        excluded_module_names |= _resolve_excluded_module_names(pretrained_model_path, quant_config, weight_converters)

    source_quantization_config = get_quantization_config(hf_model_config) or {}

    if source_quantization_config.get("format") == "mxfp4-pack-quantized":
        # Converter-aware so bf16 fused experts count as floating (-> exclude), not MXFP4.
        floating_modules = _non_quantized_module_names(pretrained_model_path, weight_converters)
        quant_config.exclude = sorted(excluded_module_names & floating_modules)
        quant_config.layer_quant_config = dict(quant_config.layer_quant_config or {})
        quant_config.layer_quant_config.update(
            {name: MXFP4Scheme().config for name in excluded_module_names - floating_modules}
        )
        return quant_config

    if source_quantization_config.get("quant_method") == "quark":
        return _build_exclude_aware_from_quark_source(
            quant_config, source_quantization_config, excluded_module_names, pretrained_model_path, weight_converters
        )

    # ``quant_method: "fp8"`` block quantization is E4M3 by default (weights are
    # ``fp8_e4m3`` unless the config's ``fmt`` field explicitly says ``e5m2``).
    SUPPORTED_FMT_TO_DTYPE = {
        "e4m3": "fp8_e4m3",
        "e5m2": "fp8_e5m2",
    }
    # Normalize ``fmt`` spellings some exporters emit (e.g. MiniMax sets
    # ``fmt: "float8_e4m3fn"``)
    _FMT_ALIASES = {
        "float8_e4m3fn": "e4m3",
        "float8_e4m3": "e4m3",
        "float8_e5m2": "e5m2",
    }
    source_fmt = source_quantization_config.get("fmt")
    source_fmt = _FMT_ALIASES.get(source_fmt, source_fmt)
    if source_fmt is not None and source_fmt not in SUPPORTED_FMT_TO_DTYPE:
        raise ValueError(
            f"Unsupported quantization format 'fmt={source_fmt}' in the model's quantization_config. "
            f"Currently supported formats: {sorted(SUPPORTED_FMT_TO_DTYPE.keys())}."
        )
    dtype_str = SUPPORTED_FMT_TO_DTYPE.get(source_fmt, "fp8_e4m3")

    if source_quantization_config.get("activation_scheme") != "dynamic":
        raise ValueError(
            "Only dynamic activation scheme is supported for exclude-aware config, "
            f"but got activation_scheme='{source_quantization_config.get('activation_scheme')}' "
            "in the model's quantization_config."
        )

    weight_block_size = source_quantization_config.get("weight_block_size", None)
    if weight_block_size is None:
        raise ValueError(
            "Only per-block quantization is currently supported for exclude-aware config, "
            "but 'weight_block_size' is not set in the model's quantization_config."
        )

    # Weight ``scale_type`` describes the on-disk scale storage dtype, so it follows
    # the source (``scale_fmt: "ue8m0"`` → e8m0, else fp32) and lets downstream
    # consumers pick the ``weight_scale`` parameter dtype from the per-layer config.
    # Prefer an explicit source ``scale_type`` if present.
    source_scale_fmt = source_quantization_config.get("scale_fmt")
    is_mxfp8_source = source_quantization_config.get("quant_method") == "mxfp8"
    uses_e8m0_scale = is_mxfp8_source or source_scale_fmt in ("ue8m0", "e8m0")
    derived_weight_scale_type = "float8_e8m0fnu" if uses_e8m0_scale else "float32"
    weight_scale_type = source_quantization_config.get("scale_type") or derived_weight_scale_type

    weight_tensor_quant_config = {
        "ch_axis": source_quantization_config.get("ch_axis", None),
        "dtype": dtype_str,
        "group_size": None if is_mxfp8_source else source_quantization_config.get("group_size", None),
        "block_size": weight_block_size,
        "is_dynamic": False,
        "observer_cls": "PerBlock2DMinMaxObserver",
        "qscheme": "per_block",
        "round_method": source_quantization_config.get("round_method", "half_even"),
        "scale_type": weight_scale_type,
        "scale_format": "e8m0" if uses_e8m0_scale else None,
        "symmetric": source_quantization_config.get("symmetric", True),
    }

    # Activation scales are runtime-computed; leave ``scale_type`` unset so the
    # observer picks its default at runtime (avoids inventing source metadata).
    is_input_dynamic = source_quantization_config.get("activation_scheme") == "dynamic"
    input_tensor_quant_config = {
        "ch_axis": -1,
        "dtype": dtype_str,
        "group_size": weight_block_size[1],
        "block_size": None,
        "is_dynamic": is_input_dynamic,
        "observer_cls": "PerGroupMinMaxObserver",
        "qscheme": "per_group",
        "round_method": source_quantization_config.get("round_method", "half_even"),
        "scale_type": weight_scale_type if is_mxfp8_source else source_quantization_config.get("scale_type"),
        "symmetric": source_quantization_config.get("symmetric", True),
    }

    # The non-quantized classifier is converter-aware
    non_quantized_module_names = _non_quantized_module_names(pretrained_model_path, weight_converters)

    # NOTE: MXFP4 detection is NOT converter-aware (handles only split experts weights)
    # Fused already-quantized experts is unsupported and rejected in _assert_no_fused_quantized_experts
    mxfp4_module_names = _collect_mxfp4_source_module_names(pretrained_model_path, excluded_tensor_names)

    nvfp4_modules = set()
    if is_mxfp8_source and source_quantization_config.get("moe_quant_format") == "nvfp4-pack-quantized":
        nvfp4_modules = {
            name.removesuffix(".weight_packed")
            for name, tensor in read_checkpoint_inventory(pretrained_model_path).items()
            if tensor.quantization_mode == "nvfp4"
        }

    # Split excluded modules into three groups:
    # - retained_exclude_names: not quantized in HF model and excluded by Quark, keep as exclude.
    # - MXFP4 layers: described with the MXFP4 per-group scheme matching their on-disk bytes.
    # - other quantized layers: described with the config derived from the source model's ``fmt``.
    retained_exclude_names = []
    layer_quant_config = {}
    for module_name in excluded_module_names:
        if module_name in non_quantized_module_names:
            retained_exclude_names.append(module_name)
        elif module_name in mxfp4_module_names:
            layer_quant_config[module_name] = MXFP4Scheme().config
        elif module_name in nvfp4_modules:
            layer_quant_config[module_name] = FP4Block16ScaleE4M3Scheme().config
        else:
            layer_quant_config[module_name] = QLayerConfig.from_dict(
                {
                    "input_tensors": input_tensor_quant_config,
                    "output_tensors": None,
                    "weight": weight_tensor_quant_config,
                    "bias": None,
                    "target_device": None,
                }
            )

    quant_config.exclude = retained_exclude_names
    if quant_config.layer_quant_config is None:
        quant_config.layer_quant_config = {}
    quant_config.layer_quant_config.update(layer_quant_config)
    return quant_config


def _export_config(
    pretrained_model_path: str,
    quant_config: QConfig | dict[str, Any] | None,
    save_path: str,
    weight_map: dict[str, str],
    hf_model_config: dict[str, Any],
) -> None:
    """
    Export all configuration files required for the quantized model.

    This function orchestrates the export of all necessary files including JSON/Python
    files from the original model, the safetensors index, and the updated model config
    with quantization settings.

    :param str pretrained_model_path: Path to the original pretrained model directory.
    :param QConfig | dict | None quant_config: Quantization configuration to export: a ``QConfig``, a
        source-format ``quantization_config`` dict, or ``None`` when the output has no quantized weight.
    :param str save_path: Directory path to save all configuration files.
    :param dict[str, str] weight_map: Dictionary mapping tensor names to safetensors filenames.
    :param dict[str, Any] hf_model_config: HuggingFace model config dictionary.

    :return: None
    """
    index_name = _get_checkpoint_index(hf_model_config)
    if index_name == MISTRAL_INDEX_FILE:
        if not isinstance(quant_config, QConfig):
            raise NotImplementedError("Native Mistral file-to-file only supports Quark quantized output.")
        _copy_json_and_py_files(
            pretrained_model_path, save_path, skip_names=("config.json", _HF_INDEX_FILE, index_name), skip_private=True
        )
        _export_safetensors_index(save_path, weight_map, index_name)
        exported_quant_config = _serialize_file2file_quant_config(quant_config)
        export_mistral_config(save_path, exported_quant_config)
        # Read the original sidecar to avoid exporting internal dispatch fields.
        with open(os.path.join(pretrained_model_path, "config.json"), encoding="utf-8") as f:
            source_config = json.load(f)
        _export_quant_config(source_config, exported_quant_config, save_path)
        return

    _copy_json_and_py_files(pretrained_model_path, save_path)
    _export_safetensors_index(save_path, weight_map)
    _export_quant_config(hf_model_config, quant_config, save_path)


__all__ = [
    "quantize_model_per_safetensor",
]
