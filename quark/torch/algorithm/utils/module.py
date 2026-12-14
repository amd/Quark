#
# Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from __future__ import annotations

from functools import reduce
from typing import Any, TypeVar

import torch
import torch.nn as nn


def get_named_linears(module: nn.Module) -> dict[str, nn.Linear]:
    return {name: m for name, m in module.named_modules() if isinstance(m, nn.Linear)}


def get_named_quant_linears(module: nn.Module) -> dict[str, nn.Linear]:
    from quark.torch.quantization.nn.modules.quantize_fused_experts import QuantBatchedExpertLinear
    from quark.torch.quantization.nn.modules.quantize_linear import QuantLinear

    return {name: m for name, m in module.named_modules() if isinstance(m, QuantLinear | QuantBatchedExpertLinear)}


def get_moe_layers(module: nn.Module) -> dict[str, nn.Module]:
    return {name: m for name, m in module.named_modules() if hasattr(m, "experts")}


NestedStrListTuple = (
    list[tuple[str, tuple[str, ...] | torch.Tensor, torch.Tensor]]
    | tuple[str, tuple[str, ...] | torch.Tensor, torch.Tensor]
    | object
)


def append_str_prefix(x: NestedStrListTuple, prefix: str) -> Any:
    if isinstance(x, str):
        return prefix + x
    elif isinstance(x, tuple):
        return tuple([append_str_prefix(y, prefix) for y in x])
    elif isinstance(x, list):
        return [append_str_prefix(y, prefix) for y in x]
    else:
        return x


def get_device(obj: torch.Tensor | nn.Module) -> torch.device:
    if isinstance(obj, torch.Tensor):
        return obj.device
    elif isinstance(obj, nn.Module):
        return next(obj.parameters()).device
    else:
        raise TypeError("obj must be a torch.Tensor or nn.Module")


def get_dtype(obj: torch.Tensor | nn.Module) -> torch.dtype:
    if isinstance(obj, torch.Tensor):
        return obj.dtype
    elif isinstance(obj, nn.Module):
        return next(obj.parameters()).dtype
    else:
        raise TypeError("obj must be a torch.Tensor or nn.Module")


def get_layer_idx(layer: nn.Module) -> int:
    """Return a decoder layer's index in the stack.

    Some model families (e.g. Gemma2) keep ``layer_idx`` on the attention submodule rather than the
    decoder layer itself, so fall back to scanning submodules when the layer lacks it directly.
    """
    layer_idx = getattr(layer, "layer_idx", None)
    if layer_idx is not None:
        return layer_idx
    for submodule in layer.modules():
        layer_idx = getattr(submodule, "layer_idx", None)
        if layer_idx is not None:
            return layer_idx
    raise AttributeError(f"Could not find layer_idx on {type(layer).__name__} or its submodules.")


def resolve_per_layer_kwargs(layer: nn.Module, module_kwargs: dict[str, Any]) -> dict[str, Any]:
    """Return ``layer``'s own captured forward kwargs, or ``module_kwargs`` unchanged.

    Mixed-attention models (e.g. Gemma2/Gemma3) capture each layer's full kwargs under the private
    ``_per_layer_kwargs`` key, keyed by layer index. Single-shared-kwargs models have no such key.
    """
    per_layer = module_kwargs.get("_per_layer_kwargs")
    if per_layer is None:
        return module_kwargs
    return dict(per_layer[get_layer_idx(layer)])


T = TypeVar("T", torch.Tensor, torch.nn.Module)

#: The dtype a temporarily dequantized pre-quantized weight is released to after an algorithm (see
#: :func:`release_dequantized_quantlinear_weight`).
DEQUANTIZED_WEIGHT_RELEASE_DTYPE = torch.bfloat16


def move_to_device(obj: T, device: torch.device) -> T:
    if get_device(obj) != device:
        obj = obj.to(device)

    return obj


def dequantize_prequantized_quantlinear_weight(
    layer: nn.Module,
    *,
    dtype: torch.dtype = torch.float32,
    marker_attr: str | None = None,
) -> bool:
    """Replace a pre-quantized QuantLinear weight with its dequantized floating value.

    Materialize CPU-offloaded parameters through their accelerate hooks before
    dequantization, then synchronize the new weight with the offload map.

    :raises NotImplementedError: If disk offload prevents saving the dequantized weight.
    :raises ValueError: If a meta weight cannot be materialized by an offload hook.
    """
    from quark.torch.quantization.nn.modules.quantize_linear import QuantLinear
    from quark.torch.utils.accelerate_helper import OffloadParameter, has_disk_offload, update_offload_parameter

    if not isinstance(layer, QuantLinear):
        return False
    if getattr(layer, "_weight_quantizer_inv", None) is None:
        return False
    weight = getattr(layer, "weight", None)
    if not isinstance(weight, torch.Tensor):
        return False

    if has_disk_offload(layer):
        raise NotImplementedError(
            "AWQ/GPTQ dequantization of pre-quantized QuantLinear weights is not supported "
            "with disk offload; the offload map cannot save the updated weight. "
            "Remove disk offload from the device map and reload the model before retrying."
        )

    if weight.device.type == "meta":
        with OffloadParameter(layer):
            weight = layer.weight
        if weight.device.type == "meta":
            raise ValueError(
                "Cannot dequantize a pre-quantized QuantLinear meta weight without an offload hook "
                "that loads its data. Load the model weights before running AWQ/GPTQ."
            )

    dequantized_weight = layer.get_dequantized_weight().to(device=weight.device, dtype=dtype)
    layer.weight = nn.Parameter(dequantized_weight, requires_grad=False)
    layer._weight_quantizer_inv = None
    if marker_attr is not None:
        setattr(layer, marker_attr, True)
    update_offload_parameter(layer, "weight", layer.weight)
    return True


def dequantize_prequantized_quantlinear_weights(
    module: nn.Module,
    *,
    dtype: torch.dtype = torch.float32,
    marker_attr: str | None = None,
) -> int:
    """Dequantize every pre-quantized QuantLinear weight under a module."""
    converted = 0
    for submodule in module.modules():
        if dequantize_prequantized_quantlinear_weight(submodule, dtype=dtype, marker_attr=marker_attr):
            converted += 1
    return converted


def release_dequantized_quantlinear_weight(
    layer: nn.Module,
    *,
    marker_attr: str,
    dtype: torch.dtype = DEQUANTIZED_WEIGHT_RELEASE_DTYPE,
) -> bool:
    """Release a marked temporary fp32 dequantized QuantLinear weight to a smaller dtype.

    For meta parameters, convert the latest offload-map value and keep the module
    offloaded, updating its placeholder dtype without loading it onto the device.

    :raises ValueError: If a meta weight has no offload map containing its data.
    """
    from quark.torch.quantization.nn.modules.quantize_linear import QuantLinear
    from quark.torch.utils.accelerate_helper import update_offload_parameter

    if not isinstance(layer, QuantLinear):
        return False
    if not getattr(layer, marker_attr, False):
        return False
    weight = getattr(layer, "weight", None)
    is_meta = weight is not None and weight.device.type == "meta"
    if is_meta:
        hook = getattr(layer, "_hf_hook", None)
        weights_map = getattr(hook, "weights_map", None)
        if weights_map is None:
            raise ValueError(
                "Cannot release a dequantized QuantLinear meta weight without an offload map "
                "containing its data. Load the model weights before running GPTQ."
            )
        weight = weights_map["weight"]
    if weight is None or weight.dtype != torch.float32:
        setattr(layer, marker_attr, False)
        return False

    released_weight = weight.detach().to(dtype=dtype)
    if is_meta:
        update_offload_parameter(layer, "weight", released_weight)
        layer.weight = nn.Parameter(torch.empty_like(released_weight, device="meta"), requires_grad=False)
    else:
        layer.weight = nn.Parameter(released_weight, requires_grad=False)
        update_offload_parameter(layer, "weight", layer.weight)
    setattr(layer, marker_attr, False)
    return True


def get_nested_attr_from_module(obj: nn.Module, attr_path: str) -> Any:
    """
    Retrieves the value of a nested attribute based on a given attribute path string.

    Parameters:
    - obj: The starting object.
    - attr_path: The string representing the attribute path, such as "model.decoder.layers".

    Returns:
    - The value of the nested attribute.
    """

    return reduce(getattr, attr_path.split("."), obj)
