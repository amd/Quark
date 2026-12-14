#
# Modifications copyright(c) 2024 Advanced Micro Devices,Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from typing import TYPE_CHECKING, Any, Literal, Union

import torch
import torch.nn as nn

from quark.common.utils.import_utils import is_accelerate_available
from quark.torch.utils.torch_utils import getattr_recursive, setattr_recursive

if is_accelerate_available():
    from accelerate.hooks import AlignDevicesHook
    from accelerate.utils import OffloadedWeightsLoader, PrefixedDataset, find_tied_parameters
elif TYPE_CHECKING:
    from accelerate.hooks import AlignDevicesHook
    from accelerate.utils import OffloadedWeightsLoader, PrefixedDataset


def untie_parameters(model: nn.Module) -> nn.Module:
    """
    Unties parameters from the PyTorch ``model``.

    Some parameters of the model may share the underlying data. This is e.g. the case with token embedding weight, and lm head weight in transformer models.

    This function makes it so that no weights are shared.
    """
    if not is_accelerate_available():
        raise ImportError(
            "The function `untie_parameters` requires the package `accelerate`, but it was not found in the environment. Please install it with `pip install accelerate.`"
        )

    tied_params = find_tied_parameters(model)

    for weight_group in tied_params:
        for param_name in weight_group:
            param = getattr_recursive(model, param_name)
            if isinstance(param, torch.nn.Parameter):
                setattr_recursive(model, param_name, torch.nn.Parameter(param.clone()))
            else:
                setattr_recursive(model, param_name, param.clone())

    return model


def clone_align_devices_hook(
    hook: "AlignDevicesHook",
    *,
    weights_map: Any = None,
) -> "AlignDevicesHook":
    """Create a new ``AlignDevicesHook`` mirroring the configuration of ``hook``.

    Used when swapping a module for a replacement (e.g. ``Linear`` -> ``QuantLinear``)
    while preserving accelerate's device-placement state. The returned hook can then
    be attached to the replacement module via ``add_hook_to_module``.

    Args:
        hook: The source ``AlignDevicesHook`` whose configuration should be copied.
        weights_map: Optional override for the cloned hook's ``weights_map``. When
            ``None`` (the default), ``hook.weights_map`` is used unchanged. Pass an
            explicit value to substitute (e.g. a ``PrefixedDataset`` for an expert
            sub-layer).

    Returns:
        A new ``AlignDevicesHook`` with all attributes copied from ``hook`` (with
        the optional ``weights_map`` override applied).
    """
    if not is_accelerate_available():
        raise ImportError(
            "The function `clone_align_devices_hook` requires the package `accelerate`, but it was not found in the environment. Please install it with `pip install accelerate.`"
        )

    return AlignDevicesHook(
        execution_device=hook.execution_device,
        offload=hook.offload,
        io_same_device=hook.io_same_device,
        weights_map=hook.weights_map if weights_map is None else weights_map,
        offload_buffers=hook.offload_buffers,
        place_submodules=hook.place_submodules,
        skip_keys=hook.skip_keys,
        tied_params_map=hook.tied_params_map,
    )


class OffloadParameter:
    def __init__(self, module_list: nn.Module | list[nn.Module]):
        if isinstance(module_list, nn.Module):
            self.module_list: list[nn.Module] = [module_list]
        else:
            self.module_list = module_list

    def __enter__(self) -> None:
        for module in self.module_list:
            for name, sub_module in module.named_modules():
                if hasattr(sub_module, "_hf_hook"):
                    sub_module._hf_hook.pre_forward(sub_module)

    def __exit__(self, exc_type: type[BaseException] | None, exc_val: BaseException | None, exc_tb: Any | None) -> None:
        pass


def offload_to_weights_map(
    weights_map: Union["PrefixedDataset", dict[str, torch.Tensor], "OffloadedWeightsLoader"],
    key: str,
    value: torch.Tensor,
    offload_device: torch.device | Literal["disk"] | None = None,
) -> None:
    if not is_accelerate_available():
        raise ImportError(
            "The function `offload_to_weights_map` requires the package `accelerate`, but it was not found in the environment. Please install it with `pip install accelerate.`"
        )

    if offload_device == "disk":
        raise ValueError(f"Cannot offload to disk with type {type(weights_map)}")

    if isinstance(weights_map, PrefixedDataset):
        dataset = weights_map.dataset
        key = f"{weights_map.prefix}{key}"
        offload_to_weights_map(dataset, key, value, offload_device)

    elif isinstance(weights_map, OffloadedWeightsLoader):
        if key not in weights_map.all_keys:
            weights_map.all_keys.append(key)

        if len(weights_map.index) <= 0:
            offload_to_weights_map(weights_map.state_dict, key, value, offload_device)

    elif isinstance(weights_map, dict):
        if offload_device is None:
            if key in weights_map:
                offload_device = weights_map[key].device
            else:
                tens = next(iter(weights_map.values()), None)
                if tens is None:
                    raise ValueError("Cannot infer offload device from empty weights_map")
                offload_device = tens.device

        weights_map[key] = value.to(device=offload_device)

    else:
        raise NotImplementedError(f"Updating offload data not implemented for weights_map of type {type(weights_map)}")


def has_disk_offload(module: torch.nn.Module) -> bool:
    """Check whether a module uses a disk-indexed offload map that cannot be updated.

    Mixed CPU/disk loaders are included because ``offload_to_weights_map`` skips
    tensor updates whenever the loader has a nonempty disk index.
    """
    if not is_accelerate_available():
        return False
    hook = getattr(module, "_hf_hook", None)
    if not isinstance(hook, AlignDevicesHook) or not hook.offload:
        return False
    weights_map = hook.weights_map
    while isinstance(weights_map, PrefixedDataset):
        weights_map = weights_map.dataset
    return isinstance(weights_map, OffloadedWeightsLoader) and bool(weights_map.index)


def update_offload_parameter(
    module: torch.nn.Module,
    name: str,
    data: torch.Tensor,
    offload_device: torch.device | Literal["disk"] | None = None,
) -> None:
    param: torch.nn.Parameter = getattr(module, name)
    if param.device != torch.device("meta") and data is not param.data:
        param.data.copy_(data)

    if hasattr(module, "_hf_hook") and isinstance(module._hf_hook, AlignDevicesHook) and module._hf_hook.offload:
        weights_map = module._hf_hook.weights_map
        offload_to_weights_map(weights_map, name, data, offload_device)
