#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Quark state adaptation for models already dispatched by HF/Accelerate.

Used by ``ModelQuantizer`` with ``QuantFlow.per_block`` and ``multi_device=True`` when the model's
``hf_device_map`` spans several devices or uses Accelerate CPU offload. CPU-offloaded blocks run on
the device Accelerate selected. Do not call ``preprocess_for_quantization`` before ``quantize_model``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import torch
from torch import nn

from quark.common.utils.import_utils import is_accelerate_available
from quark.torch.export.nn.modules.realquantizer import DynamicScaledQuantizer
from quark.torch.quantization.config.type import QSchemeType
from quark.torch.quantization.observer.observer import PerBlockMXBufferReuseObserver, PerBlockMXObserver
from quark.torch.quantization.tensor_quantize import ScaledFakeQuantize
from quark.torch.utils.per_block_runner.utils import infer_decoder_layers_path

if is_accelerate_available():
    from accelerate.hooks import AlignDevicesHook, SequentialHook, add_hook_to_module, remove_hook_from_module
    from accelerate.utils import (
        OffloadedWeightsLoader,
        PrefixedDataset,
        named_module_tensors,
        send_to_device,
        set_module_tensor_to_device,
    )
else:
    raise ImportError("HF per-block quantization requires Accelerate. Install it with `pip install accelerate`.")


def _move_quantization_state(module: nn.Module, device: torch.device | str) -> None:
    # Parameters are owned by Accelerate. Registered buffers and these two
    # unregistered MX statistics/caches are owned by Quark. Visiting each owner
    # once preserves shared observer objects.
    for owner in module.modules():
        for name, tensor in owner._buffers.items():
            if tensor is not None:
                owner._buffers[name] = tensor.to(device)
        for name in ("amax", "_quantized_block_scale"):
            tensor = getattr(owner, name, None)
            if isinstance(tensor, torch.Tensor):
                setattr(owner, name, tensor.to(device))


def _release_dynamic_scratch(module: nn.Module) -> None:
    for owner in module.modules():
        if isinstance(owner, PerBlockMXObserver | PerBlockMXBufferReuseObserver) and owner.is_dynamic:
            owner.amax = owner.amax.new_zeros(())
        fake_mx = isinstance(owner, ScaledFakeQuantize) and isinstance(
            owner.observer, PerBlockMXObserver | PerBlockMXBufferReuseObserver
        )
        packed_mx = isinstance(owner, DynamicScaledQuantizer) and owner.qspec.observer_cls in (
            PerBlockMXObserver,
            PerBlockMXBufferReuseObserver,
        )
        if (
            (fake_mx or packed_mx)
            and owner.is_dynamic
            and not owner.is_scale_quant
            and owner.qscheme == QSchemeType.per_group
        ):
            for name in ("scale", "zero_point"):
                tensor = owner._buffers.get(name)
                if tensor is not None and name in owner._non_persistent_buffers_set:
                    owner._buffers[name] = tensor.new_ones(()) if name == "scale" else tensor.new_zeros(())


def _same_storage_view(observed: torch.Tensor, parameter: torch.Tensor) -> bool:
    """Whether an observation is a reshape of a whole parameter, as with fused MoE weights."""
    return (
        observed.is_contiguous()
        and parameter.is_contiguous()
        and observed.numel() == parameter.numel()
        and observed.dtype == parameter.dtype
    )


class _QuarkBlockHook(AlignDevicesHook):
    """Delegate weight/input placement to Accelerate and retain mutable state."""

    weights_map: dict[str, torch.Tensor]

    def __init__(self, execution_device: Any, *, offload: bool, skip_keys: Any = None) -> None:
        super().__init__(
            execution_device=execution_device,
            offload=offload,
            offload_buffers=False,
            place_submodules=True,
            skip_keys=skip_keys,
        )
        self.depth = 0
        self.state_depth = 0
        # State placement can fail before Accelerate initializes this cleanup set.
        self.tied_pointers_to_remove: set[tuple[int, Any]] = set()
        # Observer inputs moved to the execution device, keyed by owner, with their CPU originals.
        self.staged_inputs: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def _stage_observer_inputs(self, module: nn.Module) -> None:
        # MX diffs observers keep their last input as the unregistered ``last_x``.
        # For a weight, reuse the materialized parameter instead of copying it again.
        if not self.offload:
            return
        materialized = {
            self.weights_map[name].data_ptr(): parameter
            for name, parameter in module.named_parameters()
            if name in self.weights_map and not parameter.is_meta and parameter.device.type != "cpu"
        }
        for owner in module.modules():
            observed = vars(owner).get("last_x")
            if not isinstance(observed, torch.Tensor) or observed.device.type != "cpu":
                continue
            parameter = materialized.get(observed.data_ptr())
            if parameter is not None and _same_storage_view(observed, parameter):
                staged = parameter.detach().reshape(observed.shape)
            else:
                staged = observed.to(self.execution_device)
            self.staged_inputs[id(owner)] = (observed, staged)
            owner.last_x = staged

    def _unstage_observer_inputs(self, module: nn.Module) -> None:
        # Without this, ``last_x`` keeps each offloaded weight alive on the GPU
        # after Accelerate releases the block. Runs before parameters become meta.
        if not self.offload:
            return
        backing = {
            parameter.data_ptr(): self.weights_map[name]
            for name, parameter in module.named_parameters()
            if name in self.weights_map and not parameter.is_meta and parameter.device.type != "cpu"
        }
        for owner in module.modules():
            observed = vars(owner).get("last_x")
            if not isinstance(observed, torch.Tensor) or observed.device.type == "cpu":
                continue
            original, staged = self.staged_inputs.get(id(owner), (None, None))
            cpu_weight = backing.get(observed.data_ptr())
            if cpu_weight is not None and _same_storage_view(observed, cpu_weight):
                owner.last_x = cpu_weight.reshape(observed.shape)
            elif observed is staged:
                owner.last_x = original
            else:
                owner.last_x = observed.cpu()
        self.staged_inputs.clear()

    def init_hook(self, module: nn.Module) -> nn.Module:
        super().init_hook(module)
        if self.offload:
            _move_quantization_state(module, "cpu")
        return module

    def pre_forward(self, module: nn.Module, *args: Any, **kwargs: Any) -> Any:
        entry_depth = self.depth
        self.depth += 1
        if entry_depth == 0:
            _move_quantization_state(module, self.execution_device)
            result = super().pre_forward(module, *args, **kwargs)
            self._stage_observer_inputs(module)
        else:
            # A forward inside a materialization context must keep the context's
            # weights alive. Accelerate still handles input movement.
            result = (
                send_to_device(args, self.execution_device),
                send_to_device(kwargs, self.execution_device, skip_keys=self.skip_keys),
            )
        return result

    def post_forward(self, module: nn.Module, output: Any) -> Any:
        self.depth -= 1
        if self.depth == 0:
            if self.state_depth == 0:
                _release_dynamic_scratch(module)
                self._unstage_observer_inputs(module)
            output = super().post_forward(module, output)
            if self.offload and self.state_depth == 0:
                _move_quantization_state(module, "cpu")
        return output

    def refresh(self, module: nn.Module, original: dict[str, tuple[int, int, int]]) -> None:
        # Only mutation contexts replace the backing parameters. An ordinary
        # calibration forward updates buffers, so it never copies weights back.
        # As with Accelerate offload elsewhere in Quark, an edit is committed
        # when it replaces the parameter or its data, or bumps its version;
        # untracked ``.data`` in-place edits are not.
        if self.offload:
            self.weights_map = {
                name: self.weights_map[name]
                if original.get(name) == (id(parameter), parameter._version, parameter.data_ptr())
                else parameter.detach().cpu()
                for name, parameter in module.named_parameters()
            }
            self.original_devices = dict.fromkeys(self.weights_map, torch.device("cpu"))


def _forget_cpu_backing(weights_map: Any, key: str) -> None:
    """Release obsolete source keys after a module has been materialized."""
    if isinstance(weights_map, PrefixedDataset):
        _forget_cpu_backing(weights_map.dataset, weights_map.prefix + key)
    elif isinstance(weights_map, OffloadedWeightsLoader):
        weights_map.state_dict.pop(key, None)
        if key in weights_map.all_keys:
            weights_map.all_keys.remove(key)
    elif isinstance(weights_map, dict):
        weights_map.pop(key, None)


def _align_hooks(hook: Any) -> list[AlignDevicesHook]:
    if isinstance(hook, SequentialHook):
        return [align for child in hook.hooks for align in _align_hooks(child)]
    if not isinstance(hook, AlignDevicesHook):
        raise ValueError(f"Unsupported Accelerate hook: {type(hook).__name__}.")
    return [hook]


def _view(model: nn.Module, path: str, module: nn.Module) -> nn.Module:
    """Keep original module names for Quark's configuration and MoE matching."""
    view = nn.Module()
    view.config = model.config
    current = view
    parts = path.split(".")
    for part in parts[:-1]:
        child = nn.Module()
        current.add_module(part, child)
        current = child
    current.add_module(parts[-1], module)
    return view


class _HFPerBlock:
    """Adapt decoder blocks of an HF-dispatched model to Quark's existing flow.

    The caller supplies an HF ``device_map`` whose decoder blocks each occupy
    one GPU or CPU. CPU blocks execute on Accelerate's chosen execution GPU.
    Disk offload and device maps splitting an individual block are unsupported.

    :param nn.Module model: Model loaded with HF/Accelerate device dispatch.
    """

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        device_map = model.hf_device_map
        if any(str(device) == "disk" for device in device_map.values()):
            raise ValueError("HF per-block quantization supports CPU offload, not mutable disk offload.")
        layers_path = infer_decoder_layers_path(model)
        if not layers_path or not isinstance(model.get_submodule(layers_path), nn.ModuleList):
            raise ValueError("HF per-block quantization requires a decoder ModuleList.")
        self.paths = [f"{layers_path}.{index}" for index in range(len(model.get_submodule(layers_path)))]
        if not self.paths:
            raise ValueError("HF per-block quantization requires at least one decoder block.")

        # Validate the complete map before touching any hook.
        self.placements: dict[str, tuple[Any, bool]] = {}
        for path in self.paths:
            ancestors = [key for key in device_map if not key or path == key or path.startswith(key + ".")]
            parent = max(ancestors, key=len) if ancestors else None
            devices = {str(device) for key, device in device_map.items() if key.startswith(path + ".")}
            if parent is not None:
                devices.add(str(device_map[parent]))
            if len(devices) != 1:
                raise ValueError(f"HF per-block quantization needs an unsplit decoder block: {path}: {devices}")
            offload = devices == {"cpu"}
            block = model.get_submodule(path)
            hooks = [
                align
                for owner in block.modules()
                if hasattr(owner, "_hf_hook")
                for align in _align_hooks(owner._hf_hook)
            ]
            offload = offload and any(hook.offload for hook in hooks)
            if offload:
                execution_devices = {str(hook.execution_device) for hook in hooks if hook.offload}
                if len(execution_devices) != 1:
                    raise ValueError(f"Expected one Accelerate offload execution device for decoder block {path}.")
                execution_device = next(hook.execution_device for hook in hooks if hook.offload)
            else:
                execution_device = device_map[parent] if parent is not None else next(iter(devices))
            # HF may attach parent-default alignment hooks below a more
            # specific block device-map entry. The unsplit map is authoritative;
            # replacing those child hooks avoids moving the block back again.
            self.placements[path] = (execution_device, offload)

    def _install(self, path: str) -> None:
        block = self.model.get_submodule(path)
        old_hooks = [(owner, owner._hf_hook) for owner in block.modules() if hasattr(owner, "_hf_hook")]
        # Detach before preprocessing can rename/delete the native fused weights.
        # Accelerate restores CPU backing here; the new hook uses that same CPU
        # storage and performs the actual CPU -> GPU materialization.
        skip_keys = _align_hooks(old_hooks[0][1])[0].skip_keys if old_hooks else None
        for owner, original_hook in reversed(old_hooks):
            old_backing: list[tuple[Any, list[str]]] = []
            # from_pretrained may record meta as the original device. Load those
            # parameters on CPU explicitly before removing the old hook.
            for hook in _align_hooks(original_hook):
                if hook.offload:
                    keys = [
                        name
                        for name, _ in named_module_tensors(
                            owner,
                            include_buffers=hook.offload_buffers,
                            recurse=hook.place_submodules,
                            remove_non_persistent=True,
                        )
                    ]
                    for name in keys:
                        set_module_tensor_to_device(owner, name, "cpu", value=hook.weights_map[name])
                    old_backing.append((hook.weights_map, keys))
                    hook.original_devices = {}
            remove_hook_from_module(owner)
            for saved_map, keys in old_backing:
                for name in keys:
                    _forget_cpu_backing(saved_map, name)
        device, offload = self.placements[path]
        if offload:
            # Preprocessing outside ModelQuantizer replaces offloaded weights
            # with meta modules that have no CPU backing.
            unbacked = [name for name, parameter in block.named_parameters() if parameter.is_meta]
            if unbacked:
                raise ValueError(
                    f"CPU-offloaded decoder block {path} has parameters without CPU backing: {unbacked}. "
                    "For HF-dispatched models, do not call preprocess_for_quantization before quantize_model."
                )
        hook = _QuarkBlockHook(device, offload=offload, skip_keys=skip_keys)
        add_hook_to_module(block, hook)
        forward_depths: list[int] = []

        def record_depth(module: nn.Module, inputs: Any) -> None:
            forward_depths.append(hook.depth)

        def cleanup(module: nn.Module, inputs: Any, output: Any) -> None:
            # Accelerate's wrapper lacks finally. always_call also runs when
            # native forward raises, ensuring offloaded weights are released.
            entry_depth = forward_depths.pop()
            if hook.depth > entry_depth:
                hook.post_forward(module, None)

        block.register_forward_pre_hook(record_depth)
        block.register_forward_hook(cleanup, always_call=True)

    @contextmanager
    def materialize(self, path: str) -> Iterator[nn.Module]:
        """Materialize one block and commit changed parameters on exit.

        :param str path: Original full decoder block path.
        :return: The block with weights and calibration state on its execution device.
        """
        block = self.model.get_submodule(path)
        hook = block._hf_hook
        original: dict[str, tuple[int, int, int]] | None = None
        try:
            hook.pre_forward(block)
            original = {
                name: (id(parameter), parameter._version, parameter.data_ptr())
                for name, parameter in block.named_parameters()
            }
            yield block
        finally:
            try:
                if original is not None:
                    hook.refresh(block, original)
            finally:
                hook.post_forward(block, None)

    @contextmanager
    def _quantization_state(self, path: str) -> Iterator[nn.Module]:
        """Place mutable calibration state without materializing parameters."""
        block = self.model.get_submodule(path)
        hook = block._hf_hook
        hook.state_depth += 1
        try:
            if hook.state_depth == 1 and hook.depth == 0:
                _move_quantization_state(block, hook.execution_device)
                hook._stage_observer_inputs(block)
            yield block
        finally:
            hook.state_depth -= 1
            if hook.state_depth == 0 and hook.depth == 0:
                try:
                    _release_dynamic_scratch(block)
                    hook._unstage_observer_inputs(block)
                finally:
                    if hook.offload:
                        _move_quantization_state(block, "cpu")

    def apply(self, function: Callable[[nn.Module], Any], *, state_only: bool = False) -> None:
        """Apply an existing Quark operation to one decoder block at a time.

        :param function: Operation accepting a model view with original names.
        :param bool state_only: Only place calibration state for post-calibration
            operations that do not access parameters. Otherwise materialize weights.
        """
        for path in self.paths:
            if not hasattr(self.model.get_submodule(path), "_hf_hook") or not isinstance(
                self.model.get_submodule(path)._hf_hook, _QuarkBlockHook
            ):
                self._install(path)
            context = self._quantization_state(path) if state_only else self.materialize(path)
            with context as block:
                function(_view(self.model, path, block))
        # Apply the same operation to embeddings/head/vision without revisiting
        # decoder blocks. Their original HF hooks remain in charge.
        remainder = nn.Module()
        remainder.config = self.model.config
        layers_path = self.paths[0].rsplit(".", 1)[0]

        branches: list[tuple[nn.Module, nn.Module, list[str]]] = []

        def copy_frontier(source: nn.Module, target: nn.Module, prefix: str = "") -> None:
            copied_names: list[str] = []
            branches.append((source, target, copied_names))
            for name, child in source.named_children():
                path = f"{prefix}.{name}" if prefix else name
                if path == layers_path:
                    continue
                if layers_path.startswith(path + "."):
                    branch = nn.Module()
                    target.add_module(name, branch)
                    copy_frontier(child, branch, path)
                else:
                    target.add_module(name, child)
                    copied_names.append(name)

        copy_frontier(self.model, remainder)
        function(remainder)
        for source, target, copied_names in branches:
            for name in copied_names:
                if name not in target._modules:
                    delattr(source, name)
            for name, child in target._modules.items():
                if any(child is branch for _, branch, _ in branches):
                    continue
                source.add_module(name, child)

    def state_dict(self) -> dict[str, torch.Tensor]:
        """Return export tensors using CPU backing references, without GPU gathering.

        :return: State dictionary with materialized tensors for HF shard serialization.
        """
        result = self.model.state_dict()
        # QuantLinear/QParamsLinear state dictionaries rename selected keys.
        # Ask each block's existing state_dict implementation to do that naming
        # while weights are temporarily bound to their existing CPU backing.
        for path in self.paths:
            block = self.model.get_submodule(path)
            hook = block._hf_hook
            if not hook.offload:
                continue
            try:
                for name, value in hook.weights_map.items():
                    set_module_tensor_to_device(block, name, "cpu", value=value)
                for name, value in block.state_dict().items():
                    result[f"{path}.{name}"] = value
            finally:
                for name in hook.weights_map:
                    set_module_tensor_to_device(block, name, "meta")
        # Embeddings, final norm, lm_head and vision modules keep their original
        # Accelerate hooks: their offloaded weights are meta here, and the CPU
        # backing is not reachable through ``state_dict`` or a multi-device map.
        for name, owner in self.model.named_modules():
            if any(name == path or name.startswith(path + ".") for path in self.paths) or not hasattr(
                owner, "_hf_hook"
            ):
                continue
            for hook in _align_hooks(owner._hf_hook):
                if not hook.offload:
                    continue
                for tensor_name, tensor in named_module_tensors(
                    owner,
                    include_buffers=hook.offload_buffers,
                    recurse=hook.place_submodules,
                    remove_non_persistent=True,
                ):
                    key = f"{name}.{tensor_name}" if name else tensor_name
                    if tensor.is_meta and key in result:
                        result[key] = hook.weights_map[tensor_name]
        return result


def _offloads(hook: Any) -> bool:
    if isinstance(hook, SequentialHook):
        return any(_offloads(child) for child in hook.hooks)
    return bool(getattr(hook, "offload", False))


def _requires_hf_per_block(model: nn.Module) -> bool:
    """Whether a dispatched model needs HF per-block state instead of the lazy loader.

    Models on one device without Accelerate offload keep the existing per-block path.

    :param nn.Module model: Model that may have been loaded with an HF ``device_map``.
    :return: True for multi-device placement or Accelerate CPU offload.
    """
    device_map = getattr(model, "hf_device_map", None)
    if not device_map:
        return False
    if len({str(device) for device in device_map.values()}) > 1:
        return True
    return any(_offloads(owner._hf_hook) for owner in model.modules() if hasattr(owner, "_hf_hook"))


def _prepare_hf_per_block(model: nn.Module) -> _HFPerBlock:
    """Initialize internal block state for ModelQuantizer's HF per-block path.

    ModelQuantizer calls this before preprocessing. Accelerate retains control
    of the device map and the execution devices of CPU-offloaded blocks.

    :param nn.Module model: Model loaded using an explicit HF ``device_map``.
    :return: Adapter reused by calibration, freeze and safetensors export.
    """
    existing = getattr(model, "_quark_hf_per_block", None)
    if existing is None:
        existing = _HFPerBlock(model)
        model._quark_hf_per_block = existing
    return existing
