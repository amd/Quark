#
# Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn

import quark.torch.kernel
from quark.torch.export.config.config import JsonExporterConfig
from quark.torch.export.nn.modules.realquantizer import GGUF_ENCODING_ELEMENTS_PER_CALL, get_real_quantizer
from quark.torch.quantization.constants import GGUF_DTYPES
from quark.torch.quantization.nn.modules.quantize_linear import QuantLinear
from quark.torch.quantization.observer import GgufObserver
from quark.torch.quantization.tensor_quantize import (
    FrozenScaledFakeQuantize,
    ScaledFakeQuantize,
    StaticScaledFakeQuantize,
)
from quark.torch.utils import create_pack_method


class NativeModelInfoBuilder:
    def __init__(
        self,
        model: nn.Module,
        config: JsonExporterConfig,
        prepare_weights: Callable[[list[nn.Module]], tuple[dict[nn.Module, torch.Tensor], Callable[[], None]]]
        | None = None,
    ) -> None:
        """
        :param Callable prepare_weights: Optional. Called with the modules of one GGUF encoding call, before their
            weights are encoded. It returns the weights to encode instead of the logical weights of some of the modules
            (e.g. with rearranged columns; the stored weights are not touched, since a pre-quantized weight has to stay
            in line with its scales) and the function that undoes its other changes (e.g. to importance vectors), which
            is called right after the call, also if the encoding fails. Preparing per call instead of for the whole
            model keeps only one call's worth of changed copies in memory.
        """
        self.model = model
        self.config = config
        self.prepare_weights = prepare_weights

    @staticmethod
    def _contain_quantizer(module: nn.Module) -> bool:
        if (
            (hasattr(module, "_weight_quantizer") and module._weight_quantizer is not None)
            or (hasattr(module, "_input_quantizer") and module._input_quantizer is not None)
            or (hasattr(module, "_output_quantizer") and module._output_quantizer is not None)
        ):
            return True
        return False

    @staticmethod
    def _is_gguf_weight(module: nn.Module) -> bool:
        weight_qspec = getattr(module, "weight_qspec", None)
        return weight_qspec is not None and not isinstance(weight_qspec, list) and weight_qspec.dtype in GGUF_DTYPES

    @staticmethod
    def _build_quant_info(
        quantizer: ScaledFakeQuantize, param_dict: dict[str, torch.Tensor], tensor_type: str, node_name: str
    ) -> dict[str, str | int | float | None]:
        if isinstance(quantizer, StaticScaledFakeQuantize | FrozenScaledFakeQuantize):
            scale_name = f"{tensor_type}_scale"
            tensor_name = f"{node_name}.{scale_name}"
            param_dict[tensor_name] = quantizer.scale.detach()

            zero_point_name = f"{tensor_type}_zero_point"
            tensor_name = f"{node_name}.{zero_point_name}"
            param_dict[tensor_name] = quantizer.zero_point.detach()

        quant_dict = quantizer.quant_spec.to_dict()

        return quant_dict

    @staticmethod
    def _save_direct_parameters(module: nn.Module, name: str, param_dict: dict[str, torch.Tensor]) -> dict[str, str]:
        """Collect parameters other than ``weight`` and ``bias`` registered directly on a module.

        :param nn.Module module: Module whose direct parameters are collected.
        :param str name: Full name of the module in the exported model.
        :param dict[str, torch.Tensor] param_dict: Dictionary filled with detached parameter tensors.
        :return: Mapping from parameter names to their exported tensor names.
        :rtype: dict[str, str]
        """
        saved: dict[str, str] = {}
        for parameter_name, parameter in module.named_parameters(recurse=False, remove_duplicate=False):
            if parameter_name in ("weight", "bias"):
                continue
            if parameter_name in ("name", "type", "weight_quant", "input_quant", "output_quant", "bias_quant"):
                raise ValueError(f"Parameter {name}.{parameter_name} conflicts with a reserved export metadata field.")
            parameter_key = name + "." + parameter_name
            saved[parameter_name] = parameter_key
            param_dict[parameter_key] = parameter.detach()
        return saved

    @staticmethod
    def _module_to_dict(
        module: nn.Module,
        name: str,
        param_dict: dict[str, torch.Tensor],
        compressed: bool = False,
        reorder: bool = True,
        gguf_blocks: dict[nn.Module, torch.Tensor] | None = None,
    ) -> dict[str, Any]:
        module_dict = {}

        if not list(module.named_children()) or NativeModelInfoBuilder._contain_quantizer(module):
            module_dict["name"] = name
            module_dict["type"] = module.__class__.__name__
            # A GGUF weight is exported as its GGUF blocks below, whatever `compressed` is: it has no scale to pack with.
            if (
                NativeModelInfoBuilder._contain_quantizer(module)
                and compressed
                and not NativeModelInfoBuilder._is_gguf_weight(module)
            ):
                NativeModelInfoBuilder.to_quantized_weight(module, reorder=reorder)

            if hasattr(module, "weight") and module.weight is not None:
                weight_name = name + ".weight"
                module_dict["weight"] = weight_name
                if NativeModelInfoBuilder._is_gguf_weight(module):
                    # GGUF files store the GGUF blocks of the weight, not a floating-point weight. The blocks are new
                    # tensors, unlike the views stored for other weights, so keep them on CPU rather than accumulating
                    # a copy of every encoded layer on the accelerator until the export is written.
                    if gguf_blocks is not None and module in gguf_blocks:
                        param_dict[weight_name] = gguf_blocks[module]
                    else:
                        param_dict[weight_name] = NativeModelInfoBuilder.to_gguf_blocks(module).cpu()
                else:
                    param_dict[weight_name] = module.weight.detach()

            if hasattr(module, "bias") and module.bias is not None:
                bias_name = name + ".bias"
                module_dict["bias"] = bias_name
                param_dict[bias_name] = module.bias.detach()

            if hasattr(module, "_weight_quantizer") and module._weight_quantizer is not None:
                quant_info = NativeModelInfoBuilder._build_quant_info(
                    module._weight_quantizer, param_dict, "weight", name
                )
                module_dict["weight_quant"] = quant_info  # type: ignore

            if hasattr(module, "_input_quantizer") and module._input_quantizer is not None:
                quant_info = NativeModelInfoBuilder._build_quant_info(
                    module._input_quantizer, param_dict, "input", name
                )
                module_dict["input_quant"] = quant_info  # type: ignore

            if hasattr(module, "_output_quantizer") and module._output_quantizer is not None:
                quant_info = NativeModelInfoBuilder._build_quant_info(
                    module._output_quantizer, param_dict, "output", name
                )
                module_dict["output_quant"] = quant_info  # type: ignore

            module_dict.update(NativeModelInfoBuilder._save_direct_parameters(module, name, param_dict))  # type: ignore
            # Embeddings applying their quantizers in `forward` (`QuantEmbedding.quantize_in_forward`) record it, so that
            # `load_params` rebuilds them that way. Exports without the key reload with the legacy plain lookup.
            if getattr(module, "quantize_in_forward", False):
                module_dict["quantize_in_forward"] = True  # type: ignore

            return module_dict

        for key, child_module in module.named_children():
            mod_name = name + "." + key
            child_result = NativeModelInfoBuilder._module_to_dict(
                child_module, mod_name, param_dict, compressed=compressed, reorder=reorder, gguf_blocks=gguf_blocks
            )
            module_dict[key] = child_result  # type: ignore

        module_dict.update(NativeModelInfoBuilder._save_direct_parameters(module, name, param_dict))  # type: ignore

        # Save registered buffers (e.g. smooth_factor) directly on this module.
        for buf_name, buf_tensor in module.named_buffers(recurse=False):
            buf_key = name + "." + buf_name
            module_dict[buf_name] = buf_key
            param_dict[buf_key] = buf_tensor.detach()

        return module_dict

    def build_model_info(
        self, param_dict: dict[str, torch.Tensor], compressed: bool = False, reorder: bool = True
    ) -> dict[str, Any]:
        gguf_blocks = self._encode_gguf_weights()
        model_dict: dict[str, Any] = {"config": {}, "structure": {}}
        for name, module in self.model.named_children():
            model_dict["structure"][name] = NativeModelInfoBuilder._module_to_dict(
                module, name, param_dict, compressed=compressed, reorder=reorder, gguf_blocks=gguf_blocks
            )

        if hasattr(self.model, "config"):
            if hasattr(self.model.config, "to_diff_dict"):
                model_dict["config"] = self.model.config.to_diff_dict()
            elif hasattr(self.model.config, "items"):
                model_dict["config"] = dict(self.model.config.items())

        return model_dict

    def build_model_config(self, param_dict: dict[str, torch.Tensor]) -> dict[str, Any]:
        model_dict: dict[str, Any] = {"config": {}, "structure": {}}
        named_modules = dict(self.model.named_modules(remove_duplicate=False))
        for name, module in named_modules.items():
            module_dict = {}
            if NativeModelInfoBuilder._contain_quantizer(module):
                if hasattr(module, "weight") and module.weight is not None:
                    weight_name = name + ".weight"
                    module_dict["weight"] = weight_name
                    param_dict[weight_name] = module.weight.detach()

                if hasattr(module, "bias") and module.bias is not None:
                    bias_name = name + ".bias"
                    module_dict["bias"] = bias_name
                    param_dict[bias_name] = module.bias.detach()

                if hasattr(module, "_weight_quantizer") and module._weight_quantizer is not None:
                    module_dict["weight_quant"] = NativeModelInfoBuilder._build_quant_info(
                        module._weight_quantizer, param_dict, "weight", name
                    )

                if hasattr(module, "_input_quantizer") and module._input_quantizer is not None:
                    module_dict["input_quant"] = NativeModelInfoBuilder._build_quant_info(
                        module._input_quantizer, param_dict, "input", name
                    )

                if hasattr(module, "_output_quantizer") and module._output_quantizer is not None:
                    module_dict["output_quant"] = NativeModelInfoBuilder._build_quant_info(
                        module._output_quantizer, param_dict, "output", name
                    )

                model_dict["structure"][name] = module_dict

        if hasattr(self.model, "config"):
            if hasattr(self.model.config, "to_diff_dict"):
                model_dict["config"] = self.model.config.to_diff_dict()
            elif hasattr(self.model.config, "items"):
                model_dict["config"] = dict(self.model.config.items())

        return model_dict

    @staticmethod
    def to_quantized_weight(quant_module: nn.Module, reorder: bool = True) -> None:
        weight_qspec = quant_module.weight_qspec

        if weight_qspec is None:
            return

        if weight_qspec.is_dynamic is not False:
            return

        dtype = weight_qspec.dtype.value
        ch_axis = weight_qspec.ch_axis
        group_size = weight_qspec.group_size
        round_method = getattr(weight_qspec.round_method, "value", None)
        qscheme_str_name = getattr(weight_qspec.qscheme, "value", None)
        scale = quant_module.weight_quantizer.scale.to(torch.float)
        zero_point = quant_module.weight_quantizer.zero_point

        quant_min = getattr(quant_module.weight_quantizer, "quant_min", None)
        quant_max = getattr(quant_module.weight_quantizer, "quant_max", None)

        res = quark.torch.kernel.scaled_real_quantize(  # type: ignore[attr-defined]
            dtype,
            quant_module.weight if quant_module.weight is None else quant_module.weight.cpu(),
            scale if scale is None else scale.cpu(),
            zero_point if zero_point is None else zero_point.cpu(),
            ch_axis,
            group_size,
            quant_min,
            quant_max,
            round_method,
            qscheme_str_name,
        )

        weight_pack = create_pack_method(qscheme_str_name, weight_qspec.dtype.value)
        res = weight_pack.pack(res, reorder)

        quant_module.weight.requires_grad_(False)
        quant_module.weight.data = res.data

    @staticmethod
    def _gguf_weight(quant_module: nn.Module) -> torch.Tensor:
        """The weight of a GGUF-quantized module as its forward sees it: a pre-quantized layer is dequantized first."""
        if isinstance(quant_module, QuantLinear):
            return quant_module.get_dequantized_weight().detach()
        return quant_module.weight.detach()

    @staticmethod
    def _gguf_importance(quant_module: nn.Module) -> torch.Tensor | None:
        """The importance vector (imatrix) of the weight of ``quant_module``, or ``None`` if it has none."""
        observer = quant_module.weight_quantizer.observer
        return observer.importance if isinstance(observer, GgufObserver) else None

    @staticmethod
    def _gguf_real_quantizer(quant_module: nn.Module, weight: torch.Tensor) -> Any:
        return get_real_quantizer(
            qspec=quant_module.weight_qspec,
            quantizer=quant_module.weight_quantizer,
            reorder=False,
            real_quantized=True,
            float_dtype=weight.dtype,
            device=weight.device,
        )

    def _encode_gguf_weights(self) -> dict[nn.Module, torch.Tensor]:
        """
        Encode the weights of all the ``gguf_*`` modules of the model into GGUF blocks, on the CPU.

        The GGUF encoders launch many small kernels per call, so encoding many small weights one by one, such as the
        experts of a mixture of experts layer, is dominated by launch overhead. The weights that share the GGUF
        format, shape, dtype, device and the importance handling are therefore encoded together, up to
        ``GGUF_ENCODING_ELEMENTS_PER_CALL`` elements per call, see :meth:`batch_to_gguf_blocks`. The blocks are
        byte-identical to encoding each weight on its own. Larger weights are encoded in row chunks.

        :return: The GGUF blocks of each ``gguf_*`` module, on the CPU.
        :rtype: dict[torch.nn.Module, torch.Tensor]
        """
        modules_by_encoding_group: dict[tuple[Any, ...], list[nn.Module]] = {}
        for module in self.model.modules():
            if not NativeModelInfoBuilder._is_gguf_weight(module) or getattr(module, "weight", None) is None:
                continue
            weight_qspec = module.weight_qspec
            importance = NativeModelInfoBuilder._gguf_importance(module)
            importance_signature = None if importance is None else (importance.shape, importance.dtype)
            encoding_group = (
                weight_qspec.dtype,
                weight_qspec.ch_axis,
                weight_qspec.group_size,
                module.weight.shape,
                module.weight.dtype,
                module.weight.device,
                importance_signature,
                isinstance(module, QuantLinear),
            )
            modules_by_encoding_group.setdefault(encoding_group, []).append(module)

        gguf_blocks: dict[nn.Module, torch.Tensor] = {}
        for group_modules in modules_by_encoding_group.values():
            first_module = group_modules[0]
            modules_per_call = 1
            # The stacked weights have one more leading dimension, which only fits a blocking axis counted from the end.
            if first_module.weight_qspec.ch_axis < 0:
                modules_per_call = max(1, GGUF_ENCODING_ELEMENTS_PER_CALL // first_module.weight.numel())
            for first_index in range(0, len(group_modules), modules_per_call):
                call_modules = group_modules[first_index : first_index + modules_per_call]
                restore = None
                try:
                    # Inside the try: if preparing fails halfway, `prepare_weights` undoes its own changes itself.
                    logical_weights: dict[nn.Module, torch.Tensor] = {}
                    if self.prepare_weights is not None:
                        logical_weights, restore = self.prepare_weights(call_modules)
                    call_blocks = NativeModelInfoBuilder.batch_to_gguf_blocks(call_modules, logical_weights)
                finally:
                    if restore is not None:
                        restore()
                for call_module, blocks in zip(call_modules, call_blocks, strict=True):
                    # Keep the blocks on CPU rather than accumulating them on the accelerator until the export is written.
                    gguf_blocks[call_module] = blocks.cpu()
        return gguf_blocks

    @staticmethod
    def batch_to_gguf_blocks(
        quant_modules: list[nn.Module], logical_weights: dict[nn.Module, torch.Tensor] | None = None
    ) -> list[torch.Tensor]:
        """
        Quantize the weights of several GGUF-quantized modules into raw GGUF blocks (uint8) in one call of the real
        quantizer, without modifying the modules.

        The modules must share the ``gguf_*`` format, the shape, dtype and device of their weight, and either all or
        none of them must have an importance vector of the same shape. The weights are stacked, with their importance
        vectors, so each weight is encoded exactly as if it were encoded alone. A single weight larger than
        ``GGUF_ENCODING_ELEMENTS_PER_CALL`` elements is encoded in row chunks.

        :param list[torch.nn.Module] quant_modules: Modules whose ``weight_qspec`` is a ``gguf_*`` dtype.
        :param logical_weights: Optional. The weights to encode instead of the logical weights of some of the modules.

        :return: The GGUF blocks of each module, in the order of ``quant_modules``, on the device of the weights, each
            one owning its storage.
        :rtype: list[torch.Tensor]
        """
        logical_weights = logical_weights or {}
        if len(quant_modules) == 1:
            return [NativeModelInfoBuilder.to_gguf_blocks(quant_modules[0], logical_weights.get(quant_modules[0]))]

        weights = []
        for quant_module in quant_modules:
            if quant_module in logical_weights:
                weights.append(logical_weights[quant_module])
            else:
                weights.append(NativeModelInfoBuilder._gguf_weight(quant_module))
        # Every module gets its own real quantizer, like when it is encoded alone: creating it also sets the
        # `is_dynamic` field of the quantization spec of the module that the exported description reads.
        real_quantizers = [
            NativeModelInfoBuilder._gguf_real_quantizer(quant_module, weight)
            for quant_module, weight in zip(quant_modules, weights, strict=True)
        ]
        real_quantizer = real_quantizers[0]
        if real_quantizer.importance is not None:
            # The encoder takes one importance per matrix of a weight, so a shared (K,) importance is expanded to the
            # leading dimensions of its own weight before the stack, e.g. (E, K) for a stacked-expert weight (E, R, K).
            stacked_importances = []
            for quantizer, weight in zip(real_quantizers, weights, strict=True):
                importance_shape = (*weight.shape[:-2], quantizer.importance.shape[-1])
                stacked_importances.append(quantizer.importance.expand(importance_shape))
            real_quantizer.importance = torch.stack(stacked_importances)
        blocks = real_quantizer.to_real_quantize_params(torch.stack(weights))
        return [module_blocks.clone() for module_blocks in blocks.unbind(0)]

    @staticmethod
    def to_gguf_blocks(quant_module: nn.Module, weight: torch.Tensor | None = None) -> torch.Tensor:
        """
        Real-quantize the weight of a GGUF-quantized module into its raw GGUF blocks (uint8) with the real quantizer of
        its ``weight_qspec``, without modifying the module. The weight of a pre-quantized layer (FP8, packed INT4, ...)
        is dequantized first, as its forward does. A weight larger than ``GGUF_ENCODING_ELEMENTS_PER_CALL`` elements is
        encoded in chunks of rows, which gives the same blocks and bounds the memory of the encoder.

        :param torch.nn.Module quant_module: Module whose ``weight_qspec`` is a ``gguf_*`` dtype.
        :param weight: Optional. The weight to encode instead of the logical weight of the module.

        :return: The GGUF blocks, on the device of the weight.
        :rtype: torch.Tensor
        """
        if weight is None:
            weight = NativeModelInfoBuilder._gguf_weight(quant_module)
        return NativeModelInfoBuilder._gguf_real_quantizer(quant_module, weight).to_real_quantize_params(weight)
