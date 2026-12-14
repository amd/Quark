#
# Copyright (C) 2024 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

import torch
from torch import nn
from torch.nn import functional as F

from quark.common.config import BaseQTensorConfig
from quark.common.utils.import_utils import is_accelerate_available
from quark.common.utils.log import ScreenLogger
from quark.torch.quantization.config.config import QLayerConfig
from quark.torch.quantization.constants import GGUF_DTYPES
from quark.torch.quantization.tensor_quantize import NonScaledFakeQuantize
from quark.torch.utils.accelerate_helper import clone_align_devices_hook

if TYPE_CHECKING:
    from accelerate.hooks import AlignDevicesHook

if is_accelerate_available():
    from accelerate.hooks import add_hook_to_module

from .mixin import QuantMixin

logger = ScreenLogger(__name__)

__all__ = ["QuantEmbedding", "QuantEmbeddingBag"]


def _resolve_quantize_in_forward(quant_config: QLayerConfig, quantize_in_forward: bool) -> bool:
    """Decide whether an embedding keeps its floating-point weight and quantizes it in ``forward``.

    Otherwise the legacy behaviour applies: the fake-quantized weight replaces the stored weight when the layer is
    replaced, and ``forward`` is a plain lookup. A GGUF weight always needs the forward behaviour: GGUF encoders are not
    idempotent, so baking the encoded weight at replacement would make the export encode it a second time.
    """
    if quantize_in_forward:
        return True
    weight_specs: list[BaseQTensorConfig | None] = (
        list(quant_config.weight) if isinstance(quant_config.weight, list) else [quant_config.weight]
    )
    return any(weight_spec is not None and weight_spec.dtype in GGUF_DTYPES for weight_spec in weight_specs)


def _quantizes_looked_up_rows(module: QuantMixin) -> bool:
    """Whether ``forward`` may fake-quantize only the looked-up rows instead of the whole table.

    GGUF block formats encode each row independently (with the same per-column importance, if any), so quantizing the
    gathered rows gives exactly the rows of the quantized table, at a cost that depends on the number of looked-up
    tokens rather than on the size of the table. This also holds after ``freeze``, which keeps GGUF weights in
    floating point.
    """
    weight_quantizer = module._weight_quantizer
    return (
        isinstance(weight_quantizer, NonScaledFakeQuantize)
        and weight_quantizer.dtype in GGUF_DTYPES
        and not weight_quantizer.frozen_params
        and weight_quantizer.is_fake_quant_enabled
    )


def _quantize_rows(module: QuantMixin, rows: torch.Tensor) -> torch.Tensor:
    """Fake-quantize gathered embedding rows of shape ``(..., embedding_dim)``."""
    return module.get_quant_weight(rows.reshape(-1, rows.shape[-1])).reshape(rows.shape)


def _resolve_device_and_hook(
    float_module: nn.Module, device: torch.device | None
) -> tuple[torch.device, torch.device, AlignDevicesHook | None]:
    """Resolve the weight and buffer devices and preserve accelerate offloading, as ``QuantLinear`` does."""
    if device is None:
        device = float_module.weight.device

    buffer_device = device
    quark_hook = None
    if hasattr(float_module, "_hf_hook"):
        # Quantizer buffers are not in the offload weight map; keep them on the execution device.
        quark_hook = clone_align_devices_hook(float_module._hf_hook)
        if buffer_device == torch.device("meta"):
            buffer_device = float_module._hf_hook.execution_device

    return device, buffer_device, quark_hook


class QuantEmbedding(nn.Embedding, QuantMixin):
    """Quantized ``nn.Embedding``, with two behaviours selected by ``quantize_in_forward``.

    Legacy (``False``, the default): the fake-quantized weight replaces the stored weight when the layer is replaced,
    and ``forward`` is a plain lookup that calls no quantizer. Input and bias quantizers are created as configured.

    Forward (``True``): the original weight is retained until ``ModelQuantizer.freeze()`` and the weight and output
    quantizers are applied in ``forward``. With weight quantization active, ``max_norm`` renormalizes the temporary
    fake-quantized weight rather than the stored parameter. Integer lookup indices and nonexistent bias tensors are
    not quantized, so the input and bias specs are dropped.

    The two behaviours are kept as separate code paths so that the legacy one stays bit-identical. Use
    ``from_float``, which resolves the behaviour from the configuration, rather than constructing the module directly.
    """

    # Declared up front so that ``self.weight`` is typed where ``__init__`` reads it before assigning it.
    weight: torch.Tensor

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        padding_idx: int | None = None,
        max_norm: float | None = None,
        norm_type: float = 2.0,
        scale_grad_by_freq: bool = False,
        sparse: bool = False,
        _weight: torch.Tensor | None = None,
        quant_config: QLayerConfig | None = None,
        device: torch.device | None = None,
        quantize_in_forward: bool = False,
        **kwargs: Any,
    ) -> None:
        if quant_config is None:  # pragma: no cover
            quant_config = QLayerConfig()
        if quantize_in_forward:
            super().__init__(
                num_embeddings,
                embedding_dim,
                padding_idx=padding_idx,
                max_norm=max_norm,
                norm_type=norm_type,
                scale_grad_by_freq=scale_grad_by_freq,
                sparse=sparse,
                _weight=_weight,
                device=device,
            )
            if quant_config.input_tensors is not None or quant_config.bias is not None:
                logger.warning(
                    "Ignoring input and bias quantization for QuantEmbedding: inputs are integer indices, without bias."
                )
                quant_config = replace(quant_config, input_tensors=None, bias=None)
            if max_norm is not None and quant_config.weight is not None:
                logger.warning(
                    "QuantEmbedding max_norm renormalizes the fake-quantized weight, not the stored parameter."
                )
            buffer_device = device if device is not None else self.weight.device
        else:
            super().__init__(num_embeddings, embedding_dim)
            self.num_embeddings = num_embeddings
            self.embedding_dim = embedding_dim
            self.padding_idx = padding_idx
            self.max_norm = max_norm
            self.norm_type = norm_type
            self.scale_grad_by_freq = scale_grad_by_freq
            self.sparse = sparse
            if _weight is not None:
                self.weight = _weight
            # The legacy quantizer buffer device is CPU unless given.
            buffer_device = device if device is not None else torch.device("cpu")
        self.quantize_in_forward = quantize_in_forward
        self.init_quantizer(quant_config, buffer_device, **kwargs)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if not self.quantize_in_forward:
            return F.embedding(
                input,
                self.weight,
                self.padding_idx,
                self.max_norm,
                self.norm_type,
                self.scale_grad_by_freq,
                self.sparse,
            )
        if _quantizes_looked_up_rows(self):
            # Gather, then quantize the gathered rows only. `max_norm` renormalizes the quantized rows afterwards, as
            # the whole-table path below renormalizes the quantized table.
            output = F.embedding(
                input, self.weight, self.padding_idx, None, self.norm_type, self.scale_grad_by_freq, self.sparse
            )
            if input.numel() != 0:
                output = _quantize_rows(self, output)
                if self.max_norm is not None:
                    gathered_indices = torch.arange(input.numel(), device=input.device).reshape(input.shape)
                    output = F.embedding(
                        gathered_indices,
                        output.reshape(-1, self.embedding_dim).clone(),
                        max_norm=self.max_norm,
                        norm_type=self.norm_type,
                    )
            return self.get_quant_output(output)
        quant_weight = self.get_quant_weight(self.weight)
        output = F.embedding(
            input, quant_weight, self.padding_idx, self.max_norm, self.norm_type, self.scale_grad_by_freq, self.sparse
        )
        return self.get_quant_output(output)

    @classmethod
    def from_float(
        cls,
        float_module: nn.Module,
        quant_config: QLayerConfig,
        reload: bool = False,
        weight_tensor: torch.Tensor | None = None,
        device: torch.device | None = None,
        quantize_in_forward: bool = False,
        **kwargs: Any,
    ) -> nn.Module:
        if not _resolve_quantize_in_forward(quant_config, quantize_in_forward):
            quant_embedding = cls(
                float_module.num_embeddings,
                float_module.embedding_dim,
                float_module.padding_idx,
                float_module.max_norm,
                float_module.norm_type,
                float_module.scale_grad_by_freq,
                float_module.sparse,
                float_module.weight,
                quant_config,
                reload=reload,
            )
            if reload is True and weight_tensor is not None:
                quant_embedding.weight.data = weight_tensor.to(float_module.weight.device)
            else:
                quant_weight = quant_embedding.get_quant_weight(float_module.weight)
                quant_embedding.weight.data = quant_weight
            return quant_embedding

        device, buffer_device, quark_hook = _resolve_device_and_hook(float_module, device)
        if reload and weight_tensor is not None:
            initial_weight = weight_tensor.to(device)
        else:
            initial_weight = float_module.weight

        quant_embedding = cls(
            float_module.num_embeddings,
            float_module.embedding_dim,
            float_module.padding_idx,
            float_module.max_norm,
            float_module.norm_type,
            float_module.scale_grad_by_freq,
            float_module.sparse,
            initial_weight,
            quant_config,
            buffer_device,
            quantize_in_forward=True,
            reload=reload,
            **kwargs,
        )
        if reload and weight_tensor is not None:
            quant_embedding.weight.requires_grad_(float_module.weight.requires_grad)
        else:
            # Reuse the same Parameter to preserve tied weights; quantize only in forward and at freeze.
            quant_embedding.weight = float_module.weight
        if quark_hook is not None:
            add_hook_to_module(quant_embedding, quark_hook)
        return quant_embedding


class QuantEmbeddingBag(nn.EmbeddingBag, QuantMixin):
    """Quantized ``nn.EmbeddingBag`` with the same legacy and forward behaviours as ``QuantEmbedding``."""

    # Declared up front so that ``self.weight`` is typed where ``__init__`` reads it before assigning it.
    weight: torch.Tensor

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        max_norm: float | None = None,
        norm_type: float = 2.0,
        scale_grad_by_freq: bool = False,
        mode: str = "mean",
        sparse: bool = False,
        _weight: torch.Tensor | None = None,
        include_last_offset: bool = False,
        padding_idx: int | None = None,
        quant_config: QLayerConfig | None = None,
        device: torch.device | None = None,
        quantize_in_forward: bool = False,
        **kwargs: Any,
    ) -> None:
        if quant_config is None:  # pragma: no cover
            quant_config = QLayerConfig()
        if quantize_in_forward:
            super().__init__(
                num_embeddings,
                embedding_dim,
                max_norm=max_norm,
                norm_type=norm_type,
                scale_grad_by_freq=scale_grad_by_freq,
                mode=mode,
                sparse=sparse,
                _weight=_weight,
                include_last_offset=include_last_offset,
                padding_idx=padding_idx,
                device=device,
            )
            if quant_config.input_tensors is not None or quant_config.bias is not None:
                logger.warning(
                    "Ignoring input and bias quantization for QuantEmbeddingBag: inputs are integer indices, without bias."
                )
                quant_config = replace(quant_config, input_tensors=None, bias=None)
            if max_norm is not None and quant_config.weight is not None:
                logger.warning(
                    "QuantEmbeddingBag max_norm renormalizes the fake-quantized weight, not the stored parameter."
                )
            buffer_device = device if device is not None else self.weight.device
        else:
            super().__init__(num_embeddings, embedding_dim)
            self.num_embeddings = num_embeddings
            self.embedding_dim = embedding_dim
            self.max_norm = max_norm
            self.norm_type = norm_type
            self.scale_grad_by_freq = scale_grad_by_freq
            self.mode = mode
            self.sparse = sparse
            self.include_last_offset = include_last_offset
            self.padding_idx = padding_idx

            if _weight is not None:
                self.weight = _weight
            # The legacy quantizer buffer device is CPU unless given.
            buffer_device = device if device is not None else torch.device("cpu")
        self.quantize_in_forward = quantize_in_forward
        self.init_quantizer(quant_config, buffer_device, **kwargs)

    def forward(
        self, input: torch.Tensor, offsets: torch.Tensor | None = None, per_sample_weights: torch.Tensor | None = None
    ) -> torch.Tensor:
        padding_idx = self.padding_idx
        if self.quantize_in_forward and _quantizes_looked_up_rows(self) and input.numel() != 0:
            # Quantize only the distinct looked-up rows and run the bag over that compact table, with the indices and
            # the padding index remapped to it. The offsets and per-sample weights refer to positions, not to rows.
            looked_up_rows, input = torch.unique(input, return_inverse=True)
            weight = _quantize_rows(self, F.embedding(looked_up_rows, self.weight, sparse=self.sparse))
            if self.max_norm is not None:
                # `max_norm` renormalizes the table in place; the quantized rows are a view of the quantizer output.
                weight = weight.clone()
            if padding_idx is not None:
                padding_positions = torch.nonzero(looked_up_rows == padding_idx)
                padding_idx = int(padding_positions[0, 0]) if padding_positions.numel() != 0 else None
        elif self.quantize_in_forward:
            weight = self.get_quant_weight(self.weight)
        else:
            weight = self.weight
        output = F.embedding_bag(
            input,
            weight,
            offsets,
            self.max_norm,
            self.norm_type,
            self.scale_grad_by_freq,
            self.mode,
            self.sparse,
            per_sample_weights,
            self.include_last_offset,
            padding_idx,
        )
        if self.quantize_in_forward:
            return self.get_quant_output(output)
        return output

    @classmethod
    def from_float(
        cls,
        float_module: nn.Module,
        quant_config: QLayerConfig,
        reload: bool = False,
        weight_tensor: torch.Tensor | None = None,
        device: torch.device | None = None,
        quantize_in_forward: bool = False,
        **kwargs: Any,
    ) -> nn.Module:
        if not _resolve_quantize_in_forward(quant_config, quantize_in_forward):
            quant_embeddingbag = cls(
                float_module.num_embeddings,
                float_module.embedding_dim,
                float_module.max_norm,
                float_module.norm_type,
                float_module.scale_grad_by_freq,
                float_module.mode,
                float_module.sparse,
                float_module.weight,
                float_module.include_last_offset,
                float_module.padding_idx,
                quant_config,
                reload=reload,
            )
            if reload is True and weight_tensor is not None:
                quant_embeddingbag.weight.data = weight_tensor.to(float_module.weight.device)
            else:
                quant_weight = quant_embeddingbag.get_quant_weight(float_module.weight)
                quant_embeddingbag.weight.data = quant_weight
            return quant_embeddingbag

        device, buffer_device, quark_hook = _resolve_device_and_hook(float_module, device)
        if reload and weight_tensor is not None:
            initial_weight = weight_tensor.to(device)
        else:
            initial_weight = float_module.weight

        quant_embeddingbag = cls(
            float_module.num_embeddings,
            float_module.embedding_dim,
            float_module.max_norm,
            float_module.norm_type,
            float_module.scale_grad_by_freq,
            float_module.mode,
            float_module.sparse,
            initial_weight,
            float_module.include_last_offset,
            float_module.padding_idx,
            quant_config,
            buffer_device,
            quantize_in_forward=True,
            reload=reload,
            **kwargs,
        )
        if reload and weight_tensor is not None:
            quant_embeddingbag.weight.requires_grad_(float_module.weight.requires_grad)
        else:
            quant_embeddingbag.weight = float_module.weight
        if quark_hook is not None:
            add_hook_to_module(quant_embeddingbag, quark_hook)
        return quant_embeddingbag
