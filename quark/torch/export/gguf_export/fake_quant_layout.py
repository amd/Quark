#
# Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""
Make the fake quantization of a model group the columns of a weight like the GGUF file does.

``export_gguf`` rearranges some weights before it encodes them (the value-head column order of the
``linear_attn.out_proj`` of Qwen3.5, see ``ConfigDrivenModelWriter.pre_encoding_rules``), because that rearrangement cuts
the 256-value blocks of ``Q4_K``, ``IQ4_XS`` and the ``IQ2`` formats and llama.cpp encodes the rearranged weight. The
GGUF blocks therefore group the columns differently from the fake quantization of Quark, which groups them in Hugging
Face order, so the weight stored in the file is not the weight that Quark evaluates.
:py:func:`align_gguf_fake_quantization` closes that gap for evaluation.
"""

from __future__ import annotations

import torch
from torch import nn

from quark.common.utils.import_utils import is_gguf_available_and_minimum_version
from quark.common.utils.log import ScreenLogger
from quark.torch.export.json_export.builder.native_model_info_builder import NativeModelInfoBuilder
from quark.torch.quantization.constants import GGUF_DTYPES
from quark.torch.quantization.tensor_quantize import NonScaledFakeQuantize

# The architecture configs need the `gguf` package. This module is imported by `quark.torch` whether or not it is
# installed, so the import is guarded like in `quark.torch.export.api`, and `align_gguf_fake_quantization` reports
# a missing `gguf` when it is called.
if is_gguf_available_and_minimum_version():
    from quark.torch.export.gguf_export.config_driven_model_writer import (
        ConfigDrivenModelWriter,
        register_architecture_configs,
    )

__all__ = ["ColumnOrderedGgufFakeQuantize", "align_gguf_fake_quantization"]

logger = ScreenLogger(__name__)


class ColumnOrderedGgufFakeQuantize(NonScaledFakeQuantize):
    """
    A :py:class:`NonScaledFakeQuantize` that quantizes the columns of a weight in the order of the GGUF file.

    The columns of the input are permuted into ``column_order`` (``column_order[j]`` is the Hugging Face column that
    the exported weight holds at column ``j``) before the GGUF blocks are formed, and the result is permuted back, so
    the output keeps the layout of the input. The importance vector of the observer follows the columns, like it does
    when the exporter encodes the weight. Nothing else differs from the parent class: the dtype, the quantization
    spec, the observer and the state stay those of the quantizer whose class was swapped, so the exporter, the MTP
    export and the imatrix algorithm treat it like any other quantizer.
    """

    #: The original column of every column of the exported weight; set by :py:func:`align_gguf_fake_quantization`.
    column_order: torch.Tensor

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        if not self.is_fake_quant_enabled:
            return super().forward(X)
        order = self.column_order.to(X.device)
        # The inverse permutation: where each original column went.
        inverse_order = torch.argsort(order)
        original_importance = getattr(self.observer, "importance", None)
        try:
            if original_importance is not None:
                self.observer.importance = original_importance[..., order.to(original_importance.device)]
            return super().forward(X[..., order])[..., inverse_order]
        finally:
            # Also when the quantization raises: the model must not keep a permuted importance vector.
            if original_importance is not None:
                self.observer.importance = original_importance


def align_gguf_fake_quantization(model: nn.Module, architecture_config: str | None = None) -> list[str]:
    """
    Make the fake quantization of the GGUF-quantized weights that ``export_gguf`` rearranges before encoding group
    their columns like the exported file, so that the weight Quark evaluates is the weight stored in the GGUF file.

    Why: some tensor rules of an architecture configuration (the value-head column reorder of the Qwen3.5
    ``linear_attn.out_proj``) cut the 256-value blocks of ``Q4_K``, ``IQ4_XS`` and the ``IQ2`` formats, so llama.cpp, and
    ``export_gguf`` after it, rearrange the weight before they encode it. Without this call the fake quantization groups
    the columns in Hugging Face order and its result differs from the exported blocks. Weights whose rules only move
    whole blocks (the 32-value formats) are exported by moving the encoded blocks and are left untouched.

    Call it once after quantizing the model (and after any imatrix algorithm) and before evaluating it. It does not
    change the export: the blocks written by ``export_gguf`` are the same with or without it. The call is idempotent.

    :param torch.nn.Module model: The quantized model.
    :param Optional[str] architecture_config: A JSON architecture configuration (file or directory) to register first,
        as the argument of ``export_gguf`` does. Not needed if it is already registered.
    :return: The names of the modules whose weight quantizer was aligned.
    :raises ImportError: If the ``gguf`` package is missing or too old.
    """
    if not is_gguf_available_and_minimum_version():
        raise ImportError(
            "`align_gguf_fake_quantization` reads GGUF architecture configs, which need the `gguf` package "
            "(the `gguf-py` of llama.cpp a946eb541a6d or newer for the Qwen3.5 configs)."
        )
    if architecture_config is not None:
        register_architecture_configs(architecture_config)
    config = getattr(model, "config", None)
    if config is None:
        return []
    model_config = config.to_dict()
    if not model_config.get("architectures"):
        model_config["architectures"] = [type(model).__name__]
    planner = ConfigDrivenModelWriter.for_model_config(model_config)
    if planner is None:
        return []

    aligned: list[str] = []
    for module_name, module in model.named_modules():
        quantizer = getattr(module, "_weight_quantizer", None)
        if not isinstance(quantizer, NonScaledFakeQuantize) or quantizer.dtype not in GGUF_DTYPES:
            continue
        # The same planner calls as the exporter, on the same weight, so the order is exactly the exporter's.
        weight = NativeModelInfoBuilder._gguf_weight(module)
        weight_name = f"{module_name}.weight"
        indices = planner.pre_encoding_rules(weight_name, tuple(weight.shape), quantizer.dtype.to_block_size())
        if not indices:
            continue
        _, columns = planner.apply_pre_encoding_rules(weight_name, weight, indices)
        quantizer.__class__ = ColumnOrderedGgufFakeQuantize
        quantizer.column_order = columns
        aligned.append(module_name)
    if aligned:
        logger.info(f"Aligned the fake quantization of {len(aligned)} weights with the column order of the GGUF file.")
    return aligned
