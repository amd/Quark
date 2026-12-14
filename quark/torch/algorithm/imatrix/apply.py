#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Hand each weight observer its slice of an imatrix before calibration runs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from quark.common.algorithm import Backend, EveryArchitecture, QuarkAlgorithm
from quark.common.utils.log import ScreenLogger
from quark.torch.algorithm.imatrix.io import load_module_imatrix
from quark.torch.quantization.config.config import AlgoConfig, QConfig
from quark.torch.quantization.config.type import Dtype
from quark.torch.quantization.constants import GGUF_DTYPES
from quark.torch.quantization.observer.imatrix_observer import (
    PerBlockMXWeightedObserver,
    PerGroupWeightedObserver,
    mx_search_supports,
    weighted_search_supports,
)
from quark.torch.quantization.observer.observer import GgufObserver, PerBlockMXObserver, PerGroupMinMaxObserver
from quark.torch.quantization.tensor_quantize import SequentialQuantize

__all__ = [
    "ImatrixApplyConfig",
    "ImatrixApplyProcessor",
    "attach_imatrix",
    "enable_weighted_observers",
    "gguf_embedding_dtypes",
]

logger = ScreenLogger(__name__)


@dataclass
class ImatrixApplyConfig(AlgoConfig):
    """Attaches the imatrix at ``imatrix_path`` (Quark's, or llama.cpp's GGUF or legacy ``.dat``) to every weighted
    observer."""

    name: str = "imatrix_apply"
    imatrix_path: str = "imatrix.safetensors"
    # Raise instead of quantizing modules the imatrix does not cover unweighted.
    require_all: bool = False
    # Maps a llama.cpp file's `blk.N.*` names onto the modules of decoder layer N.
    model_decoder_layers: str = "model.layers"


def _validate_order(names: list[str]) -> None:
    """`imatrix_apply` runs once, alone or after the `imatrix` collectors; a collector runs before any other
    algorithm, so it measures the original model."""
    others = [n for n in names if n not in ("imatrix", "imatrix_apply")]
    collectors = [i for i, n in enumerate(names) if n == "imatrix"]
    consumers = [i for i, n in enumerate(names) if n == "imatrix_apply"]
    if len(consumers) > 1:
        raise ValueError(f"`imatrix_apply` is configured {len(consumers)} times in {names}; configure it once.")
    if consumers and others:
        raise ValueError(f"`imatrix_apply` cannot be combined with `{others[0]}` in {names}.")
    if consumers and collectors and consumers[0] < collectors[-1]:
        raise ValueError(f"`imatrix_apply` is configured before the `imatrix` collector in {names}.")
    if collectors and others and names.index(others[0]) < collectors[-1]:
        raise ValueError(f"The `imatrix` collector comes after `{others[0]}` in {names}; put `imatrix` first.")


def enable_weighted_observers(config: QConfig) -> None:
    """Validate the imatrix algorithm order and, when `imatrix_apply` is configured, swap every
    `PerGroupMinMaxObserver` / `PerBlockMXObserver` weight spec the weighted search supports to its weighted observer.
    GGUF weight specs need no swap: their quantizer always creates a `GgufObserver`, which takes the imatrix as is.

    Must run before the observers are instantiated. Without `imatrix_apply` nothing changes.
    """
    names = [algo.name.lower() for algo in config.algo_config or []]
    _validate_order(names)
    if "imatrix_apply" not in names:
        return

    layer_configs = [
        config.global_quant_config,
        *(config.layer_type_quant_config or {}).values(),
        *(config.layer_quant_config or {}).values(),
        # K/V projections are quantized with their `kv_cache_quant_config` entry, not their layer config.
        *(config.kv_cache_quant_config or {}).values(),
    ]
    n_weighted = 0
    skipped: list[str] = []
    for layer_config in layer_configs:
        weight: Any = layer_config.weight
        specs = weight if isinstance(weight, list) else [weight]
        for spec, next_spec in zip(specs, [*specs[1:], None], strict=True):
            if spec is None or spec.is_scale_quant:
                continue
            if spec.dtype in GGUF_DTYPES:
                n_weighted += 1
                continue
            supported = weighted_search_supports(spec.dtype, spec.group_size or 0)
            # The search ranks a candidate at its deployed value: on a single stage's own e8m0 / e5m3 grid, or, for a
            # float32 scale, at the e4m3 value nvfp4's realignment to its e4m3 stage deploys. Other combinations (a
            # single-stage e4m3 scale, an e5m3 scale before a scale stage, ...) would be searched off the deployed grid.
            scale_stage = next_spec is not None and next_spec.is_scale_quant
            e4m3_stage = scale_stage and next_spec.dtype == Dtype.fp8_e4m3
            on_deployed_grid = (spec.scale_format == "float32" and e4m3_stage) or (
                spec.scale_format in ("e8m0", "e5m3") and not scale_stage
            )
            if supported and spec.observer_cls in (PerGroupMinMaxObserver, PerGroupWeightedObserver):
                spec.observer_cls = PerGroupWeightedObserver
                n_weighted += 1
            elif (
                mx_search_supports(spec)
                and on_deployed_grid
                and spec.observer_cls in (PerBlockMXObserver, PerBlockMXWeightedObserver)
            ):
                spec.observer_cls = PerBlockMXWeightedObserver
                n_weighted += 1
            else:
                skipped.append(f"dtype={spec.dtype} observer={spec.observer_cls.__name__}")

    if n_weighted == 0:
        raise ValueError(
            "`imatrix_apply` is configured but no weight config supports the importance-weighted search "
            "(int2/4/8 per-group with `PerGroupMinMaxObserver`; static fp4 with `PerBlockMXObserver` and a single-stage "
            "e8m0 or e5m3 scale, or a float32 scale before an fp8_e4m3 scale stage; or a GGUF format). "
            f"Weight configs seen: {skipped or 'none'}"
        )
    if skipped:
        logger.warning(f"imatrix: {len(skipped)} weight config(s) stay unweighted: {skipped[:3]}")


def _weighted_observers(
    module: nn.Module,
) -> list[PerGroupWeightedObserver | PerBlockMXWeightedObserver | GgufObserver]:
    # An embedding looks rows up instead of multiplying its input: it has no input channels to weight. The `imatrix`
    # collector records none for it, and llama.cpp uses no imatrix for `token_embd`.
    if isinstance(module, nn.Embedding | nn.EmbeddingBag):
        return []
    # A list of specs (e.g. fp8 -> int4 progressive, nvfp4) becomes a `SequentialQuantize` with one observer per stage.
    quantizer = getattr(module, "_weight_quantizer", None)
    stages = quantizer if isinstance(quantizer, SequentialQuantize) else [quantizer]
    observers = [getattr(stage, "observer", None) for stage in stages]
    return [o for o in observers if isinstance(o, PerGroupWeightedObserver | PerBlockMXWeightedObserver | GgufObserver)]


def gguf_embedding_dtypes(model: nn.Module) -> dict[int, Dtype]:
    """The GGUF format of every embedding of ``model`` that quantizes its weight to one, keyed by the ``id`` of the
    weight ``Parameter``, which an output projection tied to the embedding shares."""
    dtypes: dict[int, Dtype] = {}
    for module in model.modules():
        if isinstance(module, nn.Embedding | nn.EmbeddingBag):
            dtype = getattr(getattr(module, "_weight_quantizer", None), "dtype", None)
            if dtype in GGUF_DTYPES:
                dtypes[id(module.weight)] = dtype
    return dtypes


def _imatrix_observers(
    module: nn.Module, embedding_dtypes: dict[int, Dtype]
) -> list[PerGroupWeightedObserver | PerBlockMXWeightedObserver | GgufObserver]:
    """The observers of ``module`` that take its imatrix entry. A GGUF output projection tied to a GGUF embedding takes
    none: the GGUF file stores the shared weight once, as ``token_embd``, which is encoded without an imatrix (like
    llama.cpp's), and the projection must compute with that same encoding. One tied to an embedding that is not
    quantized to a GGUF format computes with its own encode, and keeps its entry."""
    observers = _weighted_observers(module)
    if id(getattr(module, "weight", None)) in embedding_dtypes:
        observers = [observer for observer in observers if not isinstance(observer, GgufObserver)]
    return observers


def _input_channels(module: nn.Module) -> int:
    """The number of input channels of ``module``: its logical ``in_features``, which the stored weight of a
    pre-quantized layer (packed INT4, ...) does not have, or else the width of its weight."""
    return getattr(module, "in_features", None) or module.weight.shape[-1]


def attach_imatrix(model: nn.Module, imatrix: dict[str, torch.Tensor]) -> tuple[int, list[str]]:
    """Set ``observer.importance`` from ``imatrix``; returns the number attached and the modules with no entry."""
    attached, missing = 0, []
    embedding_dtypes = gguf_embedding_dtypes(model)
    for name, module in model.named_modules():
        observers = _imatrix_observers(module, embedding_dtypes)
        if not observers:
            continue
        value = imatrix.get(name)
        if value is None:
            missing.append(name)
            continue
        width = _input_channels(module)
        if value.shape != (width,):
            raise ValueError(
                f"The imatrix entry for '{name}' has shape {tuple(value.shape)}, but the module has {width} "
                "input channels: the imatrix was collected on a different model."
            )
        for observer in observers:
            observer.importance = value
        attached += 1
    return attached, missing


class ImatrixApplyProcessor(QuarkAlgorithm):
    name = "imatrix_apply"
    config_class = ImatrixApplyConfig
    backend = Backend.TORCH
    presets = EveryArchitecture(ImatrixApplyConfig)

    @torch.no_grad()
    def apply(self) -> None:
        embedding_dtypes = gguf_embedding_dtypes(self.model)
        widths = {}
        for name, module in self.model.named_modules():
            if _imatrix_observers(module, embedding_dtypes):
                widths[name] = _input_channels(module)
        imatrix = load_module_imatrix(self.config.imatrix_path, widths, self.config.model_decoder_layers)
        attached, missing = attach_imatrix(self.model, imatrix)
        if not attached:
            raise RuntimeError(
                f"None of the {len(missing)} weighted modules has an entry in {self.config.imatrix_path} (e.g. "
                f"{missing[:3]}): check the module names, `model_decoder_layers` and that it is this model's imatrix."
            )
        if missing and self.config.require_all:
            raise RuntimeError(
                f"The imatrix covers {attached} of {attached + len(missing)} weighted modules; "
                f"missing e.g. {missing[:3]}. Set `require_all=False` to quantize them unweighted."
            )
        if missing:
            logger.warning(f"imatrix: {len(missing)} modules have no entry and stay unweighted, e.g. {missing[:3]}")
        logger.info(f"imatrix attached to {attached} weight quantizers from {self.config.imatrix_path}")
