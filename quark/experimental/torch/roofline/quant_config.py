#
# Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Standard Quark JSON loading and non-mutating per-layer precision resolution."""

from __future__ import annotations

import fnmatch
import json
import os
import re
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

from quark.torch.quantization.config.config import QConfig, QLayerConfig, QTensorConfig
from quark.torch.quantization.model_transformation import (
    _has_glob_meta,
    get_layer_name_quant_config,
    is_layer_excluded,
)

from .operators import OpDtypeInfo

QuantConfigInput = QConfig | dict[str, Any] | str | Path | None


def load_quant_config(config: QuantConfigInput) -> QConfig:
    """Read a QConfig, its standard JSON dictionary, or a JSON file.

    :param config: Standard Quark config; ``None`` means the original model.
        A Hugging Face config containing ``quantization_config`` is also accepted.
    :return: A QConfig with canonical Quark tensor specifications.
    :raises ValueError: If the input is not a standard Quark configuration.
    """
    if config is None:
        return QConfig(global_quant_config=QLayerConfig())
    if isinstance(config, QConfig):
        return config
    if isinstance(config, str | Path):
        with Path(config).open(encoding="utf-8") as handle:
            config = json.load(handle)
    if not isinstance(config, dict):
        raise ValueError("Roofline quant_config must be a QConfig or a standard Quark JSON object/file.")
    if "global_quant_config" not in config and "quantization_config" in config:
        config = config["quantization_config"]
    if not isinstance(config, dict) or "global_quant_config" not in config:
        raise ValueError(
            "Standard Quark JSON must contain global_quant_config; partition-mode dictionaries are not supported."
        )

    def layer_defaults(layer: dict[str, Any]) -> dict[str, Any]:
        return {**QLayerConfig().to_dict(), **layer}

    normalized = {**QConfig(global_quant_config=QLayerConfig()).to_dict(), **config}
    normalized["global_quant_config"] = layer_defaults(normalized["global_quant_config"])
    for field in ("layer_quant_config", "layer_type_quant_config", "kv_cache_quant_config"):
        normalized[field] = {name: layer_defaults(value) for name, value in (normalized.get(field) or {}).items()}
    return QConfig.from_dict(normalized)


def first_tensor_config(value: Any) -> QTensorConfig | None:
    """Extract the single tensor spec supported by the ideal payload model."""
    if isinstance(value, QTensorConfig):
        return value
    if isinstance(value, list):
        if len(value) > 1:
            raise ValueError("Roofline does not model multi-stage tensor quantization specifications.")
        if value and isinstance(value[0], QTensorConfig):
            return value[0]
    return None


def tensor_payload(spec: QTensorConfig | None, fallback: float, label: str = "native") -> tuple[float, str]:
    if spec is None:
        return fallback, label
    bitwidth = spec.dtype.to_bitwidth()
    if not isinstance(bitwidth, int) or bitwidth <= 0:
        raise ValueError(f"Unsupported roofline tensor dtype: {spec.dtype}")
    return bitwidth / 8.0, str(spec.dtype.value)


def effective_layer_config(config: QLayerConfig | None, source: QLayerConfig | None = None) -> QLayerConfig:
    """Apply target tensor specs to the checkpoint's native specs without mutation.

    An excluded or empty target leaves source quantization intact. In particular,
    requesting a wider weight format cannot recover precision discarded by the
    source; activation and output overrides remain independent.
    """
    layer = config or QLayerConfig()
    if source is None:
        return layer
    tensors = {
        name: getattr(layer, name) if getattr(layer, name) is not None else getattr(source, name)
        for name in ("weight", "bias", "input_tensors", "output_tensors")
    }
    source_weight = first_tensor_config(source.weight)
    target_weight = first_tensor_config(layer.weight)
    if source_weight is not None and target_weight is not None:
        if target_weight.dtype.to_bitwidth() > source_weight.dtype.to_bitwidth():
            tensors["weight"] = source.weight
    return replace(layer, **tensors)


def resolve_dtype_info(
    config: QLayerConfig | None,
    *,
    native_weight_bpe: float,
    native_activation_bpe: float,
    native_quant_mode: str = "native",
) -> OpDtypeInfo:
    """Resolve independent W/A/O payload widths after source/target resolution.

    HBM reads the native activation once (at least BF16). Logical compute
    widths exclude weight storage overhead. Native storage retains recorded
    scales; new quantization buffers and conversion work are idealized away.
    """
    layer = config or QLayerConfig()
    source_fp8 = native_quant_mode == "fp8"
    native_weight_compute_bpe = 1.0 if source_fp8 else native_weight_bpe
    weight_compute_bpe = tensor_payload(first_tensor_config(layer.weight), native_weight_compute_bpe)[0]
    weight_bpe, weight_dtype = tensor_payload(
        first_tensor_config(layer.weight), native_weight_bpe, "fp8_e4m3" if source_fp8 else "native"
    )
    input_compute_bpe, input_dtype = tensor_payload(
        first_tensor_config(layer.input_tensors),
        1.0 if source_fp8 else native_activation_bpe,
        "fp8_e4m3" if source_fp8 else "native",
    )
    output_bpe, output_dtype = tensor_payload(first_tensor_config(layer.output_tensors), native_activation_bpe)
    return OpDtypeInfo(
        weight_bpe=min(weight_bpe, native_weight_bpe),
        input_bpe=max(native_activation_bpe, 2.0),
        input_compute_bpe=input_compute_bpe,
        output_bpe=output_bpe,
        weight_dtype=weight_dtype,
        input_dtype=input_dtype,
        output_dtype=output_dtype,
        weight_compute_bpe=min(weight_compute_bpe, native_weight_compute_bpe),
    )


def dtype_mode(info: OpDtypeInfo) -> str:
    """A display label only; calculations always use the resolved tensor specs."""
    if info.weight_dtype == info.input_dtype == info.output_dtype == "native":
        return "native"
    return f"W{info.weight_compute_bpe * 8:g}A{info.input_compute_bpe * 8:g}"


class LayerConfigResolver:
    """Mirror Quark's exact/glob/type/global and KV override precedence.

    Empty layer configs replace the whole global layer config; missing tensor
    fields are native, matching ``setup_config_per_layer``. Exclude patterns
    are matched verbatim, without implicitly excluding descendants.
    """

    def __init__(self, config: QConfig, *, exported: bool = False) -> None:
        self.config = config
        self.exported = exported
        self._cache: dict[tuple[str, tuple[str, ...]], QLayerConfig | None] = {}
        self._excluded_names: dict[str, int] = {}
        self._exclude_patterns: list[tuple[int, str]] = []
        if exported:
            # Retain positions so an earlier regex still short-circuits as before.
            for index, pattern in enumerate(config.exclude):
                if pattern.startswith("re:") or _has_glob_meta(pattern):
                    self._exclude_patterns.append((index, pattern))
                else:
                    self._excluded_names.setdefault(os.path.normcase(pattern), index)

    def _matches(self, name: str, pattern: str) -> bool:
        # Exported vLLM Quark checkpoints can use explicit regex prefixes.
        # Target QConfigs retain the normal Quark glob-only semantics.
        if self.exported and pattern.startswith("re:"):
            return re.match(pattern[3:], name) is not None
        return fnmatch.fnmatch(name, pattern)

    def resolve(self, name: str, module_type_names: tuple[str, ...]) -> QLayerConfig | None:
        key = (name, module_type_names)
        if key in self._cache:
            return self._cache[key]
        # A raw functional router is deliberately native in this model.
        if not module_type_names:
            return None
        if self.exported:
            exact_exclude = self._excluded_names.get(os.path.normcase(name))
            excluded = exact_exclude is not None
            for index, pattern in self._exclude_patterns:
                if exact_exclude is not None and index >= exact_exclude:
                    break
                if self._matches(name, pattern):
                    excluded = True
                    break
        else:
            excluded = is_layer_excluded(name, self.config.exclude)
        if excluded:
            result = None
        elif self.exported:
            result = self.config.layer_quant_config.get(name)
            if result is None:
                result = next(
                    (
                        layer
                        for pattern, layer in self.config.layer_quant_config.items()
                        if self._matches(name, pattern)
                    ),
                    None,
                )
        else:
            result = get_layer_name_quant_config(self.config, name)
        if result is None and not excluded:
            # The inherited global field is typed as BaseQLayerConfig, while
            # a Torch QConfig supplies a QLayerConfig.
            result = next(
                (
                    layer
                    for cls, layer in self.config.layer_type_quant_config.items()
                    if f"{cls.__module__}.{cls.__qualname__}" in module_type_names
                ),
                cast(QLayerConfig, self.config.global_quant_config),
            )
        # Quark applies each KV match after layer resolution; the last match
        # replaces the complete layer config. Excluded K/V retains output QDQ.
        for pattern, layer in self.config.kv_cache_quant_config.items():
            if self._matches(name, pattern):
                result = replace(layer, weight=None, input_tensors=None) if excluded else layer
        self._cache[key] = result
        return result

    def cache_payload(self, name: str, native_bpe: float) -> float:
        if not name:
            return native_bpe
        layer = self.resolve(name, ("torch.nn.modules.linear.Linear",))
        return tensor_payload(first_tensor_config(layer.output_tensors) if layer else None, native_bpe)[0]
