#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from __future__ import annotations

import fnmatch
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from enum import StrEnum

import torch
from torch import nn

from quark.torch.quantization.inverse_quantizer import is_prequantized_linear

from ._serialization import StrictSchema, sha256_json
from .errors import SchemaValidationError

_LAYER_INDEX = re.compile(r"(?:^|\.)(?:layers|h)\.(\d+)(?:\.|$)")
_SUPPORTED_DTYPES = {torch.float16: "float16", torch.bfloat16: "bfloat16"}
# Storage dtypes of pre-quantized Linears (for example HF ``FP8Linear``) that are kept as they are.
_PREQUANTIZED_DTYPES = {torch.float8_e4m3fn: "float8_e4m3fn", torch.float8_e5m2: "float8_e5m2"}
SOURCE_DTYPE_NAMES = {**_SUPPORTED_DTYPES, **_PREQUANTIZED_DTYPES}


class ModuleStatus(StrEnum):
    SEARCHABLE = "searchable"
    FORCED_NATIVE_USER = "forced_native_user"
    FORCED_NATIVE_ALIAS = "forced_native_alias"
    FORCED_NATIVE_DEPLOYMENT = "forced_native_deployment"
    TEMPLATE_EXCLUDED = "template_excluded"
    # Already quantized in the source checkpoint: never searched, never costed, kept as it is.
    PREQUANTIZED = "prequantized"


# Modules that are not part of the quantizable parameter denominator.
OUTSIDE_QUANTIZABLE_SCOPE = (ModuleStatus.TEMPLATE_EXCLUDED, ModuleStatus.PREQUANTIZED)


@dataclass(frozen=True, slots=True)
class QuantizableModule(StrictSchema):
    name: str
    weight_shape: tuple[int, ...]
    source_dtype: str
    num_params: int
    layer_index: int | None
    storage_id: str
    storage_offset: int
    weight_stride: tuple[int, ...]
    storage_aliases: tuple[str, ...]
    status: ModuleStatus

    def __post_init__(self) -> None:
        if not self.name or len(self.weight_shape) != 2 or any(dimension <= 0 for dimension in self.weight_shape):
            raise SchemaValidationError("Quantizable modules require a named rank-2 weight with positive dimensions.")
        if self.status is ModuleStatus.PREQUANTIZED:
            if self.source_dtype not in _PREQUANTIZED_DTYPES.values():
                raise SchemaValidationError("Pre-quantized module source dtype must be an FP8 storage dtype.")
        elif self.source_dtype not in _SUPPORTED_DTYPES.values():
            raise SchemaValidationError("Quantizable module source dtype must be float16 or bfloat16.")
        if self.num_params != math.prod(self.weight_shape):
            raise SchemaValidationError("Quantizable module num_params does not match its weight shape.")
        if not self.storage_id.startswith("sha256:") or self.storage_offset < 0:
            raise SchemaValidationError("Quantizable module storage metadata is invalid.")
        if len(self.weight_stride) != len(self.weight_shape) or any(stride <= 0 for stride in self.weight_stride):
            raise SchemaValidationError("Quantizable module weight stride is invalid.")
        if self.storage_aliases != tuple(sorted(set(self.storage_aliases))):
            raise SchemaValidationError("Quantizable module storage aliases must be sorted and unique.")
        parameter_name = f"{self.name}.weight"
        if parameter_name not in self.storage_aliases:
            raise SchemaValidationError("Quantizable module storage aliases must include its weight parameter.")


@dataclass(frozen=True, slots=True)
class Inventory:
    modules: tuple[QuantizableModule, ...]
    matched_user_patterns: dict[str, tuple[str, ...]]
    # Index into ``module_search_spaces`` of the rule that matched each module, for modules matched by one.
    search_space_index: dict[str, int]


def _matches(name: str, pattern: str) -> bool:
    return fnmatch.fnmatchcase(name, pattern) or name == pattern or name.endswith(f".{pattern}")


def _storage_key(tensor: torch.Tensor) -> tuple[str, int, int]:
    if tensor.device.type == "meta":
        raise SchemaValidationError("MVP inventory requires materialized weights, not meta tensors.")
    storage = tensor.untyped_storage()
    return str(tensor.device), storage.data_ptr(), storage.nbytes()


_View = tuple[int, tuple[int, ...], tuple[int, ...]]


def _parameter_storage_views(model: nn.Module) -> dict[tuple[str, int, int], dict[str, _View]]:
    views: dict[tuple[str, int, int], dict[str, _View]] = defaultdict(dict)
    for name, parameter in model.named_parameters(remove_duplicate=False):
        views[_storage_key(parameter)][name] = (
            parameter.storage_offset(),
            tuple(parameter.shape),
            tuple(parameter.stride()),
        )
    return dict(views)


def _element_span(view: _View) -> tuple[int, int]:
    """Half-open range of storage elements that a strided view can touch."""
    offset, shape, stride = view
    if any(size == 0 for size in shape):
        return offset, offset
    return offset, offset + 1 + sum((size - 1) * step for size, step in zip(shape, stride, strict=True))


def _resolve_aliases(name: str, weight: torch.Tensor, views: dict[str, _View]) -> tuple[str, ...]:
    """Return the parameters that are exactly this weight, rejecting any partial overlap.

    Parameters on one storage are either full aliases (the same view, such as tied weights) or disjoint
    slices of it, such as the per-expert views ``QuarkExperts`` cuts out of a fused 3D expert tensor.
    """
    current = (weight.storage_offset(), tuple(weight.shape), tuple(weight.stride()))
    begin, end = _element_span(current)
    aliases = []
    for other_name, other in views.items():
        if other == current:
            aliases.append(other_name)
            continue
        other_begin, other_end = _element_span(other)
        if other_begin < end and begin < other_end:
            raise SchemaValidationError(
                f"Linear weight {name!r} partially overlaps parameter {other_name!r}; "
                "only full aliases or disjoint views of one storage are supported."
            )
    return tuple(sorted(aliases))


def _layer_index(name: str) -> int | None:
    match = _LAYER_INDEX.search(name)
    return int(match.group(1)) if match else None


def enumerate_linear_modules(
    model: nn.Module,
    *,
    template_excludes: tuple[str, ...],
    user_excludes: tuple[str, ...],
    search_space_patterns: tuple[tuple[str, ...], ...] = (),
) -> Inventory:
    """Enumerate post-preprocess Linear modules and assign an explicit status.

    ``search_space_patterns`` holds each ``module_search_spaces`` rule's patterns. A module matched by a rule is
    recorded in ``Inventory.search_space_index`` whatever its status; the exclusions still decide whether it is
    searched.
    """
    storage_views = _parameter_storage_views(model)
    linear_items = sorted(
        (
            (name, module)
            for name, module in model.named_modules(remove_duplicate=False)
            if isinstance(module, nn.Linear)
        ),
        key=lambda item: item[0],
    )
    if not linear_items:
        raise SchemaValidationError("The model contains no nn.Linear modules.")

    matched_user: dict[str, list[str]] = {pattern: [] for pattern in user_excludes}
    matched_search_space: dict[str, list[str]] = {
        pattern: [] for patterns in search_space_patterns for pattern in patterns
    }
    search_space_index: dict[str, int] = {}
    multiply_matched: dict[str, list[int]] = {}
    modules: list[QuantizableModule] = []
    for name, module in linear_items:
        weight = module.weight
        if weight.ndim != 2:
            raise SchemaValidationError(f"Linear weight {name!r} must be rank 2, got shape {tuple(weight.shape)}.")
        prequantized = weight.dtype in _PREQUANTIZED_DTYPES and is_prequantized_linear(module)
        if weight.dtype not in _SUPPORTED_DTYPES and not prequantized:
            raise SchemaValidationError(
                f"Linear weight {name!r} must use BF16 or FP16, got {str(weight.dtype).removeprefix('torch.')}."
            )

        aliases = _resolve_aliases(name, weight, storage_views[_storage_key(weight)])
        template_excluded = any(_matches(name, pattern) for pattern in template_excludes)
        matched_patterns = [pattern for pattern in user_excludes if _matches(name, pattern)]
        for pattern in matched_patterns:
            matched_user[pattern].append(name)
        rule_indices = []
        for index, patterns in enumerate(search_space_patterns):
            rule_matches = [pattern for pattern in patterns if _matches(name, pattern)]
            for pattern in rule_matches:
                matched_search_space[pattern].append(name)
            if rule_matches:
                rule_indices.append(index)
        if len(rule_indices) > 1:
            multiply_matched[name] = rule_indices
        elif rule_indices:
            search_space_index[name] = rule_indices[0]

        shares_storage = len(aliases) > 1
        if prequantized:
            status = ModuleStatus.PREQUANTIZED
        elif template_excluded:
            status = ModuleStatus.TEMPLATE_EXCLUDED
        elif matched_patterns:
            status = ModuleStatus.FORCED_NATIVE_USER
        elif shares_storage:
            status = ModuleStatus.FORCED_NATIVE_ALIAS
        else:
            status = ModuleStatus.SEARCHABLE

        modules.append(
            QuantizableModule(
                name=name,
                weight_shape=tuple(weight.shape),
                source_dtype=SOURCE_DTYPE_NAMES[weight.dtype],
                num_params=weight.numel(),
                layer_index=_layer_index(name),
                storage_id=sha256_json({"parameter_names": aliases}),
                storage_offset=weight.storage_offset(),
                weight_stride=tuple(weight.stride()),
                storage_aliases=aliases,
                status=status,
            )
        )

    unmatched = sorted(pattern for pattern, names in matched_user.items() if not names)
    if unmatched:
        raise SchemaValidationError(f"exclude_patterns did not match any Linear module: {unmatched}.")
    unmatched = sorted(pattern for pattern, names in matched_search_space.items() if not names)
    if unmatched:
        raise SchemaValidationError(f"module_search_spaces patterns did not match any Linear module: {unmatched}.")
    if multiply_matched:
        shown = dict(sorted(multiply_matched.items())[:5])
        raise SchemaValidationError(
            f"{len(multiply_matched)} module(s) are matched by more than one module_search_spaces rule "
            f"(module -> rule indices, first 5): {shown}. Make the rules' patterns disjoint."
        )

    return Inventory(
        modules=tuple(modules),
        matched_user_patterns={pattern: tuple(names) for pattern, names in matched_user.items()},
        search_space_index=search_space_index,
    )


__all__ = [
    "OUTSIDE_QUANTIZABLE_SCOPE",
    "SOURCE_DTYPE_NAMES",
    "Inventory",
    "ModuleStatus",
    "QuantizableModule",
    "enumerate_linear_modules",
]
