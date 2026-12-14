#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Shared typing contracts for functional quantization handlers."""

from __future__ import annotations

from itertools import combinations
from typing import Any

import torch
from torch import nn

from quark.common.config import BaseQLayerConfig
from quark.torch.quantization.config.config import QConfig
from quark.torch.quantization.model_transformation import get_layer_name_quant_config, is_layer_excluded


class FunctionalTargetMixin:
    """Stateless helpers shared by functional operator target modules."""

    @staticmethod
    def key(module_name: str, call_index: int) -> str:
        """Return the stable key for a functional call target."""
        raise NotImplementedError

    @classmethod
    def create_target(
        cls,
        config: QConfig,
        parameter_names: dict[int, str],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> nn.Module | None:
        """Create a target module for a supported functional call."""
        raise NotImplementedError

    @classmethod
    def resolve_parameter(
        cls,
        parameter_names: dict[int, str],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> tuple[str, tuple[int | None, ...]] | None:
        """Resolve the source parameter and selector used by a functional call."""
        raise NotImplementedError

    @staticmethod
    def apply_call(
        functional_target: Any,
        parameter_target: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        parameter_name: str,
        parameter_selector: tuple[int | None, ...],
        occurrence_index: int,
    ) -> torch.Tensor:
        """Quantize and execute one supported functional call."""
        raise NotImplementedError

    @staticmethod
    def get_parameter_quant_config(
        config: QConfig,
        parameter_names: dict[int, str],
        tensor: torch.Tensor,
    ) -> BaseQLayerConfig | None:
        """Resolve the config for a registered parameter or one of its views."""
        parameter_name = FunctionalTargetMixin.get_parameter_name(parameter_names, tensor)
        if parameter_name is None:
            return None

        if is_layer_excluded(parameter_name, config.exclude):
            return None
        layer_config = get_layer_name_quant_config(config, parameter_name)
        return layer_config if layer_config is not None else config.global_quant_config

    @staticmethod
    def get_parameter_name(parameter_names: dict[int, str], tensor: torch.Tensor) -> str | None:
        """Return the registered name of a direct parameter or one-level parameter view."""
        if isinstance(tensor, nn.Parameter):
            return parameter_names.get(id(tensor))
        if isinstance(tensor._base, nn.Parameter):
            return parameter_names.get(id(tensor._base))
        return None

    @staticmethod
    def get_parameter_selector(tensor: torch.Tensor) -> tuple[int | None, ...]:
        """Return a hashable selector, using ``None`` for each full slice."""
        if isinstance(tensor, nn.Parameter):
            return ()
        assert isinstance(tensor._base, nn.Parameter)
        parameter = tensor._base
        rank_delta = parameter.ndim - tensor.ndim
        if rank_delta <= 0:
            raise NotImplementedError(
                "Functional parameter quantization supports only views created by integer parameter indexing."
            )
        if not parameter.is_contiguous():
            raise NotImplementedError("Functional parameter quantization requires a contiguous base parameter.")

        candidate_selectors: list[tuple[int | None, ...]] = []
        offset = tensor.storage_offset() - parameter.storage_offset()
        for indexed_axes in combinations(range(parameter.ndim), rank_delta):
            retained_axes = tuple(axis for axis in range(parameter.ndim) if axis not in indexed_axes)
            expected_shape = tuple(parameter.shape[axis] for axis in retained_axes)
            expected_stride = tuple(parameter.stride(axis) for axis in retained_axes)
            if tuple(tensor.shape) != expected_shape or tuple(tensor.stride()) != expected_stride:
                continue

            remaining_offset = offset
            selector: list[int | None] = [None] * parameter.ndim
            for indexed_axis in indexed_axes:
                indexed_stride = parameter.stride(indexed_axis)
                if indexed_stride == 0:
                    break
                index = remaining_offset // indexed_stride
                if not 0 <= index < parameter.shape[indexed_axis]:
                    break
                selector[indexed_axis] = index
                remaining_offset -= index * indexed_stride
            else:
                if remaining_offset == 0:
                    candidate_selectors.append(tuple(selector))

        if len(candidate_selectors) != 1:
            raise NotImplementedError(
                "Functional parameter quantization supports only unambiguous full-axis integer indexing views."
            )
        return candidate_selectors[0]
