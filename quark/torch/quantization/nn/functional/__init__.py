#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Shared dispatch support for eager functional quantization targets."""

from __future__ import annotations

from collections import Counter

import torch
from torch import nn

from quark.common.config import BaseQLayerConfig
from quark.common.utils.log import ScreenLogger
from quark.torch.quantization.config.config import QConfig
from quark.torch.quantization.model_transformation import (
    get_layer_name_quant_config,
    is_layer_excluded,
    is_native_torch_module,
)
from quark.torch.quantization.nn.modules.mixin import QuantMixin
from quark.torch.quantization.utils import sync_moe_input_quantizer_qparam_groups

from .base import (
    SUPPORTED_FUNCTIONAL_OPERATORS,
    FunctionalQuantizationMode,
)
from .linear import FunctionalLinearTarget, FunctionalParameterTarget
from .types import FunctionalTargetMixin

FUNCTIONAL_QUANTIZATION_TARGETS_NAME = "functional_quantization_targets"

logger = ScreenLogger(__name__)


def prepare_functional_quantization(model: nn.Module, config: QConfig) -> None:
    """Install eager quantization handlers for supported functional operators."""
    targets = nn.ModuleDict()
    model.add_module(FUNCTIONAL_QUANTIZATION_TARGETS_NAME, targets)
    target_counts: Counter[str] = Counter()

    # Register weight quantization on nn.Parameter, so that nn.Parameter quantization
    # applies even for weight-only/dynamic schemes where model forward is not run.
    # There is thus no restriction on nn.Parameter being a member of a torch functional
    # call, this is intended.
    for module_name, module in model.named_modules(remove_duplicate=False):
        if isinstance(module, QuantMixin) or is_native_torch_module(module):
            continue
        for parameter_name, parameter in module.named_parameters(recurse=False):
            full_name = f"{module_name}.{parameter_name}" if module_name else parameter_name

            # TODO: Support 1D parameters functional quantization.
            if parameter.ndim == 1:
                continue

            if is_layer_excluded(full_name, config.exclude):
                continue

            parameter_config: BaseQLayerConfig | None = get_layer_name_quant_config(config, full_name)
            if parameter_config is None:
                parameter_config = config.global_quant_config

            target_key = f"parameter__{full_name.replace('.', '__')}"

            # Handles nn.Parameter quantization.
            targets[target_key] = FunctionalParameterTarget(parameter_config, parameter, full_name)
            # Keep the owning module in the summary key: e.g.
            # ``post_attention_layernorm.weight`` rather than just ``weight``.
            parameter_suffix = ".".join(full_name.rsplit(".", maxsplit=2)[-2:])
            target_counts[parameter_suffix] += 1

    row_format = "|{:^40}|{:^20}|"
    table = row_format.format("Parameter name suffix", "Number attached") + "\n"
    for parameter_suffix, count in sorted(target_counts.items()):
        table += row_format.format(parameter_suffix, count) + "\n"
    logger.info(f"Functional parameter target attachment summary:\n{table}")

    # Handles activation quantization.
    FunctionalQuantizationMode(model, targets, config)


def get_calibrated_selector_input_quantizer_keys(
    parameter_target: FunctionalParameterTarget,
) -> tuple[tuple[int, ...] | None, dict[tuple[int, ...], list[str]]]:
    """Group a parameter's calibrated input quantizers by selector coordinates."""
    selector_axes: tuple[int, ...] | None = None
    selector_quantizer_keys: dict[tuple[int, ...], list[str]] = {}

    for quantizer_key, (parameter_selector, occurrence_index) in parameter_target.input_quantizer_identities.items():
        if quantizer_key not in parameter_target.calibrated_input_quantizer_keys:
            continue
        target_selector_axes = tuple(
            axis for axis, coordinate in enumerate(parameter_selector) if coordinate is not None
        )
        target_selector_coordinates = tuple(coordinate for coordinate in parameter_selector if coordinate is not None)
        if selector_axes is None:
            selector_axes = target_selector_axes
        elif selector_axes != target_selector_axes:
            raise NotImplementedError(
                "Functional parameter activation calibration requires all linked functional targets "
                f"to index the same axes; got {selector_axes} and {target_selector_axes} "
                f"for {parameter_target.parameter_name!r}."
            )
        selector_quantizer_keys.setdefault(target_selector_coordinates, []).append(quantizer_key)

    for quantizer_keys in selector_quantizer_keys.values():
        quantizer_keys.sort(key=lambda key: parameter_target.input_quantizer_identities[key][1])

    return selector_axes, selector_quantizer_keys


def sync_functional_moe_input_quantizer_qparams(model: nn.Module) -> int:
    """Synchronize input qparams across axis-0 expert selectors after calibration."""
    targets = getattr(model, FUNCTIONAL_QUANTIZATION_TARGETS_NAME, None)
    if not isinstance(targets, nn.ModuleDict):
        return 0

    parameters = dict(model.named_parameters(remove_duplicate=False))

    # Collect input quantizers that must share an amax. The selector identifies
    # an expert and is intentionally omitted from the group key so all experts
    # for the same parameter, call occurrence, and quantizer index are grouped.
    grouped_quantizers: dict[tuple[str, int, int], list[tuple[str, nn.Module]]] = {}
    for parameter_target in targets.values():
        if not isinstance(parameter_target, FunctionalParameterTarget):
            continue
        if ".mlp.experts." not in parameter_target.parameter_name:
            continue

        parameter = parameters.get(parameter_target.parameter_name)
        if parameter is None:
            raise RuntimeError(
                f"Functional quantization target refers to missing parameter {parameter_target.parameter_name!r}."
            )

        calibrated_keys_by_occurrence: dict[int, list[str]] = {}
        for quantizer_key in parameter_target.calibrated_input_quantizer_keys:
            selector, occurrence_index = parameter_target.input_quantizer_identities[quantizer_key]
            selector_axes = tuple(axis for axis, coordinate in enumerate(selector) if coordinate is not None)
            if selector_axes == (0,):
                calibrated_keys_by_occurrence.setdefault(occurrence_index, []).append(quantizer_key)

        # Functional input quantizers are normally created lazily by routed
        # calls. When synchronization is explicitly enabled, materialize every
        # missing axis-0 expert for each observed occurrence so the shared amax
        # can initialize experts that received no calibration tokens.
        for occurrence_index, calibrated_keys in calibrated_keys_by_occurrence.items():
            reference_quantizer = parameter_target.input_quantizers[calibrated_keys[0]]
            reference_stage = (
                next(iter(reference_quantizer))
                if isinstance(reference_quantizer, nn.Sequential)
                else reference_quantizer
            )
            reference_scale = getattr(reference_stage, "scale", None)
            device = reference_scale.device if isinstance(reference_scale, torch.Tensor) else parameter.device
            for expert_index in range(parameter.shape[0]):
                selector = (expert_index,) + (None,) * (parameter.ndim - 1)
                quantizer_key = parameter_target._input_quantizer_key(selector, occurrence_index)
                quantizer_was_missing = quantizer_key not in parameter_target.input_quantizers
                input_quantizer = parameter_target.maybe_create_and_get_input_quantizer(
                    selector, occurrence_index, device
                )
                if quantizer_was_missing:
                    logger.warning(
                        "Functional MoE input quantizer for parameter %r, selector %s, occurrence %d "
                        "was not observed during calibration; initializing it from synchronized expert qparams.",
                        parameter_target.parameter_name,
                        selector,
                        occurrence_index,
                    )
                    reference_stages = (
                        list(reference_quantizer)
                        if isinstance(reference_quantizer, nn.Sequential)
                        else [reference_quantizer]
                    )
                    input_stages = (
                        list(input_quantizer) if isinstance(input_quantizer, nn.Sequential) else [input_quantizer]
                    )
                    if len(reference_stages) != len(input_stages):
                        raise RuntimeError("Functional input quantizers for one parameter must have matching stages.")
                    for input_stage, reference_stage in zip(input_stages, reference_stages, strict=True):
                        input_stage.enable_observer(reference_stage.is_observer_enabled)
                        input_stage.enable_fake_quant(reference_stage.is_fake_quant_enabled)
                parameter_target.calibrated_input_quantizer_keys.add(quantizer_key)

        for quantizer_key, (selector, occurrence_index) in parameter_target.input_quantizer_identities.items():
            # Synchronize only selectors indexing the axis-0 expert dimension.
            selector_axes = tuple(axis for axis, coordinate in enumerate(selector) if coordinate is not None)
            if selector_axes != (0,):
                continue
            quantizer = parameter_target.input_quantizers[quantizer_key]
            quantizers_list = list(quantizer) if isinstance(quantizer, nn.Sequential) else [quantizer]
            for quantizer_index, quantizer_module in enumerate(quantizers_list):
                # Keep different parameters, functional call occurrences, and
                # sequential quantizers in independent synchronization groups.
                group_key = (parameter_target.parameter_name, occurrence_index, quantizer_index)
                quantizer_name = f"{parameter_target.parameter_name}:{quantizer_key}:{quantizer_index}"
                if group_key not in grouped_quantizers:
                    grouped_quantizers[group_key] = []
                grouped_quantizers[group_key].append((quantizer_name, quantizer_module))

    return sync_moe_input_quantizer_qparam_groups(grouped_quantizers.values())


def validate_functional_activation_coverage(model: nn.Module) -> None:
    """Require static functional activation calibration to cover every selected parameter element."""
    targets = getattr(model, FUNCTIONAL_QUANTIZATION_TARGETS_NAME, None)
    if not isinstance(targets, nn.ModuleDict):
        return
    parameters = dict(model.named_parameters(remove_duplicate=False))
    for parameter_target in targets.values():
        if not isinstance(parameter_target, FunctionalParameterTarget):
            continue
        selector_axes, calibrated_targets = get_calibrated_selector_input_quantizer_keys(parameter_target)
        if not calibrated_targets:
            continue
        parameter = parameters.get(parameter_target.parameter_name)
        if parameter is None:
            raise RuntimeError(
                f"Functional quantization target refers to missing parameter {parameter_target.parameter_name!r}."
            )
        assert selector_axes is not None
        expected_selector_count = 1
        for axis in selector_axes:
            expected_selector_count *= parameter.shape[axis]
        if len(calibrated_targets) != expected_selector_count:
            raise NotImplementedError(
                "Functional parameter activation calibration is incomplete for "
                f"{parameter_target.parameter_name!r}: observed {len(calibrated_targets)} of "
                f"{expected_selector_count} selectors across indexed axes {selector_axes}."
            )


__all__ = [
    "FunctionalLinearTarget",
    "FunctionalParameterTarget",
    "FunctionalTargetMixin",
    "FunctionalQuantizationMode",
    "FUNCTIONAL_QUANTIZATION_TARGETS_NAME",
    "SUPPORTED_FUNCTIONAL_OPERATORS",
    "is_native_torch_module",
    "get_calibrated_selector_input_quantizer_keys",
    "prepare_functional_quantization",
    "sync_functional_moe_input_quantizer_qparams",
    "validate_functional_activation_coverage",
]
