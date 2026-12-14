#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Export support for raw parameters used by functional operators."""

import torch

from quark.torch.export.nn.modules.realquantizer import (
    SequentialRealQuantizer,
    StaticScaledRealQuantizer,
    get_real_quantizer,
)
from quark.torch.quantization.config.config import QTensorConfig
from quark.torch.quantization.constants import INT_QUANT_DTYPES
from quark.torch.quantization.nn.functional import (
    FUNCTIONAL_QUANTIZATION_TARGETS_NAME,
    FunctionalParameterTarget,
    get_calibrated_selector_input_quantizer_keys,
)
from quark.torch.quantization.tensor_quantize import SequentialQuantize


def _iter_static_qparam_stages(
    quantizer: torch.nn.Module,
) -> list[tuple[int, torch.nn.Module]]:
    """Return stages whose calibrated qparams must be serialized."""
    stages = list(quantizer) if isinstance(quantizer, SequentialQuantize) else [quantizer]
    return [
        (stage_index, stage)
        for stage_index, stage in enumerate(stages)
        if not stage.quant_spec.is_dynamic and hasattr(stage, "scale")
    ]


def _qparam_suffix(stage_index: int, occurrence_index: int, occurrence_count: int) -> str:
    """Compose functional occurrence and sequential-stage suffixes."""
    occurrence_suffix = f"_{occurrence_index}" if occurrence_count > 1 else ""
    stage_suffix = f"_{stage_index + 1}" if stage_index > 0 else ""
    return f"{occurrence_suffix}{stage_suffix}"


def _rank3_export_prefix(parameter_name: str, index: int) -> str:
    """
    Insert a leading-dimension index immediately before a parameter leaf name.

    Example: 3D `experts.gate_up_proj.weight` becomes:
    - `experts.0.gate_up_proj.weight`,
    - `experts.1.gate_up_proj.weight`,
    - `experts.2.gate_up_proj.weight`,
    etc.
    """
    prefix, separator, leaf_name = parameter_name.rpartition(".")
    if not separator:
        return f"{parameter_name}.{index}"
    return f"{prefix}.{index}.{leaf_name}"


def _selector_quantizers_by_index(
    parameter_target: FunctionalParameterTarget,
    parameter: torch.Tensor,
) -> dict[int, torch.nn.Module]:
    """Return complete axis-0 selector quantizers in leading-index order."""
    selector_axes = {
        tuple(axis for axis, coordinate in enumerate(selector) if coordinate is not None)
        for selector in parameter_target.weight_quantizer_identities.values()
    }
    if selector_axes != {(0,)}:
        raise NotImplementedError("Functional rank-3 export requires complete weight[index] selectors.")

    quantizers_by_index: dict[int, torch.nn.Module] = {}
    for key, selector in parameter_target.weight_quantizer_identities.items():
        index = selector[0]
        if not isinstance(index, int):
            raise RuntimeError("Invalid functional rank-3 selector identity.")
        quantizers_by_index[index] = parameter_target.selector_weight_quantizers[key]
    expected_indices = set(range(parameter.shape[0]))
    if set(quantizers_by_index) != expected_indices:
        raise RuntimeError("Functional rank-3 export requires one eagerly attached weight quantizer per axis-0 slice.")
    return quantizers_by_index


def fill_state_dict_for_input_quantization(
    state_dict: dict[str, torch.Tensor],
    parameter_name: str,
    parameter: torch.Tensor,
    parameter_target: FunctionalParameterTarget,
) -> dict[str, torch.Tensor]:
    """Export calibrated input qparams using the parameter rank's naming convention."""
    activation_selector_axes, calibrated_targets = get_calibrated_selector_input_quantizer_keys(parameter_target)
    if parameter.ndim == 3 and calibrated_targets:
        if activation_selector_axes != (0,):
            raise NotImplementedError(
                "Functional rank-3 input qparam export supports weight[index] selectors only; "
                f"got indexed axes {activation_selector_axes} for parameter {parameter_name!r}."
            )
        quantizer_keys_by_index = {
            selector_coordinates[0]: quantizer_keys
            for selector_coordinates, quantizer_keys in calibrated_targets.items()
        }
        occurrence_counts = {len(quantizer_keys) for quantizer_keys in quantizer_keys_by_index.values()}
        if len(occurrence_counts) != 1:
            raise NotImplementedError(
                "Functional rank-3 input qparam export requires every weight[index] selector to have the "
                f"same number of occurrences; got {sorted(occurrence_counts)} for {parameter_name!r}."
            )

        occurrence_count = occurrence_counts.pop()
        for occurrence_index in range(occurrence_count):
            for index in range(parameter.shape[0]):
                quantizer_key = quantizer_keys_by_index[index][occurrence_index]
                input_quantizer = parameter_target.input_quantizers[quantizer_key]
                export_prefix = _rank3_export_prefix(parameter_name, index)
                for stage_index, stage in _iter_static_qparam_stages(input_quantizer):
                    suffix = _qparam_suffix(stage_index, occurrence_index, occurrence_count)
                    state_dict[f"{export_prefix}.input_scale{suffix}"] = stage.scale
                    if stage.quant_spec.dtype in INT_QUANT_DTYPES and hasattr(stage, "zero_point"):
                        state_dict[f"{export_prefix}.input_zero_point{suffix}"] = stage.zero_point
        return state_dict

    input_quantizers = [
        parameter_target.input_quantizers[key]
        for key in sorted(
            parameter_target.calibrated_input_quantizer_keys,
            key=lambda key: parameter_target.input_quantizer_identities[key][1],
        )
    ]
    occurrence_count = len(input_quantizers)
    for occurrence_index, input_quantizer in enumerate(input_quantizers):
        for stage_index, stage in _iter_static_qparam_stages(input_quantizer):
            suffix = _qparam_suffix(stage_index, occurrence_index, occurrence_count)
            state_dict[f"{parameter_name}.input_scale{suffix}"] = stage.scale
            if stage.quant_spec.dtype in INT_QUANT_DTYPES and hasattr(stage, "zero_point"):
                state_dict[f"{parameter_name}.input_zero_point{suffix}"] = stage.zero_point
    return state_dict


def add_functional_parameter_export_state(
    model: torch.nn.Module,
    state_dict: dict[str, torch.Tensor],
    custom_mode: str,
    pack_method: str,
    weight_format: str,
) -> dict[str, torch.Tensor]:
    """
    Adds to `state_dict` the nn.Parameter to be exported.
    """
    targets = model.functional_quantization_targets
    if not isinstance(targets, torch.nn.ModuleDict):
        raise TypeError(f"{FUNCTIONAL_QUANTIZATION_TARGETS_NAME} must be a ModuleDict.")
    if custom_mode != "quark" or weight_format != "real_quantized":
        raise NotImplementedError(
            "Functional parameter export currently supports custom_mode='quark' and weight_format='real_quantized' only."
        )

    parameters = dict(model.named_parameters(remove_duplicate=False))
    parameter_targets: dict[str, FunctionalParameterTarget] = {}
    for target in targets.values():
        if isinstance(target, FunctionalParameterTarget):
            parameter_targets[target.parameter_name] = target

    for parameter_name, parameter_target in parameter_targets.items():
        parameter = parameters.get(parameter_name)
        if parameter is None:
            raise RuntimeError(f"Functional export target refers to missing parameter {parameter_name!r}.")
        if parameter.ndim > 3:
            raise NotImplementedError(
                "Functional parameter export supports only 2-D and 3-D parameters; "
                f"got {parameter.ndim}-D parameter {parameter_name!r}."
            )
        weight_quantizer = parameter_target.weight_quantizer
        weight_config = parameter_target.weight_qspec
        if weight_config is None:
            state_dict[f"{parameter_name}.weight"] = state_dict.pop(parameter_name)
            state_dict = fill_state_dict_for_input_quantization(state_dict, parameter_name, parameter, parameter_target)
            continue
        if parameter.ndim <= 2 and weight_quantizer is None:
            raise RuntimeError(f"Functional export target {parameter_name!r} is missing its weight quantizer.")
        if isinstance(weight_config, list):
            if parameter.ndim <= 2 and not isinstance(weight_quantizer, SequentialQuantize):
                raise TypeError("A sequential weight config requires a SequentialQuantize weight quantizer.")
            state_dict.pop(parameter_name, None)
            is_3d_parameter = parameter.ndim == 3

            if parameter.ndim <= 2:
                real_quantizer = get_real_quantizer(
                    qspec=weight_config,
                    quantizer=weight_quantizer,
                    reorder=pack_method == "reorder",
                    real_quantized=True,
                    float_dtype=torch.float32,
                    device=parameter.device,
                )
                if not isinstance(real_quantizer, SequentialRealQuantizer):
                    raise TypeError("Sequential functional weight export requires a SequentialRealQuantizer.")
                exported_weights = [(real_quantizer.real_quantize_static_weight(parameter), real_quantizer)]
            else:
                quantizers_by_index = _selector_quantizers_by_index(parameter_target, parameter)
                exported_weights = []
                for index in range(parameter.shape[0]):
                    real_quantizer = get_real_quantizer(
                        qspec=weight_config,
                        quantizer=quantizers_by_index[index],
                        reorder=pack_method == "reorder",
                        real_quantized=True,
                        float_dtype=torch.float32,
                        device=parameter.device,
                    )
                    if not isinstance(real_quantizer, SequentialRealQuantizer):
                        raise TypeError("Sequential functional weight export requires a SequentialRealQuantizer.")
                    exported_weights.append(
                        (real_quantizer.real_quantize_static_weight(parameter[index]), real_quantizer)
                    )

            packed_weights = [packed_weight for packed_weight, _ in exported_weights]
            real_quantizers = [real_quantizer for _, real_quantizer in exported_weights]
            if is_3d_parameter:
                for index, (packed_weight, real_quantizer) in enumerate(exported_weights):
                    export_prefix = _rank3_export_prefix(parameter_name, index)
                    state_dict[f"{export_prefix}.weight"] = packed_weight
                    for stage_index, stage in enumerate(real_quantizer):
                        suffix = f"_{stage_index + 1}" if stage_index > 0 else ""
                        state_dict[f"{export_prefix}.weight_scale{suffix}"] = stage.scale
                        if stage.qspec.dtype in INT_QUANT_DTYPES and hasattr(stage, "zero_point"):
                            state_dict[f"{export_prefix}.weight_zero_point{suffix}"] = stage.zero_point
            else:
                state_dict[f"{parameter_name}.weight"] = packed_weights[0]
                for stage_index, stage in enumerate(real_quantizers[0]):
                    suffix = f"_{stage_index + 1}" if stage_index > 0 else ""
                    state_dict[f"{parameter_name}.weight_scale{suffix}"] = stage.scale
                    if stage.qspec.dtype in INT_QUANT_DTYPES and hasattr(stage, "zero_point"):
                        state_dict[f"{parameter_name}.weight_zero_point{suffix}"] = stage.zero_point

            state_dict = fill_state_dict_for_input_quantization(state_dict, parameter_name, parameter, parameter_target)
            continue
        if not isinstance(weight_config, QTensorConfig):
            raise TypeError(f"Unsupported functional weight config type: {type(weight_config).__name__}.")

        if parameter.ndim == 3:
            state_dict.pop(parameter_name, None)
            quantizers_by_index = _selector_quantizers_by_index(parameter_target, parameter)
            for index in range(parameter.shape[0]):
                real_quantizer = StaticScaledRealQuantizer(
                    qspec=weight_config,
                    quantizer=quantizers_by_index[index],
                    reorder=pack_method == "reorder",
                    real_quantized=True,
                    float_dtype=parameter.dtype,
                    device=parameter.device,
                )
                packed_weight = real_quantizer.real_quantize_static_weight(parameter[index])
                export_prefix = _rank3_export_prefix(parameter_name, index)
                state_dict[f"{export_prefix}.weight"] = packed_weight
                state_dict[f"{export_prefix}.weight_scale"] = real_quantizer.scale.contiguous()
                if getattr(real_quantizer, "zero_point", None) is not None:
                    state_dict[f"{export_prefix}.weight_zero_point"] = real_quantizer.zero_point

            state_dict = fill_state_dict_for_input_quantization(state_dict, parameter_name, parameter, parameter_target)
            continue

        assert weight_quantizer is not None
        state_dict.pop(parameter_name, None)
        weight_scale = weight_quantizer.scale
        weight_zero_point = (
            getattr(weight_quantizer, "zero_point", None) if weight_config.dtype in INT_QUANT_DTYPES else None
        )
        real_quantizer = StaticScaledRealQuantizer(
            qspec=weight_config,
            quantizer=weight_quantizer,
            reorder=pack_method == "reorder",
            real_quantized=True,
            float_dtype=parameter.dtype,
            device=parameter.device,
        )
        packed_weight = real_quantizer.real_quantize_static_weight(parameter)
        weight_scale = real_quantizer.scale
        weight_zero_point = getattr(real_quantizer, "zero_point", None)

        state_dict[f"{parameter_name}.weight"] = packed_weight
        state_dict[f"{parameter_name}.weight_scale"] = weight_scale.contiguous()
        if weight_zero_point is not None:
            state_dict[f"{parameter_name}.weight_zero_point"] = weight_zero_point

        state_dict = fill_state_dict_for_input_quantization(state_dict, parameter_name, parameter, parameter_target)

    functional_state_prefix = f"{FUNCTIONAL_QUANTIZATION_TARGETS_NAME}."
    for key in tuple(state_dict):
        if key.startswith(functional_state_prefix):
            del state_dict[key]
    return state_dict
