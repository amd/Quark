# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Resolve declarative checkpoint facts with the existing conversion operators."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from quark.torch.quantization.config.template import LLMTemplate
from quark.torch.quantization.file2file_quantization import _apply_weight_converters
from quark.torch.quantization.weight_convert import (
    Chunk,
    Concatenate,
    ConversionOps,
    SplitFusedExperts,
    WeightConverter,
)


def checkpoint_adapter_hash(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest() if path else ""


def resolve_checkpoint_layout(
    model_path: str, adapter_path: str = "", *, config: dict[str, Any] | None = None
) -> tuple[dict[str, Any], list[WeightConverter], dict[str, list[str]]]:
    """Read bound interpretation data; never execute code or rewrite the source."""
    from .checkpoint_metadata import checkpoint_source_stamp

    config = (
        json.loads((Path(model_path) / "config.json").read_text()) if config is None else json.loads(json.dumps(config))
    )
    if not isinstance(config, dict):
        raise ValueError("Checkpoint config must be a JSON object")
    model_type = config.get("model_type")
    converters = (
        list(LLMTemplate.get(model_type).f2f_weight_converters or [])
        if model_type in LLMTemplate.list_available()
        else []
    )
    if not adapter_path:
        return config, converters, {}
    data = json.loads(Path(adapter_path).read_text())
    if not isinstance(data, dict) or data.get("schema_version") != 1:
        raise ValueError("Unsupported checkpoint adapter schema")
    if data.get("source_stamp") != checkpoint_source_stamp(model_path):
        raise ValueError("Checkpoint adapter source changed")
    if set(data) - {"schema_version", "source_stamp", "config", "converters", "partition_patterns", "evidence"}:
        raise ValueError("Unknown checkpoint adapter fields")
    normalized = data.get("config", {})
    if not isinstance(normalized, dict):
        raise ValueError("Adapter config must be a JSON object")
    geometry_fields = {
        "hidden_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "num_global_key_value_heads",
        "global_head_dim",
        "qk_nope_head_dim",
        "qk_rope_head_dim",
        "v_head_dim",
        "linear_num_key_heads",
        "linear_num_value_heads",
        "linear_key_head_dim",
        "linear_value_head_dim",
        "num_experts",
        "n_routed_experts",
        "num_local_experts",
        "num_experts_per_tok",
        "num_selected_experts",
        "intermediate_size",
        "moe_intermediate_size",
    }
    if set(normalized) - geometry_fields - {"layer_types", "attention_k_eq_v"} or any(
        type(value) is not int or value < 0 for key, value in normalized.items() if key in geometry_fields
    ):
        raise ValueError("Adapter config permits canonical geometry facts only")
    if "layer_types" in normalized and (
        not isinstance(normalized["layer_types"], list)
        or not all(isinstance(value, str) for value in normalized["layer_types"])
    ):
        raise ValueError("Invalid adapter layer types")
    if "attention_k_eq_v" in normalized and type(normalized["attention_k_eq_v"]) is not bool:
        raise ValueError("Invalid adapter attention geometry")
    text_config = config.get("text_config")
    (text_config if isinstance(text_config, dict) else config).update(normalized)
    factories: dict[str, Callable[..., ConversionOps]] = {
        "Chunk": Chunk,
        "SplitFusedExperts": SplitFusedExperts,
        "Concatenate": Concatenate,
    }
    declarations = data.get("converters", [])
    if not isinstance(declarations, list):
        raise ValueError("Invalid checkpoint conversion declarations")
    if declarations:
        from quark.torch.quantization.file2file_utils import read_checkpoint_inventory

        inventory = read_checkpoint_inventory(model_path)
        for declaration in declarations:
            try:
                if set(declaration) != {"source_patterns", "target_patterns", "operations"} or any(
                    not isinstance(declaration[key], list)
                    or not declaration[key]
                    or not all(isinstance(value, str) and value for value in declaration[key])
                    for key in ("source_patterns", "target_patterns")
                ):
                    raise ValueError("Invalid converter declaration")
                operations = []
                for definition in declaration["operations"]:
                    arguments = dict(definition)
                    operation_type = arguments.pop("type")
                    if operation_type not in factories or any(type(value) is not int for value in arguments.values()):
                        raise ValueError("Unsupported operation")
                    operations.append(factories[operation_type](**arguments))
                converter = WeightConverter(
                    declaration["source_patterns"], declaration["target_patterns"], operations=operations
                )
                if len(converter.source_patterns) != 1 or not any(
                    key.endswith(converter.source_patterns[0]) for key in inventory
                ):
                    raise ValueError("Conversion must match stored tensors using one source suffix")
                converters.append(converter)
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"Invalid checkpoint conversion: {error}") from error
    patterns = data.get("partition_patterns", {})
    valid_partitions = {"self_attn", "linear_attn", "dense_mlp", "routed_moe", "shared_expert"}
    if (
        not isinstance(patterns, dict)
        or set(patterns) - valid_partitions
        or any(
            not isinstance(values, list) or not all(isinstance(value, str) for value in values)
            for values in patterns.values()
        )
    ):
        raise ValueError("Invalid checkpoint partition patterns")
    return config, converters, patterns


def converted_projection_shapes(
    key: str, shape: tuple[int, ...], converter: WeightConverter
) -> dict[str, tuple[int, int]]:
    """Execute the real file-to-file operator on meta tensors, without reading weights."""
    tensor = torch.empty(shape, device="meta")
    converted = _apply_weight_converters({key: tensor}, [converter])
    if sum(value.numel() for value in converted.values()) != tensor.numel() or any(
        value.ndim != 2 or min(value.shape) <= 0 for value in converted.values()
    ):
        raise ValueError(f"Invalid projection conversion: {key}")
    return {name: (int(value.shape[0]), int(value.shape[1])) for name, value in converted.items()}
