#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Model identity at three levels, recorded in artifacts and rechecked by every stage that loads a model.

- ``model_structure_fingerprint``: the quantizable Linear inventory (names, shapes, dtypes, storage layout).
- ``model_state_fingerprint``: every weight and buffer, after ``preprocess_for_quantization``.
- ``model_behavior_fingerprint``: the model and config classes plus behavior-relevant configuration.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping

import torch
from torch import nn

from quark.torch.utils.llm.model_preparation import preprocess_for_quantization

from ._serialization import sha256_json
from .errors import SchemaValidationError
from .quantizable_modules import QuantizableModule


def model_structure_fingerprint(model_type: str, modules: tuple[QuantizableModule, ...]) -> str:
    return sha256_json(
        {
            "model_type": model_type,
            "modules": [
                {
                    "name": module.name,
                    "weight_shape": module.weight_shape,
                    "source_dtype": module.source_dtype,
                    "storage_id": module.storage_id,
                    "storage_offset": module.storage_offset,
                    "weight_stride": module.weight_stride,
                    "storage_aliases": module.storage_aliases,
                }
                for module in modules
            ],
        }
    )


def model_state_fingerprint(model: nn.Module) -> str:
    """Hash the complete model state used for profiling and candidate evaluation.

    The state is hashed after ``preprocess_for_quantization``, the form that every stage profiles and
    quantizes, so a freshly loaded model and a profiled one agree. Preprocessing runs in place and is
    idempotent; it changes nothing for dense models but splits fused MoE experts into per-expert Linears,
    which renames their state entries.
    """
    preprocess_for_quantization(model)
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        if not isinstance(tensor, torch.Tensor):
            raise SchemaValidationError(f"Model state entry {name!r} is not a tensor.")
        value = tensor.detach().contiguous()
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.view(torch.uint8).cpu().numpy().tobytes())
    return f"sha256:{digest.hexdigest()}"


def _normalize_config_value(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _normalize_config_value(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_normalize_config_value(item) for item in value]
    return value


def model_behavior_fingerprint(model: nn.Module) -> str:
    """Hash the model and config classes plus behavior-relevant configuration."""
    config = getattr(model, "config", None)
    if config is None:
        raise SchemaValidationError("The model must expose config for behavior fingerprinting.")
    to_dict = getattr(config, "to_dict", None)
    config_payload = to_dict() if callable(to_dict) else vars(config)
    if not isinstance(config_payload, Mapping):
        raise SchemaValidationError("Model config serialization must return a mapping.")
    ignored_fields = {"_commit_hash", "_name_or_path", "name_or_path", "transformers_version"}
    normalized_config = {
        str(key): _normalize_config_value(value) for key, value in config_payload.items() if key not in ignored_fields
    }
    return sha256_json(
        {
            "model_class": f"{type(model).__module__}.{type(model).__qualname__}",
            "config_class": f"{type(config).__module__}.{type(config).__qualname__}",
            "config": normalized_config,
        }
    )


__all__ = ["model_behavior_fingerprint", "model_state_fingerprint", "model_structure_fingerprint"]
