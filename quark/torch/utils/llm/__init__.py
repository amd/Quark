#
# Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#


from importlib import import_module
from typing import Any

_EXPORT_MODULES = {
    "check_compatibility_before_quantization": "compatibility",
    "create_model_skeleton": "model_preparation",
    "get_model": "model_preparation",
    "get_quantization_oom_hint": "model_preparation",
    "quantization_oom_hint": "model_preparation",
    "get_per_block_calib_batch_size": "model_preparation",
    "get_tokenizer": "model_preparation",
    "move_model_to_device_if_it_fits": "model_preparation",
    "preprocess_for_quantization": "model_preparation",
    "prepare_for_moe_quant": "model_preparation",
    "save_model": "model_preparation",
    "set_seed": "model_preparation",
    "get_calib_dataloader": "data_preparation",
    "get_loader": "data_preparation",
    "get_trainer_dataset": "data_preparation",
    "get_wikitext2": "data_preparation",
    "maybe_save_preprocessors": "preprocessing",
}


def __getattr__(name: str) -> Any:
    """Keep model-only helpers out of metadata and file2file imports."""
    if name not in _EXPORT_MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"{__name__}.{_EXPORT_MODULES[name]}"), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = list(_EXPORT_MODULES)
