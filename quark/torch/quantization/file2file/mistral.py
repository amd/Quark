#
# Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Native Mistral checkpoint support for the file-to-file quantization flow.

Native Mistral Large 4 uses ``params.json`` for quantization metadata and a consolidated
shard index. The Hugging Face ``config.json`` identifies the model.
"""

from __future__ import annotations

import json
import os
from typing import Any

from quark.common.utils.log import ScreenLogger

logger = ScreenLogger(__name__)

MISTRAL_LARGE_4_MODEL_TYPE = "mistral_large4"
MISTRAL_PARAMS_FILE = "params.json"
MISTRAL_SCALE_SUFFIX = ".qscale_weight"
MISTRAL_INDEX_FILE = "consolidated.safetensors.index.json"
_MISTRAL_FP8_BLOCK_SIZE = (128, 128)


def load_mistral_model_config(model_dir_path: str, config: dict[str, Any] | None) -> dict[str, Any]:
    """Read the native block-FP8 source config and expose the shared file-to-file fields."""
    with open(os.path.join(model_dir_path, MISTRAL_PARAMS_FILE)) as params_file:
        params = json.load(params_file)

    if (params.get("quantization_config") or {}).get("quant_method") == "quark":
        raise NotImplementedError("Re-quantizing a native Mistral Quark export is not supported.")

    if config is None:
        config_path = os.path.join(model_dir_path, "config.json")
        raise FileNotFoundError(f"Native Mistral file-to-file requires a config.json sidecar at '{config_path}'.")

    quantization = params.get("quantization") or {}
    if not (
        quantization.get("qformat_weight") == "fp8_e4m3"
        and quantization.get("qscheme_weight") == quantization.get("qscheme_act") == "BLOCK"
        and quantization.get("qdynamic_act") is True
        and (quantization.get("block_size_out"), quantization.get("block_size_in")) == _MISTRAL_FP8_BLOCK_SIZE
    ):
        raise ValueError("Native Mistral file-to-file expects dynamic block-FP8 E4M3 with 128x128 weight blocks.")

    logger.info(
        f"Loaded native Mistral checkpoint '{model_dir_path}' "
        f"(model_type={config['model_type']}, source quantization=fp8)"
    )
    config["quantization_config"] = {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "fmt": "e4m3",
        "weight_block_size": list(_MISTRAL_FP8_BLOCK_SIZE),
        "_quark_fp8_sibling_scale_suffix": MISTRAL_SCALE_SUFFIX,
    }
    return config


def export_mistral_config(save_path: str, quantization_config: dict[str, Any]) -> None:
    """Replace the source quantization metadata in the copied native config."""
    params_path = os.path.join(save_path, MISTRAL_PARAMS_FILE)
    with open(params_path) as params_file:
        params = json.load(params_file)
    params.pop("quantization", None)
    params["quantization_config"] = quantization_config
    with open(params_path, "w", encoding="utf-8") as params_file:
        json.dump(params, params_file, ensure_ascii=False, indent=2)
