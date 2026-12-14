#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import json

import pytest
import torch

from quark.experimental.torch.quant_perf.runtime.backends import resolve_kv_cache_dtype


def _kv_cache_quant_config(output_dtype: str | None) -> dict:
    entry = {
        "weight": {"dtype": "fp8_e4m3"},
        "input_tensors": {"dtype": "fp8_e4m3"},
        "output_tensors": None if output_dtype is None else {"dtype": output_dtype},
    }
    return {"*k_proj": entry, "*v_proj": dict(entry)}


def _quant_config(output_dtype: str | None) -> dict:
    return {"quant_method": "quark", "kv_cache_quant_config": _kv_cache_quant_config(output_dtype)}


@pytest.mark.parametrize(
    ("config", "hip", "requested", "expected"),
    [
        ({"model_type": "gemma4", "quantization_config": _quant_config("fp8_e4m3")}, "7.2", None, "fp8"),
        ({"model_type": "gemma4", "quantization_config": _quant_config("fp8_e4m3")}, "7.2", "auto", "auto"),
        (
            {"model_type": "gemma4", "text_config": {"quantization_config": _quant_config("fp8_e4m3")}},
            "7.2",
            None,
            "fp8",
        ),
        ({"model_type": "gemma4"}, "7.2", None, "auto"),
        ({"model_type": "gemma4", "quantization_config": {"quant_method": "quark"}}, "7.2", None, "auto"),
        ({"model_type": "gemma4", "quantization_config": _quant_config(None)}, "7.2", None, "auto"),
        ({"model_type": "gemma4", "quantization_config": _quant_config("fp8_e5m2")}, "7.2", None, "auto"),
        ({"model_type": "gemma4", "quantization_config": _quant_config("fp8_e4m3")}, "7.2", "bfloat16", "bfloat16"),
        ({"model_type": "gemma4", "quantization_config": _quant_config("fp8_e4m3")}, "7.2", "fp8_e5m2", "fp8_e5m2"),
        ({"model_type": "deepseek_v4", "quantization_config": _quant_config("fp8_e4m3")}, "7.2", None, "fp8_ds_mla"),
    ],
)
def test_resolve_kv_cache_dtype_follows_checkpoint_fp8_kv_recipe(
    tmp_path, monkeypatch, config, hip, requested, expected
):
    monkeypatch.setattr(torch.version, "hip", hip)
    (tmp_path / "config.json").write_text(json.dumps(config))

    assert resolve_kv_cache_dtype(str(tmp_path), requested) == expected
