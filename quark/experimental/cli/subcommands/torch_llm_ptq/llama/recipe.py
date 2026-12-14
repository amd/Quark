#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

"""``quark-cli torch-llm-ptq llama``: post-training quantization of Llama-family checkpoints.

A template recipe (:py:mod:`~quark.experimental.cli.subcommands.torch_llm_ptq.template`): the
quantization config comes from Quark's ``llama`` LLM template, and the allowlist lists the scheme /
algorithm / KV-cache combinations validated on the reference models. A Llama checkpoint
has this recipe as its only path: the flat ``torch-llm-ptq`` command refuses it.

>>> len(recipe.support)
16
>>> recipe.support.check({"quant_scheme": "int4_wo_128", "algo": ["awq"], "kv_cache_dtype": None}).ok
True
"""

from __future__ import annotations

from typing import Literal

from quark.experimental.cli.core.support_matrix import SupportMatrix
from quark.experimental.cli.subcommands.torch_llm_ptq.template import (
    TemplateAlgorithms,
    TemplateParams,
    TemplateScheme,
    algo_field,
    kv_cache_field,
    scheme_field,
    template_recipe,
)

TEMPLATE = "llama"


class LlamaParams(TemplateParams):
    quant_scheme: TemplateScheme = scheme_field()
    algo: TemplateAlgorithms | None = algo_field()
    kv_cache_dtype: Literal["fp8"] | None = kv_cache_field()


recipe = template_recipe(
    TEMPLATE,
    LlamaParams,
    SupportMatrix.product(quant_scheme=["fp8"], algo=[None], kv_cache_dtype=[None, "fp8"])
    | SupportMatrix.product(quant_scheme=["ptpc_fp8", "int8", "mxfp4"], algo=[None], kv_cache_dtype=[None])
    | SupportMatrix.product(
        quant_scheme=["int4_wo_32", "int4_wo_64", "int4_wo_128"], algo=[None, ["awq"], ["gptq"]], kv_cache_dtype=[None]
    )
    | SupportMatrix.product(quant_scheme=["uint4_wo_32", "uint4_wo_128"], algo=[["awq"]], kv_cache_dtype=[None]),
    examples=(
        "quark-cli torch-llm-ptq llama --model-dir meta-llama/Llama-3.2-1B --output-dir llama-fp8 "
        "--quant-scheme fp8 --kv-cache-dtype fp8",
        "quark-cli torch-llm-ptq llama --model-dir meta-llama/Llama-3.2-1B --output-dir llama-w4 "
        "--quant-scheme int4_wo_128 --algo awq --dataset pileval_for_awq_benchmark --num-calib-data 128",
    ),
    # Tiny-LLM (hidden size 192) runs the group-32/64 rows; TinyLlama-1.1B (2048) the group-128 rows.
    validated_on=("arnir0/Tiny-LLM", "TinyLlama/TinyLlama-1.1B-Chat-v1.0"),
)
