#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

"""``quark-cli torch-llm-ptq llama``: post-training quantization of Llama-family checkpoints.

A template recipe (:py:mod:`~quark.experimental.cli.subcommands.torch_llm_ptq.template`): the
quantization config comes from Quark's ``llama`` LLM template. A Llama checkpoint has this recipe as its
only path: the flat ``torch-llm-ptq`` command refuses it, so the allowlist holds every combination the
flat command ran: each row runs and gives the flat command's perplexity on ``JackFram/llama-68m``
(``tools/dev/validate_cli_recipe.py``), and one row of each family was measured on
``unsloth/Llama-3.2-1B``. A combination the flat command could not run either is left out, with why.

>>> len(recipe.support)
265
>>> recipe.support.check({"quant_scheme": "int4_wo_128", "algo": ["rotation", "gptq"], "kv_cache_dtype": None}).ok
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


# The schemes a Llama checkpoint quantizes and exports with. Left out, as they fail with the previous
# command too: bf16 and bfp16 (no quantization range), amdfp4_global16/32 (an FP8 dequantization takes
# float32), and the gguf_* schemes, whose weights cannot be exported as safetensors (the GGUF flow).
SCHEMES = [
    *("int4_wo_32", "int4_wo_64", "int4_wo_128", "int4_wo_per_channel", "int4_wa_64"),
    *("uint4_wo_32", "uint4_wo_64", "uint4_wo_128", "uint4_wo_per_channel"),
    *("int8", "fp8", "ptpc_fp8", "mxfp4", "mxfp4_weight_only", "mxfp6_e3m2", "mxfp6_e2m3"),
    *("mxfp8_e4m3", "mxfp8_e5m2", "mxfp4_mxfp6_e2m3", "mxfp4_fp8", "amdfp4", "amdfp4_g32", "int4_fp8"),
    *("mx6", "mx9", "nvfp4", "fp4_block16_scale_e4m3"),
]
WEIGHT_ONLY = [s for s in SCHEMES if "_wo" in s or s == "mxfp4_weight_only"]
ACTIVATION = [s for s in SCHEMES if s not in WEIGHT_ONLY]  # SmoothQuant moves scale into the activations
# The GPTQ family (GPTQ, GPTAQ, Qronos) fails on these: no observer to update (mx6, mx9, the sequential
# FP4/FP8 schemes) or an MXFP6 assertion. AWQ and AutoSmoothQuant fail on the sequential schemes only.
NO_GPTQ = ["mx6", "mx9", "mxfp6_e3m2", "mxfp6_e2m3", "nvfp4", "fp4_block16_scale_e4m3", "int4_fp8"]
SEQUENTIAL = ["nvfp4", "fp4_block16_scale_e4m3", "int4_fp8"]
FP4 = ["mxfp4", "mxfp4_weight_only", "amdfp4", "amdfp4_g32", "nvfp4", "fp4_block16_scale_e4m3"]


def _but(schemes: list[str], left_out: list[str]) -> list[str]:
    return [s for s in schemes if s not in left_out]


def _rows(schemes: list[str], *algos: list[str]) -> SupportMatrix:
    return SupportMatrix.product(quant_scheme=schemes, algo=list(algos), kv_cache_dtype=[None])


# autoround fails on every scheme (no configuration for llama), as with the previous command.
recipe = template_recipe(
    TEMPLATE,
    LlamaParams,
    SupportMatrix.product(quant_scheme=SCHEMES, algo=[None], kv_cache_dtype=[None, "fp8"])
    | _rows(_but(SCHEMES, SEQUENTIAL), ["awq"])
    | _rows(_but(SCHEMES, NO_GPTQ), ["gptq"], ["gptaq"], ["qronos"], ["rotation", "gptq"])
    | _rows(SCHEMES, ["rotation"])
    | _rows(ACTIVATION, ["smoothquant"])
    # MXFP4 with AutoSmoothQuant needs a float16 or bfloat16 checkpoint: its kernel refuses float32.
    | _rows(_but(ACTIVATION, SEQUENTIAL), ["autosmoothquant"], ["awq", "smoothquant"])
    | _rows(_but(ACTIVATION, NO_GPTQ), ["smoothquant", "gptq"], ["rotation", "autosmoothquant", "gptq"])
    | _rows(FP4, ["local_hessian"])
    # local_hessian then gptq: Quark refuses it for NVFP4 scales
    | _rows(_but(FP4, ["nvfp4", "fp4_block16_scale_e4m3"]), ["local_hessian", "gptq"]),
    examples=(
        "quark-cli torch-llm-ptq llama --model-dir meta-llama/Llama-3.2-1B --output-dir llama-fp8 "
        "--quant-scheme fp8 --kv-cache-dtype fp8",
        "quark-cli torch-llm-ptq llama --model-dir meta-llama/Llama-3.2-1B --output-dir llama-w4 "
        "--quant-scheme int4_wo_128 --algo awq --dataset pileval_for_awq_benchmark --num-calib-data 128",
        "quark-cli torch-llm-ptq llama --model-dir meta-llama/Llama-3.2-1B --output-dir llama-mxfp4 "
        "--quant-scheme mxfp4 --algo rotation gptq",
    ),
    # Every row against the previous command on llama-68m; a sample of each family on Llama-3.2-1B.
    validated_on=("JackFram/llama-68m", "unsloth/Llama-3.2-1B"),
)
