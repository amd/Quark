#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

"""Parameters every ``torch-llm-ptq`` recipe takes.

:py:class:`TorchLLMParams` is the family's ``Params`` base: each recipe extends it with its own
choices (scheme, algorithm, ...). It carries every option of the previous ``torch-llm-ptq`` command
a recipe must keep, so a model loses nothing when its recipe replaces that command.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import AfterValidator, Field

from quark.experimental.cli.core.params import Params
from quark.experimental.cli.core.validation import OutputDir, PositiveInt


def _pattern_and_scheme(value: str) -> str:
    """``PATTERN=SCHEME``, both non-empty.

    >>> _pattern_and_scheme("*down_proj=fp8")
    '*down_proj=fp8'
    >>> _pattern_and_scheme("lm_head")
    Traceback (most recent call last):
    ...
    ValueError: 'lm_head' is not PATTERN=SCHEME, e.g. lm_head=int4_wo_32
    """
    pattern, _, scheme = value.rpartition("=")
    if not pattern or not scheme:
        raise ValueError(f"{value!r} is not PATTERN=SCHEME, e.g. lm_head=int4_wo_32")
    return value


LayerScheme = Annotated[str, AfterValidator(_pattern_and_scheme)]
"""One per-layer override, ``PATTERN=SCHEME`` (``lm_head=int4_wo_32``, ``*down_proj=fp8``)."""


def layer_config(overrides: list[str] | None) -> dict[str, str]:
    """``--layer-quant-scheme`` values as the ``layer_config`` of ``LLMTemplate.get_config``.

    >>> layer_config(["lm_head=int4_wo_32", "*down_proj=fp8"])
    {'lm_head': 'int4_wo_32', '*down_proj': 'fp8'}
    >>> layer_config(None)
    {}
    """
    return dict(item.rsplit("=", 1) for item in overrides or ())  # type: ignore[misc]


class TorchLLMParams(Params):
    """What every ``torch-llm-ptq`` recipe needs: the checkpoint, where the result goes, the device,
    calibration data and evaluation, per-layer schemes and multi-device placement.

    >>> TorchLLMParams(model_dir="meta-llama/Llama-3.2-1B", output_dir="out").num_calib_data
    512
    """

    model_dir: str = Field(description="Hugging Face model id or local checkpoint directory")
    output_dir: OutputDir = Field(description="where the quantized model is exported (safetensors)")
    device: Literal["auto", "cuda", "cpu"] = Field(
        default="auto", description="device the model is calibrated on; auto: cuda (also ROCm) if available, else cpu"
    )
    trust_remote_code: bool = Field(
        default=False, description="run code that ships with the model (only if you trust it)"
    )
    dataset: Literal[
        "pileval",
        "wikitext",
        "cnn_dailymail",
        "pileval_for_awq_benchmark",
        "wikitext_for_gptq_benchmark",
        "HuggingFaceH4/ultrachat_200k",
    ] = Field(default="pileval", description="calibration dataset")
    num_calib_data: PositiveInt = Field(default=512, description="number of calibration samples")
    seq_len: PositiveInt = Field(default=512, description="calibration sequence length")
    batch_size: PositiveInt = Field(default=1, description="calibration batch size")
    evaluate: bool = Field(default=True, description="report WikiText-2 perplexity of the quantized model")

    layer_quant_scheme: list[LayerScheme] | None = Field(
        default=None,
        min_length=1,
        description="PATTERN=SCHEME: quantize the layers matching PATTERN with SCHEME instead of the recipe's "
        "scheme; repeat for more patterns (lm_head=int4_wo_32 '*down_proj=fp8'). Not covered by the allowlist",
    )
    multi_device: bool = Field(
        default=False,
        description="spread a model larger than the GPU's memory over every GPU and the CPU (slow; no algorithm)",
    )
