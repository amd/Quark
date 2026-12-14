#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

"""Quantization configs for LLMs from Quark's ``LLMTemplate`` registry: a recipe pins the template,
the user picks the scheme, so no recipe branches on model family or scheme."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


def build_llm_config(
    template: Any,
    scheme: str,
    algorithm: Sequence[str] | None = None,
    kv_cache_dtype: str | None = None,
    exclude_layers: Sequence[str] | None = None,
    layer_config: Mapping[str, str] | None = None,
) -> Any:
    """The ``QConfig`` that ``LLMTemplate.get(template)`` builds for these choices; ``template`` is a model
    type or an ``LLMTemplate`` (one from :py:func:`load_template_file`). ``algorithm``
    lists the algorithms in the order they run; ``layer_config`` maps a layer pattern to the
    scheme those layers use instead of ``scheme``."""
    from quark.torch import LLMTemplate

    llm_template = LLMTemplate.get(template) if isinstance(template, str) else template
    return llm_template.get_config(
        scheme=scheme,
        algorithm=list(algorithm) if algorithm else None,
        kv_cache_scheme=kv_cache_dtype,
        layer_config=dict(layer_config or {}),
        exclude_layers=list(exclude_layers) if exclude_layers is not None else None,
    )


def load_template_file(model_type: str, path: Path) -> Any:
    """The LLM template a JSON file defines (``quark-cli register-template``'s format), for ``model_type``
    only. It is not registered: it configures the run that asked for it and no other, even in the same
    process. A file that cannot be read or does not define ``model_type``'s template is a ValidationError."""
    from quark.experimental.cli.core.errors import ValidationError
    from quark.experimental.cli.register_template import parse_template_from_json_file

    try:
        template = parse_template_from_json_file(path)
    except (OSError, ValueError, TypeError) as error:
        raise ValidationError(f"--template-file {path}: {error}") from error
    if template.model_type != model_type:
        raise ValidationError(
            f"--template-file defines model_type '{template.model_type}', not '{model_type}': set its 'model_type' key"
        )
    return template


def needs_calibration_data(config: Any) -> bool:
    """Whether ``ModelQuantizer`` reads calibration batches for ``config``: an algorithm (AWQ, GPTQ),
    a quantized KV cache and static activation scales do; weight-only and dynamic schemes are
    calibrated from the weights alone, so their runs need no dataset."""
    from quark.torch.quantization.config.config_verification import ConfigVerifier

    if config.algo_config or config.kv_cache_quant_config:
        return True
    verifier = ConfigVerifier(config)
    # ModelQuantizer reads the batches unless activations are dynamic or not quantized; is_all_dynamic
    # alone is not enough: mx6, mx9 and bfp16 are "all dynamic" with activations that are not, and
    # quantize_model then iterates the missing data loader.
    return not (verifier.is_weight_only or (verifier.is_act_dynamic and not verifier.is_act_contain_scale_per_tensor))
