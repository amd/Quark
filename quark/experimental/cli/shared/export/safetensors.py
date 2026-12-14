#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

"""Export a quantized LLM as Hugging Face safetensors in Quark's format."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def export_quantized_llm(model: Any, tokenizer: Any, output_dir: Path) -> None:
    """Real-quantized weights, packed for inference engines, plus the tokenizer. The tokenizer is
    saved first: the export then restores the checkpoint's own tokenizer files over it, which
    re-serializing can change (tokenizer class, chat template), and this copy remains where
    they cannot be restored."""
    import torch

    from quark.torch import export_safetensors

    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(str(output_dir))
    with torch.no_grad():
        export_safetensors(
            model=model,
            output_dir=str(output_dir),
            custom_mode="quark",
            weight_format="real_quantized",
            pack_method="reorder",
        )
