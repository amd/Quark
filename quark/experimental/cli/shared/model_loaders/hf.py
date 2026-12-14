#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

"""Hugging Face LLM checkpoints: read the model type cheaply, then load model and tokenizer for PTQ."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class LoadedLLM:
    model: Any
    tokenizer: Any
    model_type: str
    device: str
    """Where calibration batches go: the model's own device once accelerate has placed it."""


def config_model_type(model_dir: str) -> str | None:
    """``model_type`` from the checkpoint's ``config.json`` alone: no transformers and no code from
    the checkpoint, so quark-cli can check it before it builds the recipe's venv. A Hub id's
    ``config.json`` is fetched (a few KB, into the Hugging Face cache). ``None`` when it cannot be
    read (offline, gated, private); the recipe checks again when it loads the model."""
    path = Path(model_dir) / "config.json"
    if not Path(model_dir).exists():
        try:
            from huggingface_hub import hf_hub_download

            path = Path(hf_hub_download(model_dir, "config.json"))
        except Exception:  # noqa: BLE001 - whatever stops the lookup, run() checks again
            return None
    try:
        model_type = json.loads(path.read_text(encoding="utf-8")).get("model_type")
    except (OSError, ValueError, AttributeError):
        return None
    return str(model_type) if model_type else None


def read_model_type(model_dir: str, trust_remote_code: bool) -> str:
    """The checkpoint's ``model_type`` from its config only, without loading any weights."""
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(model_dir, trust_remote_code=trust_remote_code)
    return str(getattr(config, "model_type", None) or config.architectures[0])


def resolve_device(device: str) -> str:
    """``auto`` is ``cuda`` (PyTorch's name for ROCm GPUs too) when the environment's torch sees a GPU, else ``cpu``."""
    if device != "auto":
        return device
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def load_llm(
    model_dir: str,
    device: str,
    trust_remote_code: bool,
    seq_len: int,
    multi_device: bool = False,
    *,
    quant_config: Any = None,
) -> LoadedLLM:
    """Load the model as Quark's LLM examples do, prepared for quantization, and its tokenizer.
    With ``multi_device`` accelerate spreads a model too large for one GPU over every GPU and the CPU.
    ``quant_config`` keeps the MoE experts packed when its GPTQ-family configurations target them."""
    from quark.torch.utils.llm import get_model, get_tokenizer, preprocess_for_quantization

    # On the requested device unless multi_device asks accelerate to place it (device_map="auto").
    model, _ = get_model(model_dir, "auto", device, False, multi_device, trust_remote_code=trust_remote_code)
    preprocess_for_quantization(model, quant_config=quant_config)
    model_type = model.config.model_type if hasattr(model.config, "model_type") else model.config.architectures[0]
    tokenizer = get_tokenizer(
        model_dir, max_seq_len=seq_len, model_type=model_type, trust_remote_code=trust_remote_code
    )
    return LoadedLLM(model, tokenizer, model_type, str(getattr(model, "device", device)))
