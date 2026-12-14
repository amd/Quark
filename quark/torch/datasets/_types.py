#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Type vocabulary shared by :py:mod:`quark.torch.datasets`."""

from __future__ import annotations

import random
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, TypeAlias, TypedDict

import torch

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase as Tokenizer

__all__ = ["Row", "Seed", "PackedSample", "Tokenizer"]

#: One raw example as it comes off the Hub or a JSONL file, e.g. ``{"question": ..., "answer": ...}``.
Row: TypeAlias = Mapping[str, Any]

#: Randomness control. ``None`` uses the process-global RNG (``random.shuffle`` / ``torch.randperm``), an ``int``
#: seeds a fresh RNG, and a ``random.Random`` is used as-is so several consumers can share one stream.
Seed: TypeAlias = int | random.Random | None


class PackedSample(TypedDict):
    """One training item; the only shape a Trainer sees."""

    input_ids: torch.Tensor  # LongTensor[seq_len]
    labels: torch.Tensor  # LongTensor[seq_len], a clone of input_ids
