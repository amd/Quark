#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Built-in :py:class:`TaskTransform`\\ s. Each wraps a ``Task`` and is a ``Task``, so they nest::

PackedDataset.from_source(tokenizer, NormalizeMath(Cap(GSM8K(), n=5000, seed=0)), 1024)
"""

from __future__ import annotations

import random
import re

from ._types import Seed
from .task import Task, TaskTransform, make_rng

__all__ = ["Cap", "NormalizeMath", "FewShot", "cap_texts", "extract_final_number", "normalize_math_answer"]


class Cap(TaskTransform):
    """Keep a random subset of at most ``n`` texts (texts are returned unchanged, unshuffled, if there are ``<= n``).

    :param seed: See ``Seed``. Pass a shared ``random.Random`` to draw several caps
        from one stream.
    """

    def __init__(self, base: Task, n: int, seed: Seed = None) -> None:
        super().__init__(base)
        self.n = n
        self.seed = seed

    def transform(self, texts: list[str]) -> list[str]:
        return cap_texts(texts, self.n, make_rng(self.seed))


def cap_texts(texts: list[str], n: int, rng: random.Random) -> list[str]:
    """A random subset of at most ``n`` of ``texts``; ``texts`` itself, unshuffled, if there are ``<= n``."""
    if len(texts) <= n:
        return texts
    texts = list(texts)
    rng.shuffle(texts)
    return texts[:n]


def extract_final_number(text: str) -> str | None:
    """Extract the last numeric value from a math solution string.

    Returns the number as a string, or None if no number found.
    Handles integers, decimals, negatives, and common formats like $X or X%.
    """
    patterns = [
        r"####\s*(\-?\$?\d+(?:,\d{3})*(?:\.\d+)?)",
        r"[Tt]he answer is[:\s]*\$?(\-?\d+(?:,\d{3})*(?:\.\d+)?)",
        r"=\s*\$?(\-?\d+(?:,\d{3})*(?:\.\d+)?)\s*$",
    ]
    for pat in patterns:
        m = re.search(pat, text)
        if m:
            return m.group(1).replace(",", "").replace("$", "")
    nums = re.findall(r"\-?\d+(?:\.\d+)?", text)
    return nums[-1] if nums else None


def normalize_math_answer(text: str, max_reasoning_chars: int = 1500) -> str:
    """Make a math text end with GSM8K-style ``#### <number>``, truncating long reasoning.

    Texts that already contain ``####`` are only truncated (when longer than ``max_reasoning_chars + 500``).
    """
    if "####" in text:
        if len(text) > max_reasoning_chars + 500:
            parts = text.rsplit("####", 1)
            cot = parts[0][:max_reasoning_chars]
            text = cot.rstrip() + "\n#### " + parts[1].strip() + "\n"
        return text
    num = extract_final_number(text)
    if num:
        if len(text) > max_reasoning_chars:
            text = text[:max_reasoning_chars]
        text = text.rstrip() + f"\n#### {num}\n"
    return text


class NormalizeMath(TaskTransform):
    """Apply ``normalize_math_answer`` to every text."""

    def __init__(self, base: Task, max_reasoning_chars: int = 1500) -> None:
        super().__init__(base)
        self.max_reasoning_chars = max_reasoning_chars

    def transform(self, texts: list[str]) -> list[str]:
        return [normalize_math_answer(t, self.max_reasoning_chars) for t in texts]


class FewShot(TaskTransform):
    """Prefix every text with ``k`` other randomly drawn texts of the same task, separated by ``sep``."""

    def __init__(self, base: Task, k: int, seed: Seed = None, sep: str = "\n\n") -> None:
        super().__init__(base)
        self.k = k
        self.seed = seed
        self.sep = sep

    def transform(self, texts: list[str]) -> list[str]:
        if self.k <= 0 or len(texts) <= self.k:
            return texts
        rng = make_rng(self.seed)
        out = []
        for i, text in enumerate(texts):
            shots: list[str] = []
            while len(shots) < self.k:
                j = rng.randrange(len(texts))
                if j != i:
                    shots.append(texts[j])
            out.append(self.sep.join([*shots, text]))
        return out
