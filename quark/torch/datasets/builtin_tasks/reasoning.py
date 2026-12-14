#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Long-form reasoning traces: OpenThoughts and local teacher-generated JSONL traces.

The JSONL traces must be generated beforehand with
``examples/torch/language_modeling/llm_qad/generate_reasoning_traces.py`` and live under ``$QUARK_ROOT``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from .._types import Row
from ..sources import HFSource, JsonlSource
from ..task import Task, register

_BOXED = re.compile(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")


def normalize_reasoning_answer(text: str, max_chars: int = 12000) -> str:
    """Rewrite the last ``\\boxed{...}`` answer as a trailing ``#### <answer>`` and truncate the reasoning."""
    matches = list(_BOXED.finditer(text))
    if matches:
        answer_content = matches[-1].group(1).strip()
        cot = text[: matches[-1].start()].rstrip()
        if len(cot) > max_chars:
            cot = cot[:max_chars]
        return f"{cot}\n#### {answer_content}"
    if len(text) > max_chars:
        text = text[:max_chars]
    return text


@register
class OpenThoughts(Task):
    """OpenThoughts-114k (math, science, code, puzzles), ``\\boxed{}`` answers rewritten to ``####``."""

    name = "openthoughts"
    display_name = "OpenThoughts-114k"
    source = HFSource("open-thoughts/OpenThoughts-114k")
    tags = frozenset({"reasoning", "normalize_math"})

    def __init__(self, max_examples: int = 30000) -> None:
        self.max_examples = max_examples

    def format(self, dataset: Iterable[Row]) -> list[str]:
        texts = []
        for i, ex in enumerate(dataset):
            if i >= self.max_examples:
                break
            convs = ex.get("conversations", [])
            if len(convs) < 2:
                continue
            user_msg = convs[0].get("value", "").strip()
            assistant_msg = convs[1].get("value", "").strip()
            if not user_msg or not assistant_msg:
                continue
            texts.append(f"Question: {user_msg}\nAnswer: {normalize_reasoning_answer(assistant_msg)}\n")
        return texts


class _ChatTraceTask(Task):
    """A ``$QUARK_ROOT`` JSONL file of ``{"messages": [{"role": "user", ...}, {"role": "assistant", ...}]}`` rows.

    Reads the first ``max_examples`` lines; rows missing a user or assistant message are dropped.
    """

    filename: str
    #: Rewrite ``\\boxed{}`` answers to ``####`` (see ``normalize_reasoning_answer``).
    boxed_to_hashes: bool = False

    def __init__(self, max_examples: int = 10000) -> None:
        self.max_examples = max_examples
        self.source = JsonlSource(self.filename, max_lines=max_examples, under_quark_root=True)

    def format(self, dataset: Iterable[Row]) -> list[str]:
        texts = []
        for ex in dataset:
            user_msg = ""
            assistant_msg = ""
            for m in ex.get("messages", []):
                if m.get("role") == "user":
                    user_msg = m.get("content", "").strip()
                elif m.get("role") == "assistant":
                    assistant_msg = m.get("content", "").strip()
            if user_msg and assistant_msg:
                if self.boxed_to_hashes:
                    assistant_msg = normalize_reasoning_answer(assistant_msg)
                texts.append(f"Question: {user_msg}\nAnswer: {assistant_msg}\n")
        return texts


@register
class QwQReasoningTraces(_ChatTraceTask):
    """QwQ-32B generated reasoning traces."""

    name = "reasoning_jsonl"
    display_name = "QwQ-32B Reasoning (local JSONL)"
    tags = frozenset({"reasoning", "local", "normalize_math"})
    filename = "qwq32b_reasoning_generated.jsonl"
    boxed_to_hashes = True


@register
class GPTOssTraces(_ChatTraceTask):
    """GPT-OSS BF16 teacher traces (5-shot prompted, already in ``####`` style)."""

    name = "gptoss_bf16_traces"
    display_name = "GPToss BF16 Reasoning Traces"
    tags = frozenset({"reasoning", "local", "normalize_math"})
    filename = "gptoss_bf16_reasoning_traces.jsonl"


@register
class Phi4Traces(_ChatTraceTask):
    """Phi-4 BF16 teacher traces (5-shot prompted, already in ``####`` style)."""

    name = "phi4_bf16_traces"
    display_name = "Phi-4 BF16 Reasoning Traces"
    tags = frozenset({"reasoning", "local", "normalize_math"})
    filename = "phi4_bf16_reasoning_traces.jsonl"
