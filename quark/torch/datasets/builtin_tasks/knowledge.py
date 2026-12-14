#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Knowledge QA and general-text tasks."""

from __future__ import annotations

from collections.abc import Iterable

from .._types import Row
from ..sources import HFSource
from ..task import Task, register


@register
class SciQ(Task):
    """SciQ science QA: with its support passage (when present) and without."""

    name = "sciq"
    display_name = "SciQ"
    source = HFSource("allenai/sciq")
    tags = frozenset({"science", "knowledge"})

    def format(self, dataset: Iterable[Row]) -> list[str]:
        texts = []
        for ex in dataset:
            q = ex["question"]
            correct = ex["correct_answer"]
            support = ex.get("support", "")
            if support:
                texts.append(f"Context: {support}\nQuestion: {q}\nAnswer: {correct}\n")
            texts.append(f"Question: {q}\nAnswer: {correct}\n")
        return texts


@register
class TriviaQA(Task):
    """TriviaQA (no context) factual QA, first ``max_examples`` rows."""

    name = "triviaqa"
    display_name = "TriviaQA"
    source = HFSource("trivia_qa", "rc.nocontext")
    tags = frozenset({"knowledge"})

    def __init__(self, max_examples: int = 20000) -> None:
        self.max_examples = max_examples

    def format(self, dataset: Iterable[Row]) -> list[str]:
        texts = []
        for i, ex in enumerate(dataset):
            if i >= self.max_examples:
                break
            q = ex.get("question", "")
            answer = ex.get("answer", {})
            aliases = answer.get("aliases", [])
            value = answer.get("value", aliases[0] if aliases else "")
            if q and value:
                texts.append(f"Question: {q}\nAnswer: {value}\n")
        return texts


@register
class SlimPajamaTask(Task):
    """SlimPajama documents longer than 100 chars, as task data (see ``corpora.SlimPajama`` for the LM stream)."""

    name = "slimpajama"
    display_name = "SlimPajama"
    source = HFSource("DKYoon/SlimPajama-6B")
    tags = frozenset({"general_text"})

    def __init__(self, max_examples: int = 80000) -> None:
        self.max_examples = max_examples

    def format(self, dataset: Iterable[Row]) -> list[str]:
        texts = []
        for i, ex in enumerate(dataset):
            if i >= self.max_examples:
                break
            text = ex.get("text", "").strip()
            if text and len(text) > 100:
                texts.append(text)
        return texts
