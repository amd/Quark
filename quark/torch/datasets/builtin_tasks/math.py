#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Math word-problem tasks.

Tasks tagged ``"normalize_math"`` are the ones the QAD recipes wrap in
:py:class:`~quark.torch.datasets.transforms.NormalizeMath` (``--normalize_math_answers``).
"""

from __future__ import annotations

from collections.abc import Iterable

from .._types import Row
from ..sources import HFSource
from ..task import Task, register


@register
class GSM8K(Task):
    """GSM8K question plus answer.

    ``include_cot=True``: the full step-by-step solution ending in ``#### <answer>`` (GSM8K eval style).
    ``include_cot=False``: only ``The answer is <answer>.``
    """

    name = "gsm8k"
    display_name = "GSM8K"
    source = HFSource("openai/gsm8k", "main")
    tags = frozenset({"math"})

    def __init__(self, include_cot: bool = True) -> None:
        self.include_cot = include_cot

    def format(self, dataset: Iterable[Row]) -> list[str]:
        texts = []
        for ex in dataset:
            q = ex["question"]
            ans = ex["answer"]
            if self.include_cot:
                texts.append(f"Question: {q}\nAnswer: {ans}\n")
            else:
                final = ans.split("####")[-1].strip() if "####" in ans else ans
                texts.append(f"Question: {q}\nAnswer: The answer is {final}.\n")
        return texts


@register
class GSM8KShort(GSM8K):
    """GSM8K with the final answer only."""

    name = "gsm8k_short"
    display_name = "GSM8K (short)"

    def __init__(self) -> None:
        super().__init__(include_cot=False)


@register
class AQuARAT(Task):
    """AQuA-RAT algebra problems with options and rationale, first ``max_examples`` rows."""

    name = "aqua_rat"
    display_name = "AQuA-RAT"
    source = HFSource("deepmind/aqua_rat", "raw")
    tags = frozenset({"math"})

    def __init__(self, max_examples: int = 10000) -> None:
        self.max_examples = max_examples

    def format(self, dataset: Iterable[Row]) -> list[str]:
        texts = []
        for i, ex in enumerate(dataset):
            if i >= self.max_examples:
                break
            options = ex.get("options", [])
            rationale = ex.get("rationale", "")
            prompt = f"Question: {ex['question']}\n"
            if isinstance(options, list):
                for opt in options:
                    prompt += f"  {opt}\n"
            if rationale:
                prompt += f"Solution: {rationale}\n"
            prompt += f"Answer: {ex.get('correct', '')}\n"
            texts.append(prompt)
        return texts


@register
class SVAMP(Task):
    """SVAMP elementary math word problems with their equation."""

    name = "svamp"
    display_name = "SVAMP"
    source = HFSource("ChilleD/SVAMP")
    tags = frozenset({"math", "normalize_math"})

    def format(self, dataset: Iterable[Row]) -> list[str]:
        texts = []
        for ex in dataset:
            equation = ex.get("Equation", "")
            answer = ex.get("Answer", "")
            prompt = f"Question: {ex.get('Body', '')} {ex.get('Question', '')}\n"
            if equation:
                prompt += f"Solution: {equation} = {answer}\n"
            prompt += f"Answer: {answer}\n"
            texts.append(prompt)
        return texts


class _QuestionAnswerTask(Task):
    """Rows with one question field and one answer field, first ``max_examples`` rows."""

    question_field: str
    answer_field: str

    def __init__(self, max_examples: int = 20000) -> None:
        self.max_examples = max_examples

    def format(self, dataset: Iterable[Row]) -> list[str]:
        texts = []
        for i, ex in enumerate(dataset):
            if i >= self.max_examples:
                break
            texts.append(f"Question: {ex.get(self.question_field, '')}\nAnswer: {ex.get(self.answer_field, '')}\n")
        return texts


@register
class MetaMathQA(_QuestionAnswerTask):
    """MetaMathQA augmented math problems with step-by-step solutions."""

    name = "metamathqa"
    display_name = "MetaMathQA"
    source = HFSource("meta-math/MetaMathQA")
    tags = frozenset({"math", "normalize_math"})
    question_field = "query"
    answer_field = "response"


@register
class MathInstruct(_QuestionAnswerTask):
    """TIGER-Lab/MathInstruct chain-of-thought math problems."""

    name = "mathinstruct"
    display_name = "MathInstruct"
    source = HFSource("TIGER-Lab/MathInstruct")
    tags = frozenset({"math", "normalize_math"})
    question_field = "instruction"
    answer_field = "output"


@register
class OrcaMath(_QuestionAnswerTask):
    """Orca-Math word problems with detailed solutions."""

    name = "orcamath"
    display_name = "OrcaMath"
    source = HFSource("microsoft/orca-math-word-problems-200k")
    tags = frozenset({"math", "normalize_math"})
    question_field = "question"
    answer_field = "answer"
