#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""BoolQ and SuperGLUE tasks."""

from __future__ import annotations

from collections.abc import Iterable

from .._types import Row
from ..sources import HFSource
from ..task import Task, register


@register
class BoolQ(Task):
    """BoolQ yes/no reading comprehension, as a prompt and as running text."""

    name = "boolq"
    display_name = "BoolQ"
    source = HFSource("google/boolq")
    tags = frozenset({"reading", "yes_no"})

    def format(self, dataset: Iterable[Row]) -> list[str]:
        texts = []
        for ex in dataset:
            passage = ex["passage"]
            question = ex["question"]
            answer = "Yes" if ex["answer"] else "No"
            texts.append(f"Passage: {passage}\nQuestion: {question}\nAnswer: {answer}\n")
            texts.append(f"{passage}\n\n{question}? {answer}.")
        return texts


@register
class RTE(Task):
    """SuperGLUE RTE textual entailment."""

    name = "rte"
    display_name = "SuperGLUE-RTE"
    source = HFSource("aps/super_glue", "rte")
    tags = frozenset({"superglue", "nli"})

    def format(self, dataset: Iterable[Row]) -> list[str]:
        texts = []
        for ex in dataset:
            answer = "Yes" if ex["label"] == 0 else "No"  # 0=entailment, 1=not_entailment
            texts.append(
                f"Premise: {ex['premise']}\nHypothesis: {ex['hypothesis']}\n"
                f"Does the premise entail the hypothesis? {answer}\n"
            )
        return texts


@register
class CB(Task):
    """SuperGLUE CB (CommitmentBank) natural language inference."""

    name = "cb"
    display_name = "SuperGLUE-CB"
    source = HFSource("aps/super_glue", "cb")
    tags = frozenset({"superglue", "nli"})

    def format(self, dataset: Iterable[Row]) -> list[str]:
        label_names = {0: "entailment", 1: "contradiction", 2: "neutral"}
        return [
            f"Premise: {ex['premise']}\nHypothesis: {ex['hypothesis']}\n"
            f"Relation: {label_names.get(ex['label'], 'unknown')}\n"
            for ex in dataset
        ]


@register
class MultiRC(Task):
    """SuperGLUE MultiRC: is a candidate answer to a passage question correct."""

    name = "multirc"
    display_name = "SuperGLUE-MultiRC"
    source = HFSource("aps/super_glue", "multirc")
    tags = frozenset({"superglue", "reading"})

    def format(self, dataset: Iterable[Row]) -> list[str]:
        texts = []
        for ex in dataset:
            correct = "Yes" if ex["label"] == 1 else "No"  # 0=incorrect, 1=correct
            texts.append(
                f"Passage: {ex['paragraph']}\nQuestion: {ex['question']}\n"
                f"Candidate answer: {ex['answer']}\nIs this correct? {correct}\n"
            )
        return texts


@register
class ReCoRD(Task):
    """SuperGLUE ReCoRD cloze reading comprehension (query filled with the first answer)."""

    name = "record"
    display_name = "SuperGLUE-ReCoRD"
    source = HFSource("aps/super_glue", "record")
    tags = frozenset({"superglue", "reading"})

    def __init__(self, max_examples: int = 20000) -> None:
        self.max_examples = max_examples

    def format(self, dataset: Iterable[Row]) -> list[str]:
        texts = []
        for i, ex in enumerate(dataset):
            if i >= self.max_examples:
                break
            answers = ex["answers"]
            if answers:
                filled = ex["query"].replace("@placeholder", answers[0])
                texts.append(f"Passage: {ex['passage']}\nQuery: {filled}\n")
        return texts


@register
class WiC(Task):
    """SuperGLUE WiC: does a word have the same sense in two sentences."""

    name = "wic"
    display_name = "SuperGLUE-WiC"
    source = HFSource("aps/super_glue", "wic")
    tags = frozenset({"superglue"})

    def format(self, dataset: Iterable[Row]) -> list[str]:
        texts = []
        for ex in dataset:
            answer = "Yes" if ex["label"] == 1 else "No"  # 0=different sense, 1=same sense
            texts.append(
                f'Does "{ex["word"]}" have the same meaning in these sentences?\n'
                f"1. {ex['sentence1']}\n2. {ex['sentence2']}\nAnswer: {answer}\n"
            )
        return texts


@register
class SuperGLUECOPA(Task):
    """SuperGLUE COPA causal reasoning."""

    name = "copa_sg"
    display_name = "COPA (SuperGLUE)"
    source = HFSource("aps/super_glue", "copa")
    tags = frozenset({"superglue", "causal"})

    def format(self, dataset: Iterable[Row]) -> list[str]:
        texts = []
        for ex in dataset:
            choice1 = ex["choice1"]
            choice2 = ex["choice2"]
            correct = choice1 if ex["label"] == 0 else choice2
            q_word = "cause" if ex["question"] == "cause" else "effect"
            texts.append(
                f"Premise: {ex['premise']}\nWhat is the {q_word}?\n1. {choice1}\n2. {choice2}\nAnswer: {correct}\n"
            )
        return texts
