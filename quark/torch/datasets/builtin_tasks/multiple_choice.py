#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Multiple-choice, commonsense and completion tasks."""

from __future__ import annotations

from collections.abc import Iterable

from .._types import Row
from ..sources import HFSource
from ..task import Task, register


def _format_lettered_choices(question: str, choices: Row, answer_key: str, label_map: dict[str, int]) -> str:
    answer_idx = label_map.get(answer_key, 0)
    prompt = f"Question: {question}\n"
    for label, text in zip(choices["label"], choices["text"], strict=False):
        prompt += f"{label}. {text}\n"
    if answer_idx < len(choices["text"]):
        prompt += f"Answer: {choices['label'][answer_idx]}. {choices['text'][answer_idx]}\n"
    return prompt


@register
class ARC(Task):
    """ARC-Challenge training questions as lettered multiple choice."""

    name = "arc"
    display_name = "ARC-Challenge"
    source = HFSource("allenai/ai2_arc", "ARC-Challenge")
    tags = frozenset({"multiple_choice", "science"})

    def format(self, dataset: Iterable[Row]) -> list[str]:
        label_map = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4, "1": 0, "2": 1, "3": 2, "4": 3, "5": 4}
        return [_format_lettered_choices(ex["question"], ex["choices"], ex["answerKey"], label_map) for ex in dataset]


@register
class HellaSwag(Task):
    """HellaSwag: the correct completion as plain text, plus a numbered-completions prompt."""

    name = "hellaswag"
    display_name = "HellaSwag"
    source = HFSource("Rowan/hellaswag")
    tags = frozenset({"commonsense", "completion"})

    def format(self, dataset: Iterable[Row]) -> list[str]:
        texts = []
        for ex in dataset:
            ctx = ex["ctx"]
            label = int(ex["label"]) if ex["label"] != "" else 0
            endings = ex["endings"]
            if label < len(endings):
                texts.append(f"{ctx} {endings[label]}")
            prompt_all = f"Context: {ctx}\nPossible completions:\n"
            for i, ending in enumerate(endings):
                prompt_all += f"  {i + 1}. {ending}\n"
            if label < len(endings):
                prompt_all += f"Best completion: {label + 1}. {endings[label]}\n"
            texts.append(prompt_all)
        return texts


@register
class WinoGrande(Task):
    """WinoGrande: the filled-in sentence, plus an options prompt."""

    name = "winogrande"
    display_name = "WinoGrande"
    source = HFSource("allenai/winogrande", "winogrande_xl")
    tags = frozenset({"commonsense"})

    def format(self, dataset: Iterable[Row]) -> list[str]:
        texts = []
        for ex in dataset:
            sentence = ex["sentence"]
            opt1 = ex["option1"]
            opt2 = ex["option2"]
            correct = opt1 if ex["answer"] == "1" else opt2
            texts.append(sentence.replace("_", correct))
            texts.append(f"Sentence: {sentence}\nOption 1: {opt1}\nOption 2: {opt2}\nCorrect: {correct}\n")
        return texts


@register
class OpenBookQA(Task):
    """OpenBookQA science questions as lettered multiple choice."""

    name = "openbookqa"
    display_name = "OpenBookQA"
    source = HFSource("allenai/openbookqa", "main")
    tags = frozenset({"multiple_choice", "science"})

    def format(self, dataset: Iterable[Row]) -> list[str]:
        label_map = {"A": 0, "B": 1, "C": 2, "D": 3, "1": 0, "2": 1, "3": 2, "4": 3}
        return [
            _format_lettered_choices(ex["question_stem"], ex["choices"], ex["answerKey"], label_map) for ex in dataset
        ]


@register
class CommonsenseQA(Task):
    """CommonsenseQA as lettered multiple choice."""

    name = "commonsenseqa"
    display_name = "CommonsenseQA"
    source = HFSource("tau/commonsense_qa")
    tags = frozenset({"multiple_choice", "commonsense"})

    def format(self, dataset: Iterable[Row]) -> list[str]:
        label_map = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}
        return [_format_lettered_choices(ex["question"], ex["choices"], ex["answerKey"], label_map) for ex in dataset]


@register
class PIQA(Task):
    """PIQA physical-intuition goal/solution prompts, plus the goal with its correct solution."""

    name = "piqa"
    display_name = "PIQA"
    source = HFSource("lighteval/piqa")
    tags = frozenset({"commonsense"})

    def format(self, dataset: Iterable[Row]) -> list[str]:
        texts = []
        for ex in dataset:
            goal = ex["goal"]
            sol1 = ex["sol1"]
            sol2 = ex["sol2"]
            correct = sol1 if ex["label"] == 0 else sol2
            texts.append(f"Goal: {goal}\nSolution 1: {sol1}\nSolution 2: {sol2}\nBest solution: {correct}\n")
            texts.append(f"{goal} {correct}")
        return texts


@register
class SocialIQA(Task):
    """Social IQA social-reasoning questions with three answers."""

    name = "siqa"
    display_name = "Social IQA"
    source = HFSource("lighteval/siqa")
    tags = frozenset({"multiple_choice", "commonsense"})

    def format(self, dataset: Iterable[Row]) -> list[str]:
        texts = []
        for ex in dataset:
            a1, a2, a3 = ex["answerA"], ex["answerB"], ex["answerC"]
            label = int(ex["label"]) - 1  # 1-indexed -> 0-indexed
            answers = [a1, a2, a3]
            correct = answers[label] if 0 <= label < 3 else a1
            texts.append(
                f"Context: {ex['context']}\nQuestion: {ex['question']}\nA. {a1}\nB. {a2}\nC. {a3}\nAnswer: {correct}\n"
            )
        return texts


@register
class RACE(Task):
    """RACE reading comprehension (passage truncated to 500 chars), first ``max_examples`` rows."""

    name = "race"
    display_name = "RACE"
    source = HFSource("ehovy/race", "all")
    tags = frozenset({"multiple_choice", "reading"})

    def __init__(self, max_examples: int = 30000) -> None:
        self.max_examples = max_examples

    def format(self, dataset: Iterable[Row]) -> list[str]:
        texts = []
        label_map = {"A": 0, "B": 1, "C": 2, "D": 3}
        for i, ex in enumerate(dataset):
            if i >= self.max_examples:
                break
            options = ex["options"]
            answer_idx = label_map.get(ex["answer"], 0)
            prompt = f"Passage: {ex['article'][:500]}\n\nQuestion: {ex['question']}\n"
            for j, opt in enumerate(options):
                prompt += f"{'ABCD'[j]}. {opt}\n"
            if answer_idx < len(options):
                prompt += f"Answer: {'ABCD'[answer_idx]}. {options[answer_idx]}\n"
            texts.append(prompt)
        return texts


@register
class SWAG(Task):
    """SWAG sentence completion: the completed sentence, plus a numbered-completions prompt."""

    name = "swag"
    display_name = "SWAG"
    source = HFSource("allenai/swag", "regular")
    tags = frozenset({"commonsense", "completion"})

    def format(self, dataset: Iterable[Row]) -> list[str]:
        texts = []
        for ex in dataset:
            sent1 = ex["sent1"]
            sent2_prefix = ex["sent2"]
            endings = [ex["ending0"], ex["ending1"], ex["ending2"], ex["ending3"]]
            label = ex["label"]
            correct_ending = endings[label] if 0 <= label < 4 else endings[0]
            texts.append(f"{sent1} {sent2_prefix}{correct_ending}")
            prompt = f"Context: {sent1} {sent2_prefix}\nPossible completions:\n"
            for i, e in enumerate(endings):
                prompt += f"  {i + 1}. {e}\n"
            prompt += f"Best completion: {label + 1}. {correct_ending}\n"
            texts.append(prompt)
        return texts


@register
class QASC(Task):
    """QASC science questions with their two supporting facts, as lettered multiple choice."""

    name = "qasc"
    display_name = "QASC"
    source = HFSource("allenai/qasc")
    tags = frozenset({"multiple_choice", "science"})

    def format(self, dataset: Iterable[Row]) -> list[str]:
        texts = []
        label_map = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4, "F": 5, "G": 6, "H": 7}
        for ex in dataset:
            choices = ex["choices"]
            fact1 = ex.get("fact1", "")
            fact2 = ex.get("fact2", "")
            answer_idx = label_map.get(ex["answerKey"], 0)
            choice_labels = choices["label"] if isinstance(choices, dict) else []
            choice_texts = choices["text"] if isinstance(choices, dict) else []
            prompt = ""
            if fact1 and fact2:
                prompt += f"Fact 1: {fact1}\nFact 2: {fact2}\n"
            prompt += f"Question: {ex['question']}\n"
            for lbl, txt in zip(choice_labels, choice_texts, strict=False):
                prompt += f"{lbl}. {txt}\n"
            if answer_idx < len(choice_texts):
                prompt += f"Answer: {choice_labels[answer_idx]}. {choice_texts[answer_idx]}\n"
            texts.append(prompt)
        return texts


@register
class COPA(Task):
    """Balanced COPA causal reasoning: a question prompt, plus the premise with its answer."""

    name = "copa"
    display_name = "COPA (balanced)"
    source = HFSource("pkavumba/balanced-copa")
    tags = frozenset({"causal", "commonsense"})

    def format(self, dataset: Iterable[Row]) -> list[str]:
        texts = []
        for ex in dataset:
            premise = ex["premise"]
            choice1 = ex["choice1"]
            choice2 = ex["choice2"]
            correct = choice1 if ex["label"] == 0 else choice2
            q_word = "cause" if ex["question"] == "cause" else "effect"
            texts.append(f"Premise: {premise}\nWhat is the {q_word}?\n1. {choice1}\n2. {choice2}\nAnswer: {correct}\n")
            texts.append(f"{premise} The {q_word} is: {correct}")
        return texts


@register
class MMLU(Task):
    """MMLU auxiliary-train questions as lettered multiple choice with their subject."""

    name = "mmlu"
    display_name = "MMLU"
    source = HFSource("cais/mmlu", "all", split="auxiliary_train")
    tags = frozenset({"multiple_choice", "knowledge"})

    def format(self, dataset: Iterable[Row]) -> list[str]:
        texts = []
        label_map = {0: "A", 1: "B", 2: "C", 3: "D"}
        for ex in dataset:
            choices = ex["choices"]
            answer_idx = int(ex["answer"])
            prompt = f"Subject: {ex.get('subject', 'general')}\nQuestion: {ex['question']}\n"
            for i, c in enumerate(choices):
                prompt += f"{label_map[i]}. {c}\n"
            if 0 <= answer_idx < len(choices):
                prompt += f"Answer: {label_map[answer_idx]}. {choices[answer_idx]}\n"
            texts.append(prompt)
        return texts
