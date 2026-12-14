#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""GSM8K few-shot accuracy, scored like ``lm_eval --tasks gsm8k`` (flexible-extract)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

from .._serialization import StrictSchema
from ..data import PromptDataset, bos_token_id, fingerprint_tokenizer, load_hf_dataset
from ..errors import CandidateEvaluationError, PlanSelectionError, SchemaValidationError
from ..evaluators.base import EvaluatorCapability, MetricRuntime
from ..mixed_precision_strategy import QualityMetricName
from .base import MetricInputs, MetricResult, QualityMetricImpl

_DATASET = "openai/gsm8k"
_CONFIG = "main"
_NUM_TEST_QUESTIONS = 1319


@dataclass(frozen=True, slots=True)
class Gsm8kOptions(StrictSchema):
    # The first ``num_questions`` questions of the test split.
    num_questions: int
    # Few-shot examples, the first ``num_shots`` of the train split.
    num_shots: int = 5
    max_new_tokens: int = 256
    revision: str | None = None

    def __post_init__(self) -> None:
        if not 1 <= self.num_questions <= _NUM_TEST_QUESTIONS:
            raise SchemaValidationError(f"gsm8k num_questions must be between 1 and {_NUM_TEST_QUESTIONS}.")
        if not 0 <= self.num_shots <= 8:
            raise SchemaValidationError("gsm8k num_shots must be between 0 and 8.")
        if not 1 <= self.max_new_tokens <= 1024:
            raise SchemaValidationError("gsm8k max_new_tokens must be between 1 and 1024.")
        if self.revision == "":
            raise SchemaValidationError("gsm8k revision must not be empty.")


class Gsm8kMetric(QualityMetricImpl):
    """Greedy few-shot GSM8K accuracy; degradation is the relative accuracy drop.

    Prompts are tokenized once into a ``PromptDataset`` (with the tokenizer's BOS when it has one), so every
    candidate sees the same token ids. Scoring reuses Quark's ``mix_precision.eval`` GSM8K scorer, which
    matches lm-evaluation-harness flexible-extract. With a few hundred questions the accuracy has a binomial
    standard error of a few percent; size ``max_degradation`` and ``num_questions`` accordingly.
    """

    name: ClassVar[QualityMetricName] = QualityMetricName.GSM8K
    version: ClassVar[int] = 1
    requires: ClassVar[frozenset[EvaluatorCapability]] = frozenset({EvaluatorCapability.GENERATE})
    options_schema: ClassVar[type[StrictSchema]] = Gsm8kOptions
    uses_prompts: ClassVar[bool] = True

    def _prompt_options(self, prepended_token_id: int | None) -> dict[str, Any]:
        return {
            "num_questions": self.options.num_questions,
            "num_shots": self.options.num_shots,
            "prepended_token_id": prepended_token_id,
        }

    def materialize_prompts(self, tokenizer: Any, tokenizer_id: str) -> PromptDataset:
        options: Gsm8kOptions = self.options
        train = _take(load_hf_dataset(_DATASET, _CONFIG, "train", options.revision), options.num_shots)
        test = _take(load_hf_dataset(_DATASET, _CONFIG, "test", options.revision), options.num_questions)
        few_shot = "".join(f"Question: {row['question']}\nAnswer: {row['answer']}\n\n" for row in train)
        prefix_id = bos_token_id(tokenizer)
        prefix = () if prefix_id is None else (prefix_id,)
        prompts = tuple(
            prefix
            + tuple(
                int(token)
                for token in tokenizer.encode(
                    few_shot + f"Question: {row['question']}\nAnswer:", add_special_tokens=False
                )
            )
            for row in test
        )
        return PromptDataset.create(
            metric=self.name.value,
            dataset=f"{_DATASET}/{_CONFIG}",
            split="test",
            revision=options.revision,
            tokenizer_id=tokenizer_id,
            tokenizer_fingerprint=fingerprint_tokenizer(tokenizer),
            options=self._prompt_options(prefix_id),
            prompts=prompts,
            references=tuple(str(row["answer"]) for row in test),
        )

    def validate_prompts(self, prompts: PromptDataset, *, tokenizer_fingerprint: str | None = None) -> None:
        options: Gsm8kOptions = self.options
        recorded = prompts.options.get("prepended_token_id")
        if (
            prompts.metric != self.name.value
            or prompts.dataset != f"{_DATASET}/{_CONFIG}"
            or prompts.split != "test"
            or prompts.revision != options.revision
            or prompts.options != self._prompt_options(recorded)
            or len(prompts.prompts) != options.num_questions
        ):
            raise PlanSelectionError("GSM8K prompt manifest does not match the Strategy; regenerate it.")
        if tokenizer_fingerprint is not None and prompts.tokenizer_fingerprint != tokenizer_fingerprint:
            raise PlanSelectionError("Cached GSM8K prompts do not match the current tokenizer.")

    def measure_baseline(self, runtime: MetricRuntime, inputs: MetricInputs) -> MetricResult:
        result = self.measure(runtime, inputs)
        if result.value <= 0:
            # The relative drop is undefined; fail before any candidate is quantized.
            raise PlanSelectionError(
                "GSM8K baseline accuracy is 0; check the prompts, stop strings and model before gating on GSM8K."
            )
        return result

    def measure(self, runtime: MetricRuntime, inputs: MetricInputs) -> MetricResult:
        prompts = inputs.prompts.get(self.name.value)
        if prompts is None:
            raise PlanSelectionError("GSM8K needs its prompt manifest.")
        # Imported here: the module imports vLLM at import time when it is installed.
        from quark.experimental.torch.mix_precision.eval import (
            GSM8K_STOP_STRINGS,
            _gsm8k_evaluate_outputs,
            _truncate_at_stop_strings,
            extract_flexible,
        )

        texts = runtime.generate(
            prompts.prompts, max_new_tokens=self.options.max_new_tokens, stop=tuple(GSM8K_STOP_STRINGS)
        )
        if len(texts) != len(prompts.prompts):
            raise CandidateEvaluationError(f"Runtime generated {len(texts)} of {len(prompts.prompts)} answers.")
        correct, total = _gsm8k_evaluate_outputs(texts, list(prompts.references), verbose=False)
        invalid = sum(extract_flexible(_truncate_at_stop_strings(text, GSM8K_STOP_STRINGS)) is None for text in texts)
        return self._result(correct / total, total, {"correct": float(correct), "invalid": float(invalid)})

    @classmethod
    def degradation(cls, baseline: MetricResult, result: MetricResult) -> float:
        if baseline.value <= 0:
            raise PlanSelectionError("GSM8K baseline accuracy is 0; a relative drop is undefined.")
        return (baseline.value - result.value) / baseline.value


def _take(rows: Any, count: int) -> list[dict[str, Any]]:
    taken: list[dict[str, Any]] = []
    for row in rows:
        if len(taken) == count:
            break
        taken.append(row)
    if len(taken) != count:
        raise PlanSelectionError(f"{_DATASET} produced {len(taken)} rows, but {count} are required.")
    return taken


__all__ = ["Gsm8kMetric", "Gsm8kOptions"]
