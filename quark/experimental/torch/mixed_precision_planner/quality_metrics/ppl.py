#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Token-level perplexity on the Wikitext-2 eval manifest."""

from __future__ import annotations

import math
from typing import ClassVar

from ..data import TokenDataset, TokenPurpose
from ..errors import CandidateEvaluationError, PlanSelectionError
from ..evaluators.base import EvaluatorCapability, MetricRuntime
from ..mixed_precision_strategy import QualityMetricName
from .base import MetricInputs, MetricResult, QualityMetricImpl


def ppl_from_logprobs(sequences: tuple[tuple[int, ...], ...], logprobs: list[list[float]]) -> MetricResult:
    """Token PPL from the logprob of every next-token target; each target counts exactly once."""
    if len(logprobs) != len(sequences):
        raise CandidateEvaluationError(f"Runtime scored {len(logprobs)} of {len(sequences)} sequences.")
    nll_sum = 0.0
    count = 0
    for sequence, values in zip(sequences, logprobs, strict=True):
        if len(values) != len(sequence) - 1:
            raise CandidateEvaluationError(f"Runtime scored {len(values)} tokens of a {len(sequence)}-token sequence.")
        nll_sum -= math.fsum(values)
        count += len(values)
    try:
        ppl = math.exp(nll_sum / count)
    except OverflowError as exc:
        raise CandidateEvaluationError("PPL overflowed to a non-finite value.") from exc
    if not math.isfinite(ppl):
        raise CandidateEvaluationError("PPL is non-finite.")
    return MetricResult(
        metric=QualityMetricName.PPL.value,
        version=PplMetric.version,
        value=ppl,
        count=count,
        details={"nll_sum": nll_sum},
    )


def measure_ppl(runtime: MetricRuntime, tokens: TokenDataset) -> MetricResult:
    """Token PPL of an eval token manifest on any runtime that provides prompt logprobs."""
    if tokens.purpose is not TokenPurpose.EVAL:
        raise PlanSelectionError("PPL evaluation requires an eval token dataset.")
    return ppl_from_logprobs(tokens.sequences, runtime.prompt_logprobs(tokens.sequences))


class PplMetric(QualityMetricImpl):
    """``exp(mean NLL)`` over every next-token target; degradation is the relative PPL increase."""

    name: ClassVar[QualityMetricName] = QualityMetricName.PPL
    version: ClassVar[int] = 1
    requires: ClassVar[frozenset[EvaluatorCapability]] = frozenset({EvaluatorCapability.PROMPT_LOGPROBS})

    def measure(self, runtime: MetricRuntime, inputs: MetricInputs) -> MetricResult:
        return measure_ppl(runtime, inputs.eval_tokens)

    @classmethod
    def degradation(cls, baseline: MetricResult, result: MetricResult) -> float:
        return result.value / baseline.value - 1.0


__all__ = ["PplMetric", "measure_ppl", "ppl_from_logprobs"]
