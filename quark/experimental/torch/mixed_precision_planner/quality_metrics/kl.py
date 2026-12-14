#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Full-vocabulary KL(baseline || candidate) on the Wikitext-2 eval manifest."""

from __future__ import annotations

from typing import ClassVar

import torch

from ..errors import CandidateEvaluationError, PlanSelectionError
from ..evaluators.base import EvaluatorCapability, MetricRuntime
from ..kl_divergence import check_host_cache_fits, position_kl
from ..mixed_precision_strategy import QualityMetricConfig, QualityMetricName
from .base import MetricInputs, MetricResult, QualityMetricImpl


class KlMetric(QualityMetricImpl):
    """Mean over every position of ``KL(p_baseline || p_candidate)`` over the full vocabulary, in nats.

    The baseline (teacher) distribution is the unquantized model's softmax at every position, without
    next-token shifting or top-k truncation (the PrismaQuant / Quasar ``full_sequence`` KL), computed in FP64
    by ``kl_divergence.position_kl``. The baseline's own KL is 0 by definition, and a candidate's degradation is
    its KL. The teacher logits are kept in host memory in the runtime's dtype for the selection run:
    ``num_chunks * max_length * vocab_size * element_size`` bytes.
    """

    name: ClassVar[QualityMetricName] = QualityMetricName.KL
    version: ClassVar[int] = 2
    requires: ClassVar[frozenset[EvaluatorCapability]] = frozenset({EvaluatorCapability.FULL_VOCAB_LOGITS})

    def __init__(self, config: QualityMetricConfig) -> None:
        super().__init__(config)
        self._teacher: list[torch.Tensor] | None = None

    def measure_baseline(self, runtime: MetricRuntime, inputs: MetricInputs) -> MetricResult:
        teacher: list[torch.Tensor] = []
        sequences = inputs.eval_tokens.sequences
        for sequence in sequences:
            logits = self._logits(runtime, sequence)
            if not teacher:
                check_host_cache_fits(
                    len(sequences) * logits.numel() * logits.element_size(),
                    what="The KL teacher",
                    remedy="lower eval_tokens.num_chunks",
                    error=PlanSelectionError,
                )
            teacher.append(logits.cpu())
            del logits
        self._teacher = teacher
        return self._result(0.0, sum(len(sequence) for sequence in inputs.eval_tokens.sequences))

    def measure(self, runtime: MetricRuntime, inputs: MetricInputs) -> MetricResult:
        if self._teacher is None:
            raise PlanSelectionError("KL needs the baseline measured first.")
        sequences = inputs.eval_tokens.sequences
        if len(sequences) != len(self._teacher):
            raise PlanSelectionError("KL inputs differ from the ones the baseline was measured on.")
        total = 0.0
        count = 0
        max_position_kl = 0.0
        for sequence, teacher in zip(sequences, self._teacher, strict=True):
            logits = self._logits(runtime, sequence)
            if tuple(logits.shape) != tuple(teacher.shape):
                raise CandidateEvaluationError(
                    f"KL teacher/student shape mismatch: {tuple(teacher.shape)} vs {tuple(logits.shape)}."
                )
            kl = position_kl(teacher, logits)
            total += float(kl.sum())
            max_position_kl = max(max_position_kl, float(kl.max()))
            count += logits.shape[0]
            del logits, kl
        value = total / count
        if not torch.isfinite(torch.tensor(value)):
            raise CandidateEvaluationError("KL is non-finite.")
        return self._result(value, count, {"max_position_kl": max_position_kl})

    @classmethod
    def degradation(cls, baseline: MetricResult, result: MetricResult) -> float:
        return result.value - baseline.value

    @staticmethod
    def _logits(runtime: MetricRuntime, sequence: tuple[int, ...]) -> torch.Tensor:
        logits = runtime.full_vocab_logits(sequence)
        if logits.ndim != 2 or logits.shape[0] != len(sequence):
            raise CandidateEvaluationError(
                f"Runtime returned logits of shape {tuple(logits.shape)} for a {len(sequence)}-token sequence."
            )
        return logits


__all__ = ["KlMetric"]
