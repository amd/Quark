#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Select the cheapest eligible candidate."""

from __future__ import annotations

from collections.abc import Sequence
from typing import ClassVar

from ..candidates import Candidate
from ..mixed_precision_plan import CandidateEvaluation
from ..mixed_precision_strategy import QualityMetricConfig, SelectionPolicyName
from .base import SelectionPolicy


class LowestEffectiveBitsPolicy(SelectionPolicy):
    """The smallest ``total_bits``; ties go to the lower degradation of the first metric."""

    name: ClassVar[SelectionPolicyName] = SelectionPolicyName.LOWEST_EFFECTIVE_BITS

    def select(
        self,
        eligible: Sequence[tuple[Candidate, CandidateEvaluation]],
        quality_metrics: tuple[QualityMetricConfig, ...],
    ) -> Candidate:
        first_metric = quality_metrics[0].name.value

        def key(item: tuple[Candidate, CandidateEvaluation]) -> tuple[float, float, float, str]:
            candidate, evaluation = item
            assert evaluation.degradations is not None
            return (
                candidate.total_bits,
                evaluation.degradations[first_metric],
                candidate.predicted_loss,
                candidate.candidate_id,
            )

        return min(eligible, key=key)[0]


__all__ = ["LowestEffectiveBitsPolicy"]
