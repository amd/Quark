#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Extension interface for selection policies.

A policy picks one Plan among the candidates that pass every quality gate. To add a policy, add a
``SelectionPolicyName`` value, subclass ``SelectionPolicy`` in a new module of this package, and map the value to
the class in ``SELECTION_POLICIES`` in this package's ``__init__.py``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import ClassVar

from ..candidates import Candidate
from ..mixed_precision_plan import CandidateEvaluation
from ..mixed_precision_strategy import QualityMetricConfig, SelectionPolicyName


class SelectionPolicy(ABC):
    name: ClassVar[SelectionPolicyName]

    @abstractmethod
    def select(
        self,
        eligible: Sequence[tuple[Candidate, CandidateEvaluation]],
        quality_metrics: tuple[QualityMetricConfig, ...],
    ) -> Candidate:
        """Pick one candidate from a non-empty list of candidates that pass every gate. Must be deterministic."""


__all__ = ["SelectionPolicy"]
