#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Extension interface for search algorithms.

A search algorithm turns a Decision Space and its Sensitivity Profile into budget-feasible Top-K candidates
without touching a model. To add one, add a ``SearchAlgorithm`` value, subclass ``SearchAlgorithmImpl`` in a new
module of this package, and map the value to the class in ``SEARCH_ALGORITHMS`` in this package's ``__init__.py``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

from ..candidates import Candidates
from ..decision_space import DecisionSpace
from ..mixed_precision_strategy import MixedPrecisionStrategy, SearchAlgorithm
from ..sensitivity_profile import SensitivityProfile


class SearchAlgorithmImpl(ABC):
    name: ClassVar[SearchAlgorithm]

    @abstractmethod
    def search(
        self,
        decision_space: DecisionSpace,
        profile: SensitivityProfile,
        strategy: MixedPrecisionStrategy,
    ) -> Candidates:
        """Return deterministic, budget-feasible candidates for ``strategy.search``."""


__all__ = ["SearchAlgorithmImpl"]
