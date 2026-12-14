#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Pluggable search algorithms for the Search stage."""

from __future__ import annotations

from ..candidates import Candidates
from ..decision_space import DecisionSpace
from ..mixed_precision_strategy import MixedPrecisionStrategy, SearchAlgorithm
from ..sensitivity_profile import SensitivityProfile
from .base import SearchAlgorithmImpl
from .linear_programming import LinearProgrammingSearch

# Every SearchAlgorithm value must map to the class that implements it.
SEARCH_ALGORITHMS: dict[SearchAlgorithm, type[SearchAlgorithmImpl]] = {
    SearchAlgorithm.LINEAR_PROGRAMMING: LinearProgrammingSearch,
}


def run_search(
    decision_space: DecisionSpace,
    profile: SensitivityProfile,
    strategy: MixedPrecisionStrategy,
) -> Candidates:
    """Run the Strategy-selected search algorithm."""
    return SEARCH_ALGORITHMS[strategy.search.algorithm]().search(decision_space, profile, strategy)


__all__ = ["SEARCH_ALGORITHMS", "LinearProgrammingSearch", "SearchAlgorithmImpl", "run_search"]
