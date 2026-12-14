#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Pluggable policies that pick one Plan among the candidates that pass every quality gate."""

from ..mixed_precision_strategy import SelectionPolicyName
from .base import SelectionPolicy
from .lowest_effective_bits import LowestEffectiveBitsPolicy

# Every SelectionPolicyName value must map to the class that implements it.
SELECTION_POLICIES: dict[SelectionPolicyName, type[SelectionPolicy]] = {
    SelectionPolicyName.LOWEST_EFFECTIVE_BITS: LowestEffectiveBitsPolicy,
}

__all__ = ["SELECTION_POLICIES", "LowestEffectiveBitsPolicy", "SelectionPolicy"]
