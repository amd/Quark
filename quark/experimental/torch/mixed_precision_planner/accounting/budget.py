#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Resolve what the ``effective_bits`` budget is measured over."""

from __future__ import annotations

from dataclasses import dataclass

from ..decision_space import DecisionSpace
from ..errors import SchemaValidationError
from ..mixed_precision_strategy import BudgetScope
from ..quantizable_modules import ModuleStatus


@dataclass(frozen=True, slots=True)
class BudgetAccounting:
    """Denominator and fixed-storage rule of one budget scope.

    ``effective_bits = (fixed_bits + unit_bits) / param_count``, where ``fixed_bits`` is the fixed-native
    storage for the ``quantizable`` scope and zero for the ``searchable`` scope.
    """

    scope: BudgetScope
    param_count: int

    @property
    def counts_fixed_native(self) -> bool:
        return self.scope is BudgetScope.QUANTIZABLE


def searchable_param_count(decision_space: DecisionSpace) -> int:
    """Parameters of every searchable Decision Unit member, counting shared storage once."""
    modules_by_name = {module.name: module for module in decision_space.payload.modules}
    counted_storage: set[str] = set()
    total = 0
    for unit in decision_space.payload.decision_units:
        for member in unit.members:
            module = modules_by_name[member]
            if module.storage_id in counted_storage:
                continue
            counted_storage.add(module.storage_id)
            total += module.num_params
    return total


def resolve_budget_accounting(decision_space: DecisionSpace, scope: BudgetScope) -> BudgetAccounting:
    """Return the budget accounting of ``scope`` for this Decision Space.

    The ``quantizable`` scope prices fixed-native modules at their source dtype, which is undefined for
    pre-quantized modules, so it rejects a Decision Space that contains them.
    """
    payload = decision_space.payload
    if scope is BudgetScope.QUANTIZABLE:
        prequantized = sorted(module.name for module in payload.modules if module.status is ModuleStatus.PREQUANTIZED)
        if prequantized:
            raise SchemaValidationError(
                f"The 'quantizable' budget scope cannot price {len(prequantized)} pre-quantized modules "
                f"(for example {prequantized[0]!r}); use the 'searchable' scope."
            )
        return BudgetAccounting(scope=scope, param_count=payload.total_quantizable_params)
    param_count = searchable_param_count(decision_space)
    if param_count <= 0:
        raise SchemaValidationError("The 'searchable' budget scope requires at least one searchable unit.")
    return BudgetAccounting(scope=scope, param_count=param_count)


__all__ = ["BudgetAccounting", "resolve_budget_accounting", "searchable_param_count"]
