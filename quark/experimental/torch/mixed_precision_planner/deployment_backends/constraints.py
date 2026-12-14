#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Apply a deployment backend's grouping to the module inventory: one scheme per group."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

from ..errors import SchemaValidationError
from ..quantizable_modules import ModuleStatus, QuantizableModule
from .base import DeploymentGroup
from .registry import get_deployment_backend


def apply_deployment_constraints(
    modules: tuple[QuantizableModule, ...],
    *,
    backend: str,
    search_space_index: Mapping[str, int] | None = None,
) -> tuple[tuple[QuantizableModule, ...], tuple[DeploymentGroup, ...]]:
    """Propagate fixed-native status across every deployment group.

    A multi-member deployment group (a fused weight, or the routed experts of one MoE layer) whose members are
    all searchable must take its candidates from one place: every member is matched by the same
    ``module_search_spaces`` rule (``search_space_index``), or none is.
    """
    groups = get_deployment_backend(backend).build_groups(modules)
    by_name = {module.name: module for module in modules}
    rules = search_space_index or {}
    split = {
        group.unit_id: {member: rules.get(member) for member in group.members}
        for group in groups
        if len(group.members) > 1
        and all(by_name[member].status is ModuleStatus.SEARCHABLE for member in group.members)
        and len({rules.get(member) for member in group.members}) > 1
    }
    if split:
        shown = dict(sorted(split.items())[:5])
        raise SchemaValidationError(
            f"{len(split)} deployment group(s) are split across module_search_spaces rules "
            f"(member -> rule index, None = no rule; first 5): {shown}. "
            "Match every member of a deployment group with the same rule, or none of them."
        )
    forced_members = {
        member
        for group in groups
        if any(by_name[member].status is not ModuleStatus.SEARCHABLE for member in group.members)
        for member in group.members
    }
    resolved = tuple(
        replace(module, status=ModuleStatus.FORCED_NATIVE_DEPLOYMENT)
        if module.name in forced_members and module.status is ModuleStatus.SEARCHABLE
        else module
        for module in modules
    )
    return resolved, groups


__all__ = [
    "DeploymentGroup",
    "apply_deployment_constraints",
]
