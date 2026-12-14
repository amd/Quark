#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Deployment backend without fusion constraints: every Linear is its own Decision Unit."""

from __future__ import annotations

from ..quantizable_modules import QuantizableModule
from .base import DeploymentBackend, DeploymentGroup


class NoFusionDeploymentBackend(DeploymentBackend):
    def build_groups(self, modules: tuple[QuantizableModule, ...]) -> tuple[DeploymentGroup, ...]:
        return tuple(
            DeploymentGroup(unit_id=name, members=(name,), fused=False)
            for name in sorted({module.name for module in modules})
        )


__all__ = ["NoFusionDeploymentBackend"]
