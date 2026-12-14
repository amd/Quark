#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Pluggable deployment backends that define the Decision Units of a Decision Space."""

from .base import DeploymentBackend, DeploymentGroup
from .constraints import apply_deployment_constraints
from .no_fusion import NoFusionDeploymentBackend
from .registry import DEPLOYMENT_BACKENDS, get_deployment_backend
from .vllm import VllmDeploymentBackend

__all__ = [
    "DEPLOYMENT_BACKENDS",
    "DeploymentBackend",
    "DeploymentGroup",
    "NoFusionDeploymentBackend",
    "VllmDeploymentBackend",
    "apply_deployment_constraints",
    "get_deployment_backend",
]
