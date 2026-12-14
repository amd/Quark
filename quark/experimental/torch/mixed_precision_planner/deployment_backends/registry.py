#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Registry of deployment backends."""

from __future__ import annotations

from ..errors import SchemaValidationError
from ..mixed_precision_strategy import DeploymentBackendName
from .base import DeploymentBackend
from .no_fusion import NoFusionDeploymentBackend
from .vllm import VllmDeploymentBackend

# Every DeploymentBackendName value must map to the class that implements it.
#
# TODO: add SGLang, ATOM and llama.cpp backends; see "Adding a Deployment Backend" in docs/DESIGN.md.
DEPLOYMENT_BACKENDS: dict[DeploymentBackendName, type[DeploymentBackend]] = {
    DeploymentBackendName.NO_FUSION: NoFusionDeploymentBackend,
    DeploymentBackendName.VLLM: VllmDeploymentBackend,
}


def get_deployment_backend(name: str) -> DeploymentBackend:
    """Return the backend registered under ``name``."""
    try:
        backend_cls = DEPLOYMENT_BACKENDS[DeploymentBackendName(name)]
    except (KeyError, ValueError) as exc:
        raise SchemaValidationError(f"Unsupported deployment backend: {name!r}.") from exc
    return backend_cls()


__all__ = ["DEPLOYMENT_BACKENDS", "get_deployment_backend"]
