#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Extension interface for deployment backends.

A deployment backend states which Linear modules its inference runtime must serve with one quantization
scheme, as ``DeploymentGroup`` objects; every group becomes one Decision Unit. To add a backend, add a
``DeploymentBackendName`` value, subclass ``DeploymentBackend`` in a new module of this package, and map the
value to the class in ``DEPLOYMENT_BACKENDS`` in this package's ``__init__.py``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from ..quantizable_modules import QuantizableModule


@dataclass(frozen=True, slots=True)
class DeploymentGroup:
    unit_id: str
    members: tuple[str, ...]
    # True when the backend serves the members as one concatenated weight with shared scales. A routed-expert
    # group shares one scheme, but every expert keeps its own weight and scales, so it is not fused.
    fused: bool


class DeploymentBackend(ABC):
    """Base class for a deployment backend.

    Subclasses implement ``build_groups``. Every module must belong to exactly one group, and a
    ``fused`` group must have at least two members.
    """

    @abstractmethod
    def build_groups(self, modules: tuple[QuantizableModule, ...]) -> tuple[DeploymentGroup, ...]:
        """Group ``modules`` by the runtime's quantization constraints, sorted by ``unit_id``."""


__all__ = ["DeploymentBackend", "DeploymentGroup"]
