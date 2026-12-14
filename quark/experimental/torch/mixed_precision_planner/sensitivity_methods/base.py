#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Extension interface for Sensitivity Profile methods.

A method scores how much quantizing one Decision Unit with one scheme hurts the model. To add a method,
add a ``SensitivityMethod`` value, subclass ``SensitivityMethodImpl`` in a new module of this package, and
map the value to the class in ``SENSITIVITY_METHODS`` in this package's ``__init__.py``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import ClassVar

import torch
from torch import nn

from ..data import TokenDataset
from ..decision_space import DecisionUnit
from ..errors import SchemaValidationError
from ..mixed_precision_strategy import SensitivityMethod


@dataclass(frozen=True, slots=True)
class UnitScore:
    """Score of one ``(unit, scheme)`` pair.

    ``loss`` must be finite, non-negative and additive across units, because search minimizes the sum of
    the selected losses. ``diagnostics`` are recorded for inspection and are ignored by search.
    """

    loss: float
    diagnostics: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ProfileContext:
    """Model-level inputs shared by every unit of one profiling run."""

    model: nn.Module
    model_type: str
    total_quantizable_params: int
    # Set only for methods with ``requires_calibration``; validated against the Strategy calibration inputs.
    calibration_tokens: TokenDataset | None = None
    # Every Decision Unit of the run, for methods that score all units in one pass over the data.
    units: tuple[UnitView, ...] = ()
    # Calibration sequences per forward/backward pass (``sensitivity_profile.batch_size``).
    batch_size: int = 1


@dataclass(frozen=True, slots=True)
class UnitView:
    """One Decision Unit with its resolved ``nn.Linear`` members, in member order."""

    unit: DecisionUnit
    modules: tuple[nn.Linear, ...]

    def fused_weight(self) -> torch.Tensor:
        """Concatenate member weights along the output dimension, as the fused backend stores them."""
        weights = [module.weight for module in self.modules]
        if len({weight.shape[1] for weight in weights}) != 1 or len({weight.dtype for weight in weights}) != 1:
            raise SchemaValidationError(f"Fused Decision Unit members have incompatible weights: {self.unit.members}.")
        return torch.cat([weight.detach() for weight in weights], dim=0)


class SensitivityMethodImpl(ABC):
    """Base class for a sensitivity method.

    One instance is created per profiling run, so ``__init__`` may do model-level setup shared by all units,
    such as collecting activations from ``context.calibration_tokens`` or scoring every unit of
    ``context.units`` in one pass.
    Bump ``version`` whenever the numerical behavior changes; it is recorded in the profile.
    """

    name: ClassVar[SensitivityMethod]
    version: ClassVar[int]
    # Methods that run the model on data set this; profiling then requires calibration tokens.
    requires_calibration: ClassVar[bool] = False

    def __init__(self, context: ProfileContext) -> None:
        self.context = context

    @abstractmethod
    def score(self, unit: UnitView, scheme: str) -> UnitScore:
        """Score quantizing ``unit`` with ``scheme``."""


__all__ = [
    "ProfileContext",
    "SensitivityMethodImpl",
    "UnitScore",
    "UnitView",
]
