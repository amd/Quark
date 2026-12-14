#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Pluggable sensitivity methods for the Sensitivity Profile stage."""

from ..mixed_precision_strategy import SensitivityMethod
from .base import ProfileContext, SensitivityMethodImpl, UnitScore, UnitView
from .logit_kl import LogitKlMethod
from .output_fisher import OutputFisherMethod
from .weight_mse import WeightMseMethod

# Every SensitivityMethod value must map to the class that implements it.
SENSITIVITY_METHODS: dict[SensitivityMethod, type[SensitivityMethodImpl]] = {
    SensitivityMethod.WEIGHT_MSE: WeightMseMethod,
    SensitivityMethod.OUTPUT_FISHER: OutputFisherMethod,
    SensitivityMethod.LOGIT_KL: LogitKlMethod,
}

__all__ = [
    "SENSITIVITY_METHODS",
    "LogitKlMethod",
    "OutputFisherMethod",
    "ProfileContext",
    "SensitivityMethodImpl",
    "UnitScore",
    "UnitView",
    "WeightMseMethod",
]
