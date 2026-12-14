#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Training of models quantized with ``ModelQuantizer`` (quantization-aware training and distillation)."""

from typing import TYPE_CHECKING

from quark.common.utils.import_utils import UnavailableObject, is_transformers_available

from .losses import (
    AttentionLoss,
    CompletionMaskedLoss,
    HiddenStateLoss,
    JSDLoss,
    KDLoss,
    KLDivergenceLoss,
    KLDReduction,
    OnPolicyLoss,
    QADLoss,
    SumLoss,
)
from .overthinking import (
    HESITATION_WORDS,
    OverthinkingLoss,
    resolve_hesitation_token_ids,
)

if TYPE_CHECKING or is_transformers_available():
    from .qad_trainer import QADTrainer
    from .qat_trainer import QATTrainer
else:  # pragma: no cover
    QADTrainer = UnavailableObject("transformers")
    QATTrainer = UnavailableObject("transformers")

__all__ = [
    "AttentionLoss",
    "CompletionMaskedLoss",
    "HESITATION_WORDS",
    "HiddenStateLoss",
    "JSDLoss",
    "KDLoss",
    "KLDivergenceLoss",
    "KLDReduction",
    "OnPolicyLoss",
    "OverthinkingLoss",
    "QADLoss",
    "QADTrainer",
    "QATTrainer",
    "SumLoss",
    "resolve_hesitation_token_ids",
]
