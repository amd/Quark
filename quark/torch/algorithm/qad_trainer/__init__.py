#
# Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""KD loss functions, wrapped as ``QADLoss`` for ``quark.torch.training.QADTrainer`` in ``quark.torch.training.losses``."""

from .losses import (
    build_completion_mask,
    collect_on_policy_prompts,
    kd_attention_loss,
    kd_hidden_loss,
    kd_jsd_loss,
    kd_logit_loss,
    masked_ce_loss,
    on_policy_kd_step,
)

__all__ = [
    "kd_logit_loss",
    "kd_jsd_loss",
    "kd_hidden_loss",
    "kd_attention_loss",
    "build_completion_mask",
    "masked_ce_loss",
    "collect_on_policy_prompts",
    "on_policy_kd_step",
]
