#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Full-vocabulary KL divergence shared by the ``kl`` quality metric and the ``logit_kl`` sensitivity method."""

from __future__ import annotations

import psutil
import torch
from torch.nn import functional as F

from .errors import MixedPrecisionError

# Positions per block; one FP64 vocab-sized block per operand bounds the extra device memory
# (about 150 MiB per block for a 152k vocabulary).
_BLOCK_POSITIONS = 128


def position_kl(teacher_logits: torch.Tensor, student_logits: torch.Tensor) -> torch.Tensor:
    """``KL(softmax(teacher) || softmax(student))`` at every position, in nats, as an FP64 tensor.

    Both inputs are ``[positions, vocab_size]`` logits. The log-softmax and the vocabulary reduction run in FP64:
    in FP32 the rounding of the log-probabilities (about 1e-7 relative) is as large as the KL of a weakly
    quantized unit, and can reverse the order of two close candidates. Vocabulary entries where the teacher
    log-probability is ``-inf`` contribute 0 (``0 * log 0 = 0``) instead of NaN. ``teacher_logits`` may live on
    another device (host memory); each block is moved to the student's device.
    """
    if teacher_logits.ndim != 2 or teacher_logits.shape != student_logits.shape:
        raise ValueError(
            f"KL needs matching [positions, vocab] logits; got {tuple(teacher_logits.shape)} "
            f"and {tuple(student_logits.shape)}."
        )
    result = torch.empty(student_logits.shape[0], dtype=torch.float64, device=student_logits.device)
    for start in range(0, student_logits.shape[0], _BLOCK_POSITIONS):
        end = min(start + _BLOCK_POSITIONS, student_logits.shape[0])
        teacher = F.log_softmax(teacher_logits[start:end].to(student_logits.device, torch.float64), dim=-1)
        student = F.log_softmax(student_logits[start:end].to(torch.float64), dim=-1)
        term = teacher.exp() * (teacher - student)
        result[start:end] = torch.where(torch.isneginf(teacher), torch.zeros_like(term), term).sum(dim=-1)
        del teacher, student, term
    return result


def device_cache_fits(required_bytes: int, device: torch.device) -> bool:
    """Whether ``required_bytes`` of cached tensors fit on ``device`` (always ``False`` for host memory).

    Only half of the free memory counts: the forwards and the FP64 KL blocks still need room next to the cache.
    """
    if device.type != "cuda":
        return False
    free, _total = torch.cuda.mem_get_info(device)
    return required_bytes <= 0.5 * free


def check_host_cache_fits(required_bytes: int, *, what: str, remedy: str, error: type[MixedPrecisionError]) -> None:
    """Raise ``error`` before caching ``required_bytes`` when that would not fit in the available host memory."""
    available = psutil.virtual_memory().available
    if required_bytes > 0.8 * available:
        raise error(
            f"{what} needs {required_bytes / 2**30:.1f} GiB of host memory, but only "
            f"{available / 2**30:.1f} GiB is available; {remedy}."
        )


__all__ = ["check_host_cache_fits", "device_cache_fits", "position_kl"]
