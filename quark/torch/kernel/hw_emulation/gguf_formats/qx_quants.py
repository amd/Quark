#
# Modifications copyright(c) 2026 Advanced Micro Devices,Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Copyright (c) 2023-2026 The ggml authors
# SPDX-License-Identifier: MIT
#
# Ported from ggml/src/ggml-quants.c of llama.cpp (https://github.com/ggml-org/llama.cpp).
#
"""Byte-exact PyTorch port of ggml's ``make_qx_quants`` (symmetric scale search shared by Q3_K, Q4_0, Q5_0, Q6_K)."""

from __future__ import annotations

import numpy as np
import torch

from quark.torch.kernel.hw_emulation.gguf_formats.base import sequential_sum
from quark.torch.kernel.hw_emulation.gguf_formats.qkx_quants import nearest_int

#: ggml ``GROUP_MAX_EPS``: groups whose largest magnitude is below this are treated as all zero.
GROUP_MAX_EPS = float(np.float32(1e-15))
_SEARCH_STEPS = 9
_SEARCH_STEP_SIZE = np.float32(0.1)


def signed_absmax(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(|max|, max)`` over the last dim, each ``(..., 1)``: the signed value of largest magnitude.

    ggml scans with ``if (amax < fabsf(v))``, so the first of several tied values wins and an all-zero group yields
    ``+0.0``; ``argmax`` gives no such guarantee.
    """
    magnitude = t.abs()
    amax = magnitude.amax(dim=-1, keepdim=True)
    positions = torch.arange(t.shape[-1], device=t.device)
    first = torch.where(magnitude == amax, positions, t.shape[-1]).amin(dim=-1, keepdim=True)
    # `+ 0.0` turns a leading -0.0 of an all-zero group into +0.0.
    return amax, t.gather(-1, first) + 0.0


def _levels_and_sums(
    x: torch.Tensor, weight: torch.Tensor, iscale: torch.Tensor, nmax: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Clamped levels ``l`` in ``[-nmax, nmax - 1]`` and the sequential sums ``sum(w*x*l)``, ``sum(w*l*l)``."""
    levels = nearest_int(iscale * x).clamp(-nmax, nmax - 1)
    levels_f = levels.to(torch.float32)
    sumlx = sequential_sum((weight * x) * levels_f).unsqueeze(-1)
    suml2 = sequential_sum((weight * levels_f) * levels_f).unsqueeze(-1)
    return levels, sumlx, suml2


def make_qx_quants(
    x: torch.Tensor, nmax: int, weights: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Port of ``make_qx_quants(n, nmax, x, L, rmse_type=1, qw)``: rows of ``x`` are independent groups.

    ``x`` is float32 ``(M, n)``; ``weights`` is ``None`` (ggml then uses ``x*x``) or float32 ``(M, n)`` (ggml's ``qw``).
    Returns ``(scale, levels)`` with ``scale`` ``(M,)`` and ``levels`` ``(M, n)`` int32 in ``[0, 2 * nmax - 1]``.
    ``rmse_type == 1`` is the only value any llama.cpp caller passes, so the other branches are not ported.
    """
    amax, max_val = signed_absmax(x)
    is_zero = amax < torch.full_like(amax, GROUP_MAX_EPS)
    weight = x * x if weights is None else weights

    def scale_by(factor: float) -> torch.Tensor:
        # Divide tensor by tensor: a Python-scalar numerator would be folded into a reciprocal multiply on CUDA.
        return torch.div(torch.full_like(max_val, factor), max_val)

    iscale = scale_by(-float(nmax))
    levels, sumlx, suml2 = _levels_and_sums(x, weight, iscale, nmax)
    safe_suml2 = torch.where(suml2 != 0, suml2, torch.ones_like(suml2))
    scale = torch.where(suml2 != 0, sumlx / safe_suml2, torch.zeros_like(suml2))
    best = scale * sumlx

    for step in list(range(-_SEARCH_STEPS, 0)) + list(range(1, _SEARCH_STEPS + 1)):
        # ggml: iscale = -(nmax + 0.1f*is) / max, all in float32.
        offset = np.float32(nmax) + _SEARCH_STEP_SIZE * np.float32(step)
        trial_iscale = scale_by(-float(offset))
        trial_levels, trial_sumlx, trial_suml2 = _levels_and_sums(x, weight, trial_iscale, nmax)
        better = (trial_suml2 > 0) & (trial_sumlx * trial_sumlx > best * trial_suml2)
        safe_trial = torch.where(better, trial_suml2, torch.ones_like(trial_suml2))
        trial_scale = trial_sumlx / safe_trial
        scale = torch.where(better, trial_scale, scale)
        best = torch.where(better, trial_scale * trial_sumlx, best)
        levels = torch.where(better, trial_levels, levels)

    scale = torch.where(is_zero, torch.zeros_like(scale), scale)
    # An all-zero group stores level 0 (not nmax), exactly like ggml.
    out_levels = torch.where(is_zero, torch.zeros_like(levels), levels + nmax)
    return scale[:, 0], out_levels


def sigma_scaled_weights(x: torch.Tensor, importance: torch.Tensor) -> torch.Tensor:
    """ggml's ``qw[j] * sqrtf(sigma2 + x[j]^2)`` with ``sigma2`` the mean of ``x^2`` over each full row.

    ``x`` and ``importance`` are float32 of shape ``(..., K)``; the row is the whole last dimension, not one block.
    """
    sum_x2 = sequential_sum(x * x).unsqueeze(-1)
    sigma2 = torch.div(sum_x2, torch.full_like(sum_x2, float(x.shape[-1])))
    # Torch's float32 sqrt on CPU is not correctly rounded; sqrt in float64 then rounding matches C's sqrtf.
    return importance * torch.sqrt((sigma2 + x * x).double()).float()
