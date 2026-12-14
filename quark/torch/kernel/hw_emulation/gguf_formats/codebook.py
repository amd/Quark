#
# Modifications copyright(c) 2026 Advanced Micro Devices,Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Copyright (c) 2023-2026 The ggml authors
# SPDX-License-Identifier: MIT
#
# Ported from ggml/src/ggml-quants.c and ggml/src/ggml-common.h of llama.cpp (https://github.com/ggml-org/llama.cpp).
#
"""Shared pieces of the non-linear 4-bit formats (IQ4_NL, IQ4_XS)."""

from __future__ import annotations

import torch

from quark.torch.kernel.hw_emulation.gguf_formats.base import sequential_sum

# ggml ``kvalues_iq4nl``.
KVALUES_IQ4NL = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)

_GROUP_MAX_EPS = 1e-15
_NTRY = 7


def kvalues(device: torch.device | str) -> torch.Tensor:
    return torch.tensor(KVALUES_IQ4NL, dtype=torch.float32, device=device)


def best_index(values: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Index of the nearest codebook entry (ggml ``best_index_int8``, including its tie handling)."""
    n = values.numel()
    mu = torch.bucketize(x.contiguous(), values, right=True).clamp(1, n - 1)
    lower = values[mu - 1]
    upper = values[mu]
    idx = torch.where(x - lower < upper - x, mu - 1, mu)
    idx = torch.where(x <= values[0], torch.zeros_like(idx), idx)
    return torch.where(x >= values[n - 1], torch.full_like(idx, n - 1), idx)


# Blocks searched at once; the search holds ~2 * ntry + 1 candidate copies of every block.
_CHUNK_BLOCKS = 1 << 16


def importance_weight(x: torch.Tensor, importance: torch.Tensor) -> torch.Tensor:
    """Per-element search weights ``qw * sqrtf(sigma2 + x^2)`` for ``x`` of shape ``(N, n_sub, 32)``.

    ``sigma2`` is taken over the whole super-block (all ``n_sub`` sub-blocks), as in ggml.
    """
    n = x.shape[0]
    sigma2 = sequential_sum((x * x).reshape(n, -1)) * (2.0 / (x.shape[1] * x.shape[2]))
    # torch's float32 CPU sqrt is not correctly rounded; float64 sqrt rounded to float32 equals C's sqrtss.
    root = torch.sqrt((sigma2.reshape(n, 1, 1) + x * x).double()).float()
    return importance * root


def search_block_scale(xb: torch.Tensor, values: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    """Best scale ``d`` for every 32-weight block of ``xb`` with shape ``(N, 32)``; 0 for (near) all-zero blocks.

    Port of the per-block search of ggml ``quantize_row_iq4_nl_impl`` with ``ntry = 7``. ``weight`` is the per-element
    importance of shape ``(N, 32)``; ``None`` selects ggml's unweighted ``x^2`` weights.
    """
    if xb.shape[0] > _CHUNK_BLOCKS:
        xs = xb.split(_CHUNK_BLOCKS)
        ws = [None] * len(xs) if weight is None else weight.split(_CHUNK_BLOCKS)
        return torch.cat([search_block_scale(chunk, values, w) for chunk, w in zip(xs, ws, strict=False)])

    if weight is None:
        weight = xb * xb
    absx = xb.abs()
    amax, imax = absx.max(dim=-1, keepdim=True)
    mx = xb.gather(-1, imax)  # signed value of the largest magnitude, first one on ties

    def fit(id_: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # id_: (N, C) candidate inverse scales -> (sumqx, sumq2), each (N, C)
        al = id_.unsqueeze(-1) * xb.unsqueeze(1)
        q = values[best_index(values, al)]
        w = weight.unsqueeze(1)
        return sequential_sum(w * q * xb.unsqueeze(1)), sequential_sum(w * q * q)

    d0 = -mx / values[0]
    sumqx, sumq2 = fit(1.0 / d0)
    sumqx, sumq2 = sumqx[:, 0], sumq2[:, 0]
    d = torch.where(sumq2 > 0, sumqx / sumq2, torch.zeros_like(sumq2))
    best = d * sumqx

    itry = torch.arange(-_NTRY, _NTRY + 1, dtype=torch.float32, device=xb.device)
    ids = (itry + values[0]).unsqueeze(0) / mx  # (N, 2 * ntry + 1)
    cqx, cq2 = fit(ids)
    for c in range(cqx.shape[1]):
        better = (cq2[:, c] > 0) & (cqx[:, c] * cqx[:, c] > best * cq2[:, c])
        d_new = cqx[:, c] / cq2[:, c]
        d = torch.where(better, d_new, d)
        best = torch.where(better, d_new * cqx[:, c], best)

    return torch.where(amax[:, 0] < _GROUP_MAX_EPS, torch.zeros_like(d), d)
