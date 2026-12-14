#
# Modifications copyright(c) 2026 Advanced Micro Devices,Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Copyright (c) 2023-2026 The ggml authors
# SPDX-License-Identifier: MIT
#
# Ported from ggml/src/ggml-quants.c of llama.cpp (https://github.com/ggml-org/llama.cpp).
#
"""Scale and minimum search shared by the ``Q4_K`` and ``Q5_K`` encoders (256 weights as 8 sub-blocks of 32)."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from quark.torch.kernel.hw_emulation.gguf_formats import qkx_quants
from quark.torch.kernel.hw_emulation.gguf_formats.base import bytes_to_fp16, fp16_to_bytes, sequential_sum
from quark.torch.kernel.hw_emulation.gguf_formats.qkx_quants import (
    div_const,
    imatrix_weights,
    make_qkx2_quants,
    nearest_int,
)

SUB_BLOCK = 32
NUM_SUB_BLOCKS = 8
BLOCK = SUB_BLOCK * NUM_SUB_BLOCKS
_SCALE_MAX = 63


@dataclass(frozen=True)
class KQuantParams:
    """Per-format constants of ggml's ``quantize_row_q{4,5}_K_ref`` and ``_impl``."""

    level_max: int
    ref_rmin: float
    ref_nstep: int
    # llama.cpp clamps the 6-bit scales to 63 only in the Q5_K importance path.
    clamp_impl_scales: bool


Q4_K_PARAMS = KQuantParams(level_max=15, ref_rmin=-1.0, ref_nstep=20, clamp_impl_scales=False)
Q5_K_PARAMS = KQuantParams(level_max=31, ref_rmin=-0.5, ref_nstep=15, clamp_impl_scales=True)


def unpack_scales(scales: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(N, 12)`` uint8 -> 6-bit scales and mins of the 8 sub-blocks, each ``(N, 8)`` int32 (ggml ``get_scale_min_k4``)."""
    s = scales.to(torch.int32)
    low_scale = s[:, 0:4] & 63
    low_min = s[:, 4:8] & 63
    high_scale = (s[:, 8:12] & 0x0F) | ((s[:, 0:4] >> 6) << 4)
    high_min = (s[:, 8:12] >> 4) | ((s[:, 4:8] >> 6) << 4)
    return torch.cat([low_scale, high_scale], dim=-1), torch.cat([low_min, high_min], dim=-1)


def _pack_scales(scale_q: torch.Tensor, min_q: torch.Tensor) -> torch.Tensor:
    # C stores into uint8_t, so out-of-range values wrap modulo 256 when the int32 result is cast to uint8.
    return torch.cat(
        [
            scale_q[:, :4] | ((scale_q[:, 4:] >> 4) << 6),
            min_q[:, :4] | ((min_q[:, 4:] >> 4) << 6),
            (scale_q[:, 4:] & 0x0F) | ((min_q[:, 4:] & 0x0F) << 4),
        ],
        dim=-1,
    ).to(torch.uint8)


def _fit_reference(blocks: torch.Tensor, params: KQuantParams) -> tuple[torch.Tensor, ...]:
    """``quantize_row_q{4,5}_K_ref``: unweighted search, scales quantized against the largest scale and min."""
    x = blocks.reshape(-1, SUB_BLOCK)
    sum_x2 = sequential_sum(x * x)
    # Torch's float32 sqrt on CPU is not correctly rounded; sqrt in float64 then rounding matches C's sqrtf.
    av_x = torch.sqrt(div_const(sum_x2, float(SUB_BLOCK)).double()).float().unsqueeze(-1)
    scale, neg_min, levels = make_qkx2_quants(
        x, av_x + x.abs(), params.level_max, params.ref_rmin, 0.1, params.ref_nstep
    )
    n = blocks.shape[0]
    scale, neg_min = scale.reshape(n, NUM_SUB_BLOCKS), neg_min.reshape(n, NUM_SUB_BLOCKS)

    # Start from +0 like the C loop (a plain clamp would keep -0.0, which changes the stored fp16 bytes).
    max_scale = torch.where(scale > 0, scale, torch.zeros_like(scale)).amax(dim=-1, keepdim=True)
    max_min = torch.where(neg_min > 0, neg_min, torch.zeros_like(neg_min)).amax(dim=-1, keepdim=True)
    zero = torch.zeros_like(max_scale)
    inv_scale = torch.where(max_scale > 0, _scale_ratio(max_scale), zero)
    inv_min = torch.where(max_min > 0, _scale_ratio(max_min), zero)
    scale_q = nearest_int(inv_scale * scale) & 0xFF
    min_q = nearest_int(inv_min * neg_min) & 0xFF
    scale_q, min_q = scale_q.clamp(max=_SCALE_MAX), min_q.clamp(max=_SCALE_MAX)
    d = div_const(max_scale, float(_SCALE_MAX))
    dmin = div_const(max_min, float(_SCALE_MAX))
    return scale_q, min_q, d, dmin, levels.reshape(n, NUM_SUB_BLOCKS, SUB_BLOCK)


def _scale_ratio(t: torch.Tensor) -> torch.Tensor:
    """``63.f / t`` for positive entries (others get ``t + 1`` as a harmless divisor)."""
    return torch.div(torch.full_like(t, float(_SCALE_MAX)), torch.where(t > 0, t, t + 1))


def _fit_importance(blocks: torch.Tensor, importance: torch.Tensor, params: KQuantParams) -> tuple[torch.Tensor, ...]:
    """``quantize_row_q{4,5}_K_impl``: importance-weighted search, scales quantized with ``make_qp_quants``."""
    n = blocks.shape[0]
    sum_x2 = sequential_sum(blocks * blocks)
    sigma2 = div_const(2 * sum_x2, float(BLOCK)).unsqueeze(-1)
    x = blocks.reshape(-1, SUB_BLOCK)
    weights = imatrix_weights(x, importance.reshape(-1, SUB_BLOCK), sigma2.expand(n, NUM_SUB_BLOCKS).reshape(-1, 1))
    sw = sequential_sum(weights).reshape(n, NUM_SUB_BLOCKS)
    scale, neg_min, levels = qkx_quants.make_qkx3_quants(x, weights, params.level_max, -0.9, 0.05, 36)

    d_block, ls = qkx_quants.make_qp_quants(scale.reshape(n, NUM_SUB_BLOCKS), sw, _SCALE_MAX)
    m_block, lm = qkx_quants.make_qp_quants(neg_min.reshape(n, NUM_SUB_BLOCKS), sw, _SCALE_MAX)
    if params.clamp_impl_scales:
        ls, lm = ls.clamp(max=_SCALE_MAX), lm.clamp(max=_SCALE_MAX)
    return ls, lm, d_block, m_block, levels.reshape(n, NUM_SUB_BLOCKS, SUB_BLOCK)


def encode_blocks(
    blocks: torch.Tensor, importance: torch.Tensor | None, params: KQuantParams
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode ``(N, 256)`` float32 blocks into ``(d_bytes, dmin_bytes, packed_scales, levels)``.

    ``levels`` is ``(N, 8, 32)`` uint8 with values in ``[0, level_max]``.
    """
    if importance is None:
        scale_q, min_q, d, dmin, levels = _fit_reference(blocks, params)
    else:
        scale_q, min_q, d, dmin, levels = _fit_importance(blocks, importance, params)

    packed_scales = _pack_scales(scale_q, min_q)
    d_bytes, dmin_bytes = fp16_to_bytes(d), fp16_to_bytes(dmin)
    # Re-quantize against the stored (rounded) scales; sub-blocks with a zero scale keep the search levels.
    scale_stored, min_stored = unpack_scales(packed_scales)
    step = bytes_to_fp16(d_bytes) * scale_stored.to(torch.float32)
    offset = bytes_to_fp16(dmin_bytes) * min_stored.to(torch.float32)
    has_scale = step != 0
    x = blocks.reshape(-1, NUM_SUB_BLOCKS, SUB_BLOCK)
    refit = nearest_int((x + offset.unsqueeze(-1)) / torch.where(has_scale, step, torch.ones_like(step)).unsqueeze(-1))
    levels = torch.where(has_scale.unsqueeze(-1), refit.clamp(0, params.level_max).float(), levels).to(torch.uint8)
    return d_bytes, dmin_bytes, packed_scales, levels


def encode_chunked(
    x: torch.Tensor, importance: torch.Tensor | None, params: KQuantParams
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """:func:`encode_blocks` over ``(..., K)`` input in chunks of blocks, results concatenated along dim 0 of ``(N, ...)``."""
    blocks = x.reshape(-1, BLOCK)
    imp = None if importance is None else importance.reshape(-1, BLOCK)
    per_chunk = max(1, qkx_quants.CHUNK_SUB_BLOCKS // NUM_SUB_BLOCKS)
    parts = [
        encode_blocks(b, None if imp is None else imp[i : i + per_chunk], params)
        for i, b in zip(range(0, blocks.shape[0], per_chunk), blocks.split(per_chunk), strict=True)
    ]
    d, dmin, scales, levels = (torch.cat(p, dim=0) for p in zip(*parts, strict=True))
    return d, dmin, scales, levels
