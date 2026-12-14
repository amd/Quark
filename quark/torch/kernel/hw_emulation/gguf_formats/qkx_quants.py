#
# Modifications copyright(c) 2026 Advanced Micro Devices,Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Copyright (c) 2023-2026 The ggml authors
# SPDX-License-Identifier: MIT
#
# Ported from ggml/src/ggml-quants.c of llama.cpp (https://github.com/ggml-org/llama.cpp).
#
"""Pure PyTorch ports of ggml's ``make_qkx2_quants``, ``make_qkx3_quants`` and ``make_qp_quants``.

Every function works on a batch of independent groups (rows of a 2-D tensor) and reproduces the float32 evaluation
order of the scalar C code, so the results are bit-identical to ``ggml-quants.c`` on CPU and CUDA.
"""

from __future__ import annotations

import torch

from quark.torch.kernel.hw_emulation.gguf_formats.base import sequential_sum

#: Sub-blocks of 32 weights processed at once; bounds the temporaries of the searches.
CHUNK_SUB_BLOCKS = 1 << 18

_MAGIC = 12582912.0
_GROUP_MAX_EPS = 1e-15
_QP_REFINE_TRIES = 5


def nearest_int(t: torch.Tensor) -> torch.Tensor:
    """ggml ``nearest_int`` (float magic-number rounding, including its behaviour on inf/NaN/huge values) as int32."""
    shifted = t + _MAGIC
    result = (shifted.view(torch.int32) & 0x007FFFFF) - 0x00400000
    # CPU NaNs (x86 and ARM default NaN) decode to 0, but CUDA's NaN payload differs; pin the CPU result.
    return torch.where(torch.isnan(shifted), torch.zeros_like(result), result)


def first_match(blocks: torch.Tensor, extreme: torch.Tensor) -> torch.Tensor:
    """The first element equal to ``extreme``: ggml keeps the first of tied values, which matters for -0.0 vs +0.0."""
    pos = torch.arange(blocks.shape[-1], device=blocks.device)
    first = torch.where(blocks == extreme, pos, blocks.shape[-1]).amin(dim=-1, keepdim=True)
    return blocks.gather(-1, first)


def div_const(t: torch.Tensor, c: float) -> torch.Tensor:
    """``t / c`` as a true division; a Python-scalar divisor becomes a multiply by 1/c on CUDA, which is not C's."""
    return torch.div(t, torch.full_like(t, c))


def const_div(c: float, t: torch.Tensor) -> torch.Tensor:
    """``c / t`` as a true division (see :func:`div_const`)."""
    return torch.div(torch.full_like(t, c), t)


def float32_value(t: torch.Tensor) -> float:
    """The value of a 0-d float32 tensor as a Python float: a float32 result used as a C ``float`` constant."""
    return float(t.item())


def float32_scalar(value: float) -> torch.Tensor:
    """``value`` rounded to a 0-d float32 tensor, so that arithmetic on it is done in float32 like C ``float``."""
    return torch.tensor(value, dtype=torch.float32)


def imatrix_weights(x: torch.Tensor, importance: torch.Tensor, sigma2: torch.Tensor) -> torch.Tensor:
    """``qw[l] * sqrtf(sigma2 + x[l]^2)``, the weighting of llama.cpp's imatrix paths."""
    # Torch's float32 sqrt on CPU is not correctly rounded; sqrt in float64 then rounding matches C's sqrtf.
    return importance * torch.sqrt((sigma2 + x * x).double()).float()


def _fit_min_scale(
    x: torch.Tensor,
    weights: torch.Tensor,
    nmax: int,
    rmin: float,
    rdelta: float,
    nstep: int,
    *,
    v3: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Shared body of ``make_qkx2_quants`` (``v3=False``) and ``make_qkx3_quants`` (``v3=True``), squared error only.

    ``x`` and ``weights`` are ``(M, n)``. Returns ``(scale (M,), neg_min (M,), levels (M, n) float)``.
    """
    n = x.shape[-1]
    min_val = first_match(x, x.amin(dim=-1, keepdim=True))
    min_val = torch.where(min_val > 0, torch.zeros_like(min_val), min_val)
    max_val = first_match(x, x.amax(dim=-1, keepdim=True))
    degenerate = (max_val <= min_val) if v3 else (max_val == min_val)
    ones = torch.ones_like(max_val)

    sum_w = weights[:, :1].clone()
    sum_x = weights[:, :1] * x[:, :1]
    for i in range(1, n):
        sum_w = sum_w + weights[:, i : i + 1]
        sum_x = sum_x + weights[:, i : i + 1] * x[:, i : i + 1]

    def weighted_error(scale: torch.Tensor, offset: torch.Tensor, levels: torch.Tensor) -> torch.Tensor:
        diff = (scale * levels + offset) - x
        return sequential_sum(weights * (diff * diff)).unsqueeze(-1)

    span = torch.where(degenerate, ones, max_val - min_val)
    iscale = const_div(float(nmax), span)
    scale = torch.div(ones, iscale)
    best_levels = nearest_int(iscale * (x - min_val)).clamp(0, nmax).float()
    best_error = weighted_error(scale, min_val, best_levels)
    best_min = min_val

    rmin_t, rdelta_t = float32_scalar(rmin), float32_scalar(rdelta)
    for step in range(nstep + 1):
        # Each float32 operation is rounded separately, like the C expression ``rmin + rdelta*is + nmax``.
        numerator = float32_value((rmin_t + rdelta_t * step) + float(nmax))
        # min changes whenever a step wins, and later steps are searched relative to the updated min.
        step_span = torch.where(degenerate, ones, max_val - best_min)
        v = const_div(numerator, step_span) * (x - best_min)
        if v3:
            # v can be inf or NaN once min approaches max, so C guards nearest_int.
            capped = torch.where(v < nmax, v, torch.full_like(v, float(nmax)))
            levels = torch.where(v > 0, nearest_int(capped), torch.zeros_like(v, dtype=torch.int32)).float()
        else:
            levels = nearest_int(v).clamp(0, nmax).float()

        weighted_levels = weights * levels
        sum_l = sequential_sum(weighted_levels).unsqueeze(-1)
        sum_l2 = sequential_sum(weighted_levels * levels).unsqueeze(-1)
        sum_xl = sequential_sum(weighted_levels * x).unsqueeze(-1)

        det = sum_w * sum_l2 - sum_l * sum_l
        valid = det > 0
        safe_det = torch.where(valid, det, ones)
        this_scale = (sum_w * sum_xl - sum_x * sum_l) / safe_det
        this_min = (sum_l2 * sum_x - sum_l * sum_xl) / safe_det
        clipped = this_min > 0
        this_scale = torch.where(clipped, sum_xl / sum_l2, this_scale)
        this_min = torch.where(clipped, torch.zeros_like(this_min), this_min)

        error = weighted_error(this_scale, this_min, levels)
        better = valid & (error < best_error)
        best_error = torch.where(better, error, best_error)
        scale = torch.where(better, this_scale, scale)
        best_min = torch.where(better, this_min, best_min)
        best_levels = torch.where(better, levels, best_levels)

    scale = torch.where(degenerate, torch.zeros_like(scale), scale)
    best_levels = torch.where(degenerate, torch.zeros_like(best_levels), best_levels)
    return scale[:, 0], -best_min[:, 0], best_levels


def make_qkx2_quants(
    x: torch.Tensor, weights: torch.Tensor, nmax: int, rmin: float, rdelta: float, nstep: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """ggml ``make_qkx2_quants`` (squared error) on ``(M, n)`` groups: ``(scale, neg_min, levels)``."""
    return _fit_min_scale(x, weights, nmax, rmin, rdelta, nstep, v3=False)


def make_qkx3_quants(
    x: torch.Tensor, weights: torch.Tensor, nmax: int, rmin: float, rdelta: float, nstep: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """ggml ``make_qkx3_quants`` (squared error, explicit weights) on ``(M, n)`` groups: ``(scale, neg_min, levels)``."""
    return _fit_min_scale(x, weights, nmax, rmin, rdelta, nstep, v3=True)


def make_qp_quants(x: torch.Tensor, weights: torch.Tensor, nmax: int) -> tuple[torch.Tensor, torch.Tensor]:
    """ggml ``make_qp_quants`` on ``(M, n)`` groups of non-negative values: ``(scale (M, 1), levels (M, n) int32)``.

    Levels are returned as the C ``uint8_t`` array holds them, i.e. wrapped modulo 256.
    """
    n = x.shape[-1]
    max_val = torch.clamp(x.amax(dim=-1, keepdim=True), min=0)
    all_zero = max_val < _GROUP_MAX_EPS
    ones = torch.ones_like(max_val)
    safe_max = torch.where(all_zero, ones, max_val)

    def squared_error(scale: torch.Tensor, levels: torch.Tensor) -> torch.Tensor:
        diff = x - scale * levels.float()
        return sequential_sum((weights * diff) * diff).unsqueeze(-1)

    iscale = const_div(float(nmax), safe_max)
    levels = nearest_int(iscale * x) & 0xFF
    best_mse = squared_error(torch.div(ones, iscale), levels)

    tenth = float32_scalar(0.1)
    for step in range(-4, 5):
        if step == 0:
            continue
        iscale_step = const_div(float32_value((tenth * step) + float(nmax)), safe_max)
        mse = squared_error(torch.div(ones, iscale_step), nearest_int(iscale_step * x).clamp(max=nmax))
        better = mse < best_mse
        best_mse = torch.where(better, mse, best_mse)
        iscale = torch.where(better, iscale_step, iscale)

    exact = nearest_int(iscale * x).clamp(max=nmax)
    wx = weights * x
    sumlx = sequential_sum(wx * exact.float()).unsqueeze(-1)
    suml2 = sequential_sum((weights * exact.float()) * exact.float()).unsqueeze(-1)
    levels = exact & 0xFF

    for _ in range(_QP_REFINE_TRIES):
        changed = torch.zeros_like(max_val, dtype=torch.bool)
        for i in range(n):
            xi, wi, wxi = x[:, i : i + 1], weights[:, i : i + 1], wx[:, i : i + 1]
            cur = levels[:, i : i + 1]
            slx = sumlx - wxi * cur.float()
            sl2 = suml2 - (wi * cur.float()) * cur.float()
            candidate = (slx > 0) & (sl2 > 0)
            new_l = nearest_int((xi * sl2) / torch.where(candidate, slx, ones)).clamp(max=nmax)
            new_slx = slx + wxi * new_l.float()
            new_sl2 = sl2 + (wi * new_l.float()) * new_l.float()
            accept = candidate & (new_l != cur) & ((new_slx * new_slx) * suml2 > (sumlx * sumlx) * new_sl2)
            levels[:, i : i + 1] = torch.where(accept, new_l & 0xFF, cur)
            sumlx = torch.where(accept, new_slx, sumlx)
            suml2 = torch.where(accept, new_sl2, suml2)
            changed = changed | accept
        # C stops after a try without changes; the next try would be identical, so this only saves time.
        if not bool(changed.any()):
            break

    scale = torch.where(suml2 > 0, sumlx / torch.where(suml2 > 0, suml2, ones), torch.zeros_like(suml2))
    scale = torch.where(all_zero, torch.zeros_like(scale), scale)
    levels = torch.where(all_zero, torch.zeros_like(levels), levels)
    return scale, levels


def fit_rows_imatrix(
    x: torch.Tensor, importance: torch.Tensor, level_max: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``make_qkx3_quants`` per 32-block of ``(R, K)`` rows with the ``quantize_row_q{4,5}_1_impl`` weighting.

    ``sigma2`` is the mean square of the whole row. Returns ``scale, neg_min`` of shape ``(R, K/32)`` and float
    ``levels`` of shape ``(R, K/32, 32)``.
    """
    rows, k = x.shape
    per_chunk = max(1, CHUNK_SUB_BLOCKS // (k // 32))
    scales, neg_mins, all_levels = [], [], []
    for xc, ic in zip(x.split(per_chunk), importance.split(per_chunk), strict=True):
        sigma2 = div_const(sequential_sum(xc * xc), float(k)).unsqueeze(-1)
        weights = imatrix_weights(xc, ic, sigma2)
        scale, neg_min, levels = make_qkx3_quants(
            xc.reshape(-1, 32), weights.reshape(-1, 32), level_max, -0.9, 0.05, 36
        )
        scales.append(scale.reshape(xc.shape[0], -1))
        neg_mins.append(neg_min.reshape(xc.shape[0], -1))
        all_levels.append(levels.reshape(xc.shape[0], -1, 32))
    return torch.cat(scales), torch.cat(neg_mins), torch.cat(all_levels)
