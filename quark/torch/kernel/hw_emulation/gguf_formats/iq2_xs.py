#
# Modifications copyright(c) 2026 Advanced Micro Devices,Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Copyright (c) 2023-2026 The ggml authors
# SPDX-License-Identifier: MIT
#
# Ported from ggml/src/ggml-quants.c and ggml/src/ggml-common.h of llama.cpp (https://github.com/ggml-org/llama.cpp),
# commit 7170cad4d02f7907517613931840cbb2367399a3.
#
"""GGML ``IQ2_XS``: port of ``quantize_row_iq2_xs_impl`` and ``dequantize_row_iq2_xs``."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from quark.torch.kernel.hw_emulation.gguf_formats.base import (
    GgufBlockFormat,
    bytes_to_fp16,
    fp16_to_bytes,
    sequential_sum,
)
from quark.torch.kernel.hw_emulation.gguf_formats.iq2_grid import get_iq2_decoded_points, get_iq2_grid
from quark.torch.kernel.hw_emulation.gguf_formats.qkx_quants import const_div, div_const, imatrix_weights, nearest_int

_GRID_SIZE = 512
# Weights of one group, encoded as one grid point plus its signs.
_GROUP = 8
# Weights of one sub-block, which has its own 4-bit scale (two groups).
_SUB_BLOCK = 16
_GROUPS_PER_SUB_BLOCK = _SUB_BLOCK // _GROUP
# ggml ``kMaxQ``: levels 0..2, i.e. grid values 1, 3, 5.
_K_MAX_Q = 3
_GROUP_MAX_EPS = 1e-15
# The scale search tries ``id = (2 * kMaxQ - 1 + is * 0.1f) / max`` for ``is`` in -9..9.
_SCALE_STEPS = range(-9, 10)
_SCALE_LEVEL_MAX = 15
# Super-blocks encoded at once; bounds the temporaries of the neighbour search.
_CHUNK_BLOCKS = 1 << 12
# Neighbour lists are padded to a multiple of this length and searched in buckets of equal padded length.
_NEIGHBOUR_BUCKET = 16


@dataclass(frozen=True)
class _GridTables:
    """The IQ2_XS codebook tables of :func:`get_iq2_grid` on the device of the input."""

    point_values: torch.Tensor
    point_levels: torch.Tensor
    pattern_to_point: torch.Tensor
    neighbour_offsets: torch.Tensor
    neighbour_counts: torch.Tensor
    neighbours: torch.Tensor


def _grid_tables(device: torch.device) -> _GridTables:
    grid = get_iq2_grid(_GRID_SIZE)
    return _GridTables(
        point_values=grid.points.to(device=device, dtype=torch.float32),
        point_levels=((grid.points - 1) // 2).to(device),
        pattern_to_point=grid.pattern_to_point.to(device),
        neighbour_offsets=grid.neighbour_offsets.to(device),
        neighbour_counts=grid.neighbour_counts.to(device),
        neighbours=grid.neighbours.to(device),
    )


def _float32_step_numerator(step: int) -> float:
    """``2*kMaxQ-1 + is*0.1f`` with every operation rounded to float32, as the C expression is evaluated."""
    tenth = torch.tensor(0.1, dtype=torch.float32)
    base = torch.tensor(float(2 * _K_MAX_Q - 1), dtype=torch.float32)
    return float((base + torch.tensor(float(step), dtype=torch.float32) * tenth).item())


def _best_neighbour(
    patterns: torch.Tensor, xval: torch.Tensor, waux: torch.Tensor, scale: torch.Tensor, tables: _GridTables
) -> torch.Tensor:
    """
    ggml ``iq2_find_best_neighbour`` for ``M`` groups whose level pattern is not a grid point.

    The neighbour lists have 1 to 292 entries. The groups are bucketed by list length rounded up to a multiple of
    ``_NEIGHBOUR_BUCKET``; in each bucket the lists are padded with an infinite distance and searched as one
    ``(groups, length)`` matrix. As in C, the first neighbour of the list with the strictly smallest weighted distance
    wins (``argmin`` returns the first minimal index).

    :param torch.Tensor patterns: ``(M,)`` int64 level pattern codes of the groups.
    :param torch.Tensor xval: ``(M, 8)`` float32 sign-folded weights.
    :param torch.Tensor waux: ``(M, 8)`` float32 distance weights.
    :param torch.Tensor scale: ``(M,)`` float32 scale of each group.
    :param _GridTables tables: The codebook tables.
    :return: ``(M,)`` int64 grid point index of each group.
    """
    counts = tables.neighbour_counts[patterns]
    offsets = tables.neighbour_offsets[patterns]
    buckets = (counts + _NEIGHBOUR_BUCKET - 1) // _NEIGHBOUR_BUCKET
    best_points = torch.empty_like(patterns)
    for bucket in torch.unique(buckets).tolist():
        members = torch.nonzero(buckets == bucket).squeeze(-1)
        length = bucket * _NEIGHBOUR_BUCKET
        member_counts = counts[members].unsqueeze(-1)
        position = torch.arange(length, device=patterns.device)
        valid = position < member_counts
        # Padding positions repeat the last neighbour of the list; their distance is replaced by infinity below.
        list_index = offsets[members].unsqueeze(-1) + torch.minimum(position, member_counts - 1)
        candidates = tables.neighbours[list_index]
        candidate_values = tables.point_values[candidates]
        member_scale = scale[members].unsqueeze(-1)
        member_xval = xval[members]
        member_waux = waux[members]
        distance = torch.zeros(candidates.shape, dtype=torch.float32, device=patterns.device)
        for i in range(_GROUP):
            diff = member_scale * candidate_values[..., i] - member_xval[:, i : i + 1]
            distance = distance + (member_waux[:, i : i + 1] * diff) * diff
        distance = torch.where(valid, distance, float("inf"))
        best_points[members] = candidates.gather(-1, distance.argmin(dim=-1, keepdim=True)).squeeze(-1)
    return best_points


def _pattern_codes(levels: torch.Tensor) -> torch.Tensor:
    """``(..., 8)`` levels -> ``(...,)`` int64 pattern codes ``sum(L[i] << 2*i)``."""
    shifts = torch.arange(0, 2 * _GROUP, 2, dtype=torch.int64, device=levels.device)
    return (levels.to(torch.int64) << shifts).sum(dim=-1)


def _snap_to_grid(
    xval: torch.Tensor, waux: torch.Tensor, inverse_scale: torch.Tensor, scale: torch.Tensor, tables: _GridTables
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Round ``G`` groups of 8 to levels with ``inverse_scale`` and replace patterns that are not grid points by their best
    neighbour at ``scale`` (the inner loop over ``k`` of ``quantize_row_iq2_xs_impl``).

    :param torch.Tensor xval: ``(G, 8)`` float32 sign-folded weights.
    :param torch.Tensor waux: ``(G, 8)`` float32 distance weights.
    :param torch.Tensor inverse_scale: ``(G, 1)`` float32 ``id`` used for rounding.
    :param torch.Tensor scale: ``(G,)`` float32 scale used by the neighbour search.
    :param _GridTables tables: The codebook tables.
    :return: ``(G, 8)`` int64 levels on the grid and ``(G,)`` bool telling which groups were already on the grid.
    """
    levels = nearest_int(0.5 * ((inverse_scale * xval) - 1.0)).clamp(0, _K_MAX_Q - 1).to(torch.int64)
    patterns = _pattern_codes(levels)
    on_grid = tables.pattern_to_point[patterns] >= 0
    off_grid = torch.nonzero(~on_grid).squeeze(-1)
    if off_grid.numel() > 0:
        points = _best_neighbour(patterns[off_grid], xval[off_grid], waux[off_grid], scale[off_grid], tables)
        levels[off_grid] = tables.point_levels[points]
    return levels, on_grid


def _weighted_sums(weight: torch.Tensor, xval: torch.Tensor, levels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``sumqx = sum(w*xval*q)`` and ``sumq2 = sum(w*q*q)`` with ``q = 2*L+1``, accumulated left to right in float32."""
    q = (2 * levels + 1).to(torch.float32)
    weighted_q = weight * q
    return sequential_sum((weight * xval) * q), sequential_sum(weighted_q * q)


def _encode_blocks(blocks: torch.Tensor, importance: torch.Tensor, tables: _GridTables) -> torch.Tensor:
    """Encode ``(N, 256)`` float32 super-blocks with their importance into ``(N, 74)`` uint8 ``block_iq2_xs``."""
    num_blocks, block_size = blocks.shape
    num_sub_blocks = block_size // _SUB_BLOCK
    device = blocks.device

    sigma2 = div_const(sequential_sum(blocks * blocks), float(block_size)).unsqueeze(-1)
    weight = imatrix_weights(blocks, importance, sigma2).reshape(-1, _SUB_BLOCK)
    # Torch's float32 CPU sqrt is not correctly rounded; float64 sqrt rounded to float32 equals C's sqrtf.
    waux = torch.sqrt(weight.double()).float()
    xb = blocks.reshape(-1, _SUB_BLOCK)
    num_rows = xb.shape[0]

    # Fold the signs: xval = |x|, with an even number of negative signs per group of 8 (the 8th sign is implied by
    # parity). An odd group flips the sign of its least important element (first index of the minimum of w*x*x).
    negative = xb < 0
    xval = torch.where(negative, -xb, xb)
    groups_negative = negative.reshape(-1, _GROUPS_PER_SUB_BLOCK, _GROUP)
    odd = (groups_negative.sum(dim=-1) % 2) == 1
    flip_cost = ((weight * xb) * xb).reshape(-1, _GROUPS_PER_SUB_BLOCK, _GROUP)
    position = torch.arange(_GROUP, device=device)
    cheapest = torch.where(flip_cost == flip_cost.amin(dim=-1, keepdim=True), position, _GROUP).amin(dim=-1)
    flip = odd.unsqueeze(-1) & (position == cheapest.unsqueeze(-1))
    xval = torch.where(flip.reshape(-1, _SUB_BLOCK), -xval, xval)
    sign_bits = (groups_negative ^ flip).to(torch.int64)
    block_signs = (sign_bits << position).sum(dim=-1) & 127

    max_value = xval.amax(dim=-1, keepdim=True)
    active = (max_value >= _GROUP_MAX_EPS)[:, 0]
    safe_max = torch.where(active.unsqueeze(-1), max_value, torch.ones_like(max_value))

    # Scale search over 19 candidate inverse scales; a candidate is kept only if it strictly improves sumqx^2/sumq2.
    scale = div_const(safe_max, float(2 * _K_MAX_Q - 1))[:, 0]
    best = torch.zeros_like(scale)
    levels = torch.zeros(num_rows, _SUB_BLOCK, dtype=torch.int64, device=device)
    is_on_grid = torch.ones(num_rows, _GROUPS_PER_SUB_BLOCK, dtype=torch.bool, device=device)
    xval_groups = xval.reshape(-1, _GROUP)
    waux_groups = waux.reshape(-1, _GROUP)
    for step in _SCALE_STEPS:
        inverse_scale = const_div(_float32_step_numerator(step), safe_max)
        this_scale = const_div(1.0, inverse_scale)
        group_inverse_scale = inverse_scale.repeat_interleave(_GROUPS_PER_SUB_BLOCK, dim=0)
        group_scale = this_scale.repeat_interleave(_GROUPS_PER_SUB_BLOCK, dim=0)[:, 0]
        candidate_levels, candidate_on_grid = _snap_to_grid(
            xval_groups, waux_groups, group_inverse_scale, group_scale, tables
        )
        candidate_levels = candidate_levels.reshape(-1, _SUB_BLOCK)
        sumqx, sumq2 = _weighted_sums(weight, xval, candidate_levels)
        better = (sumq2 > 0) & (sumqx * sumqx > best * sumq2)
        new_scale = sumqx / torch.where(better, sumq2, torch.ones_like(sumq2))
        scale = torch.where(better, new_scale, scale)
        best = torch.where(better, new_scale * sumqx, best)
        levels = torch.where(better.unsqueeze(-1), candidate_levels, levels)
        is_on_grid = torch.where(better.unsqueeze(-1), candidate_on_grid.reshape(-1, _GROUPS_PER_SUB_BLOCK), is_on_grid)

    # Re-snap only the groups that were off the grid at the best scale, then refit the scale.
    refit = active & (scale > 0) & ~is_on_grid.all(dim=-1)
    resnap_groups = torch.nonzero((~is_on_grid & refit.unsqueeze(-1)).reshape(-1)).squeeze(-1)
    if resnap_groups.numel() > 0:
        group_scale = scale.repeat_interleave(_GROUPS_PER_SUB_BLOCK)[resnap_groups]
        resnapped, _ = _snap_to_grid(
            xval_groups[resnap_groups],
            waux_groups[resnap_groups],
            const_div(1.0, group_scale).unsqueeze(-1),
            group_scale,
            tables,
        )
        levels = levels.reshape(-1, _GROUP).index_copy(0, resnap_groups, resnapped).reshape(-1, _SUB_BLOCK)
        sumqx, sumq2 = _weighted_sums(weight, xval, levels)
        update = refit & (sumq2 > 0)
        scale = torch.where(update, sumqx / torch.where(update, sumq2, torch.ones_like(sumq2)), scale)

    negative_scale = scale < 0
    scale = torch.where(negative_scale, -scale, scale)
    block_signs = torch.where(negative_scale.unsqueeze(-1), (~block_signs) & 127, block_signs)

    grid_index = tables.pattern_to_point[_pattern_codes(levels.reshape(-1, _GROUPS_PER_SUB_BLOCK, _GROUP))]
    q2 = torch.where(active.unsqueeze(-1), grid_index | (block_signs << 9), torch.zeros_like(grid_index))
    scales = torch.where(active, scale, torch.zeros_like(scale)).reshape(num_blocks, num_sub_blocks)

    # Super-block scale d = max_scale / 31 and 4-bit sub-block scales; all-zero super-blocks stay zero.
    max_scale = scales.amax(dim=-1, keepdim=True)
    nonzero_block = max_scale > 0
    d = torch.where(nonzero_block, div_const(max_scale, 31.0), torch.zeros_like(max_scale))
    inverse_d = const_div(1.0, torch.where(nonzero_block, d, torch.ones_like(d)))
    scale_levels = nearest_int(0.5 * ((inverse_d * scales) - 1.0)).clamp(0, _SCALE_LEVEL_MAX)
    scale_levels = torch.where(nonzero_block, scale_levels, torch.zeros_like(scale_levels))
    packed_scales = (scale_levels[:, 0::2] | (scale_levels[:, 1::2] << 4)).to(torch.uint8)

    q2 = torch.where(nonzero_block, q2.reshape(num_blocks, -1), torch.zeros_like(q2.reshape(num_blocks, -1)))
    qs = torch.stack([q2 & 0xFF, q2 >> 8], dim=-1).reshape(num_blocks, -1).to(torch.uint8)
    return torch.cat([fp16_to_bytes(d), qs, packed_scales], dim=-1)


class IQ2_XS(GgufBlockFormat):
    """
    GGML ``IQ2_XS``: 256 weights, fp16 super-scale, sixteen 4-bit sub-block scales, and per group of 8 weights a 9-bit
    index into a 512-point lattice codebook plus 7 sign bits (the 8th sign is the parity of the others).
    """

    name = "iq2_xs"
    block_size = 256
    type_size = 74
    supports_importance = True
    requires_importance = True

    def _quantize(self, x: torch.Tensor, importance: torch.Tensor | None) -> torch.Tensor:
        assert importance is not None, "IQ2_XS requires an importance vector; GgufBlockFormat.quantize checks it."
        lead = x.shape[:-1]
        blocks = x.reshape(-1, self.block_size)
        block_importance = importance.reshape(-1, self.block_size)
        tables = _grid_tables(x.device)
        encoded = [
            _encode_blocks(block_chunk, importance_chunk, tables)
            for block_chunk, importance_chunk in zip(
                blocks.split(_CHUNK_BLOCKS), block_importance.split(_CHUNK_BLOCKS), strict=True
            )
        ]
        return torch.cat(encoded, dim=0).reshape(*lead, -1)

    def _dequantize(self, packed: torch.Tensor) -> torch.Tensor:
        lead = packed.shape[:-1]
        blocks = packed.reshape(-1, self.type_size)
        num_groups = self.block_size // _GROUP
        d = bytes_to_fp16(blocks[:, :2])
        qs_bytes = blocks[:, 2 : 2 + 2 * num_groups].to(torch.int64)
        qs = qs_bytes[:, 0::2] | (qs_bytes[:, 1::2] << 8)
        scale_bytes = blocks[:, 2 + 2 * num_groups :].to(torch.int64)

        sub_block = torch.arange(self.block_size // _SUB_BLOCK, device=packed.device)
        scale_levels = (scale_bytes[:, sub_block // 2] >> (4 * (sub_block % 2))) & 0xF
        db = (d * (0.5 + scale_levels.to(torch.float32))) * 0.25

        # ggml ``ksigns_iq2xs``: the 7 stored sign bits plus their parity as the 8th bit.
        signs7 = qs >> 9
        bit = torch.arange(_GROUP, device=packed.device)
        parity = ((signs7.unsqueeze(-1) >> bit[:-1]) & 1).sum(dim=-1) & 1
        signs = signs7 | (parity << 7)
        negative = ((signs.unsqueeze(-1) >> bit) & 1) == 1

        decoded_points = get_iq2_decoded_points(_GRID_SIZE).to(packed.device)
        grid = decoded_points[qs & 511]
        group_scale = db.repeat_interleave(_GROUPS_PER_SUB_BLOCK, dim=-1).unsqueeze(-1)
        values = group_scale * grid
        return torch.where(negative, -values, values).reshape(*lead, -1)
