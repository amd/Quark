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
"""GGML ``IQ2_XXS``: 2.0625 bits per weight, groups of 8 weights encoded as a point of a 256-entry lattice codebook."""

from __future__ import annotations

import torch

from quark.torch.kernel.hw_emulation.gguf_formats.base import (
    GgufBlockFormat,
    bytes_to_fp16,
    fp16_to_bytes,
    sequential_sum,
)
from quark.torch.kernel.hw_emulation.gguf_formats.iq2_grid import Iq2Grid, get_iq2_decoded_points, get_iq2_grid
from quark.torch.kernel.hw_emulation.gguf_formats.qkx_quants import (
    const_div,
    div_const,
    float32_scalar,
    float32_value,
    imatrix_weights,
    make_qp_quants,
    nearest_int,
)

_GRID_SIZE = 256
_SUB_BLOCK = 32
_GROUP = 8
_GROUPS_PER_SUB_BLOCK = _SUB_BLOCK // _GROUP
# ggml ``kMaxQ``: the levels of a value are 0 .. kMaxQ - 1.
_K_MAX_Q = 3
_GROUP_MAX_EPS = 1e-15
_SCALE_SEARCH_STEPS = 6
# Super-blocks encoded at once; bounds the temporaries of the scale search.
_CHUNK_BLOCKS = 1 << 13
# Neighbour lists are searched in buckets of similar length, each list padded to the width of its bucket.
_NEIGHBOUR_BUCKET_WIDTHS = (4, 8, 12, 16, 24, 32, 48, 64, 96, 128)


class _DeviceGrid:
    """The tables of :class:`Iq2Grid` needed by the encoder, on the device of the input."""

    def __init__(self, grid: Iq2Grid, device: torch.device) -> None:
        self.points = grid.points.to(device=device, dtype=torch.float32)
        self.pattern_to_point = grid.pattern_to_point.to(device)
        self.neighbour_offsets = grid.neighbour_offsets.to(device)
        self.neighbour_counts = grid.neighbour_counts.to(device)
        self.neighbours = grid.neighbours.to(device)
        self.level_shifts = 2 * torch.arange(_GROUP, dtype=torch.int64, device=device)
        # Values 2 * l + 1 of the levels, and for every point the index ``3 * i + l`` of the level of its element i.
        self.level_values = torch.tensor([1.0, 3.0, 5.0], device=device)
        point_levels = (grid.points - 1) // 2
        self.term_index = (3 * torch.arange(_GROUP, dtype=torch.int64, device=point_levels.device) + point_levels).to(
            device
        )
        # Widths of the buckets of the neighbour search; the last one holds the longest list of the grid.
        longest = int(grid.neighbour_counts.max())
        self.bucket_widths = [width for width in _NEIGHBOUR_BUCKET_WIDTHS if width < longest] + [longest]


def _best_neighbours(
    patterns: torch.Tensor, xval: torch.Tensor, waux: torch.Tensor, scale: torch.Tensor, grid: _DeviceGrid
) -> torch.Tensor:
    """
    Port of ggml ``iq2_find_best_neighbour`` for a batch of off-grid groups.

    Every group scans its neighbour list in order and keeps the first point with the strictly smallest weighted squared
    distance ``sum(waux * (scale * q - xval)^2)``, accumulated left to right in float32. The groups are bucketed by the
    length of their list; in a bucket all lists are padded to the same width and searched at once, the C scan result
    being the first position whose distance equals the minimum.

    :param torch.Tensor patterns: ``(M,)`` level pattern codes, none of them a point of the grid.
    :param torch.Tensor xval: ``(M, 8)`` absolute values of the group (with the sign-parity fix applied).
    :param torch.Tensor waux: ``(M, 8)`` square roots of the search weights.
    :param torch.Tensor scale: ``(M, 1)`` scale tried for each group.
    :param _DeviceGrid grid: The codebook tables.
    :return: ``(M,)`` int64 point index of the best neighbour of each group.
    :rtype: torch.Tensor
    """
    counts = grid.neighbour_counts[patterns]
    offsets = grid.neighbour_offsets[patterns]
    # An element has 3 possible values q = 1, 3, 5, hence 3 possible terms ``waux * diff * diff``: compute them once
    # per group with the C operations, then gather them for every candidate point. Shape (M, 8 * 3).
    diff = scale.unsqueeze(-1) * grid.level_values - xval.unsqueeze(-1)
    terms = ((waux.unsqueeze(-1) * diff) * diff).reshape(patterns.shape[0], -1)
    result = torch.empty_like(patterns)
    lower = 0
    for width in grid.bucket_widths:
        members = torch.nonzero((counts > lower) & (counts <= width)).squeeze(-1)
        lower = width
        if members.numel() == 0:
            continue
        # Layout (width, members): the reductions over the list run over the outer dimension.
        position = torch.arange(width, device=patterns.device).unsqueeze(-1)
        valid = position < counts[members]
        slot = offsets[members] + torch.where(valid, position, 0)
        candidate = grid.neighbours[slot]

        term_index = grid.term_index[candidate]
        candidate_terms = terms[members].unsqueeze(0).expand(width, -1, -1).gather(-1, term_index)
        distance = sequential_sum(candidate_terms)
        # Padding never wins, and C never selects a NaN distance (``d2 < best_d2`` is false).
        distance = torch.where(valid & ~torch.isnan(distance), distance, float("inf"))
        # ``torch.min`` returns the index of the first minimal value, like the strict ``<`` of the C scan.
        first_minimum = distance.min(dim=0, keepdim=True).indices
        result[members] = candidate.gather(0, first_minimum).squeeze(0)
    return result


def _grid_points(
    xval: torch.Tensor, waux: torch.Tensor, scale: torch.Tensor, inverse_scale: torch.Tensor, grid: _DeviceGrid
) -> torch.Tensor:
    """
    Round every group of 8 to levels ``nearest_int(0.5f * (id * xval - 1))`` clamped to ``0 .. kMaxQ - 1`` and map it
    to a grid point, searching the neighbours of the patterns that are not on the grid.

    :param torch.Tensor xval: ``(S, 32)`` absolute values of the sub-blocks.
    :param torch.Tensor waux: ``(S, 32)`` square roots of the search weights.
    :param torch.Tensor scale: ``(S, 1)`` scale used by the neighbour search.
    :param torch.Tensor inverse_scale: ``(S, 1)`` inverse scale used for the rounding.
    :param _DeviceGrid grid: The codebook tables.
    :return: ``(S, 4)`` int64 point index of each group.
    :rtype: torch.Tensor
    """
    levels = nearest_int(0.5 * (inverse_scale * xval - 1.0)).clamp(0, _K_MAX_Q - 1).to(torch.int64)
    patterns = (levels.reshape(-1, _GROUP) << grid.level_shifts).sum(-1)
    points = grid.pattern_to_point[patterns]
    off_grid = torch.nonzero(points < 0).squeeze(-1)
    if off_grid.numel() > 0:
        group_scale = scale.expand(-1, _GROUPS_PER_SUB_BLOCK).reshape(-1, 1)
        points[off_grid] = _best_neighbours(
            patterns[off_grid],
            xval.reshape(-1, _GROUP)[off_grid],
            waux.reshape(-1, _GROUP)[off_grid],
            group_scale[off_grid],
            grid,
        )
    return points.reshape(-1, _GROUPS_PER_SUB_BLOCK)


def _fit(xval: torch.Tensor, weight: torch.Tensor, points: torch.Tensor, grid: _DeviceGrid) -> tuple[torch.Tensor, ...]:
    """``sumqx = sum(w * xval * q)`` and ``sumq2 = sum(w * q * q)`` over the 32 values, ``q = 2 * L + 1``."""
    q = grid.points[points].reshape(xval.shape)
    sumqx = sequential_sum((weight * xval) * q).unsqueeze(-1)
    sumq2 = sequential_sum((weight * q) * q).unsqueeze(-1)
    return sumqx, sumq2


def _apply_sign_parity(xb: torch.Tensor, weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Split the groups of 8 into absolute values and sign bits, making the number of negative values even.

    When a group has an odd number of negative values, the value of smallest ``weight * x * x`` (first one on ties) has
    its sign flipped, i.e. its absolute value is negated, as in ggml. Only 7 sign bits are stored; the decoder restores
    the eighth from the parity.

    :param torch.Tensor xb: ``(S, 32)`` weights.
    :param torch.Tensor weight: ``(S, 32)`` search weights.
    :return: ``xval`` of shape ``(S, 32)`` and the stored 7-bit signs of shape ``(S, 4)`` int64.
    :rtype: tuple[torch.Tensor, torch.Tensor]
    """
    xg = xb.reshape(-1, _GROUP)
    negative = xg < 0
    xval = torch.where(negative, -xg, xg)
    bits = 1 << torch.arange(_GROUP, dtype=torch.int64, device=xb.device)
    signs = (negative.to(torch.int64) * bits).sum(-1)

    odd = (negative.sum(-1) % 2) == 1
    energy = (weight.reshape(-1, _GROUP) * xg) * xg
    # ``torch.min`` returns the index of the first minimal value, like the strict ``<`` of the C scan.
    imin = energy.min(dim=-1).indices
    positions = torch.arange(_GROUP, device=xb.device)
    flip = odd.unsqueeze(-1) & (positions == imin.unsqueeze(-1))
    xval = torch.where(flip, -xval, xval)
    signs = torch.where(odd, signs ^ (1 << imin), signs)
    return xval.reshape(xb.shape), (signs & 127).reshape(-1, _GROUPS_PER_SUB_BLOCK)


def _quantize_blocks(xbl: torch.Tensor, importance: torch.Tensor, grid: _DeviceGrid) -> torch.Tensor:
    """Port of ggml ``quantize_row_iq2_xxs_impl`` on ``(N, 256)`` super-blocks; returns ``(N, 66)`` uint8."""
    n = xbl.shape[0]
    sigma2 = div_const(sequential_sum(xbl * xbl), float(xbl.shape[-1])).unsqueeze(-1)
    weight = imatrix_weights(xbl, importance, sigma2).reshape(-1, _SUB_BLOCK)
    xb = xbl.reshape(-1, _SUB_BLOCK)
    # C ``sqrtf``: torch's float32 sqrt is not correctly rounded on every device, float64 rounded to float32 is.
    waux = torch.sqrt(weight.double()).float()
    xval, block_signs = _apply_sign_parity(xb, weight)

    max_xval = xval.amax(dim=-1, keepdim=True)
    scale, _ = make_qp_quants(xval, weight, _K_MAX_Q + 1)
    eff_max = scale * float(_K_MAX_Q)
    skipped = (max_xval < _GROUP_MAX_EPS) | (eff_max <= 0)
    ones = torch.ones_like(eff_max)
    safe_eff_max = torch.where(skipped, ones, eff_max)

    # Search the scale around the one of make_qp_quants; a candidate wins only if strictly better.
    best = torch.zeros_like(scale)
    best_points = torch.zeros(xb.shape[0], _GROUPS_PER_SUB_BLOCK, dtype=torch.int64, device=xb.device)
    tenth = float32_scalar(0.1)
    for step in range(-_SCALE_SEARCH_STEPS, _SCALE_SEARCH_STEPS + 1):
        # Float32 ``2*kMaxQ-1 + is*0.1f`` (the int 5 converted to float), then divided by eff_max.
        inverse_scale = const_div(float32_value((tenth * step) + float(2 * _K_MAX_Q - 1)), safe_eff_max)
        this_scale = torch.div(ones, inverse_scale)
        points = _grid_points(xval, waux, this_scale, inverse_scale, grid)
        sumqx, sumq2 = _fit(xval, weight, points, grid)
        better = (sumq2 > 0) & (sumqx * sumqx > best * sumq2)
        new_scale = sumqx / torch.where(better, sumq2, ones)
        scale = torch.where(better, new_scale, scale)
        best = torch.where(better, new_scale * sumqx, best)
        best_points = torch.where(better, points, best_points)

    # Re-round with the winning scale and refit it.
    positive = scale > 0
    safe_scale = torch.where(positive, scale, ones)
    final_points = _grid_points(xval, waux, safe_scale, torch.div(ones, safe_scale), grid)
    best_points = torch.where(positive, final_points, best_points)
    sumqx, sumq2 = _fit(xval, weight, best_points, grid)
    refit = positive & (sumq2 > 0)
    scale = torch.where(refit, sumqx / torch.where(refit, sumq2, ones), scale)

    # ggml flips a negative scale and the signs with it (cannot happen with a non-negative importance).
    negative_scale = scale < 0
    scale = torch.where(negative_scale, -scale, scale)
    block_signs = torch.where(negative_scale, (~block_signs) & 127, block_signs)

    scale = torch.where(skipped, torch.zeros_like(scale), scale).reshape(n, -1)
    best_points = torch.where(skipped, torch.zeros_like(best_points), best_points).reshape(n, -1, 4)
    block_signs = torch.where(skipped, torch.zeros_like(block_signs), block_signs).reshape(n, -1, 4)

    max_scale = scale.amax(dim=-1, keepdim=True).clamp(min=0)
    empty = max_scale == 0
    d = div_const(max_scale, 31.0)
    inverse_d = const_div(1.0, torch.where(empty, torch.ones_like(d), d))
    block_scales = nearest_int(0.5 * (inverse_d * scale - 1.0)).clamp(0, 15).to(torch.int64)

    # Two little-endian uint32 per sub-block: the 4 grid indices, then 4 x 7 sign bits and the 4-bit scale.
    sign_shifts = 7 * torch.arange(4, dtype=torch.int64, device=xbl.device)
    high_word = (block_signs << sign_shifts).sum(-1) | (block_scales << 28)
    byte_shifts = 8 * torch.arange(4, dtype=torch.int64, device=xbl.device)
    high_bytes = (high_word.unsqueeze(-1) >> byte_shifts) & 0xFF
    qs = torch.cat([best_points, high_bytes], dim=-1).reshape(n, -1)
    qs = torch.where(empty, torch.zeros_like(qs), qs).to(torch.uint8)
    d = torch.where(empty, torch.zeros_like(d), d)
    return torch.cat([fp16_to_bytes(d), qs], dim=-1)


class IQ2_XXS(GgufBlockFormat):
    """GGML ``IQ2_XXS``: 256 weights, fp16 super-scale, per 32 weights a 4-bit scale, 4 grid indices, 4 x 7 signs."""

    name = "iq2_xxs"
    block_size = 256
    type_size = 66
    supports_importance = True
    requires_importance = True

    def _quantize(self, x: torch.Tensor, importance: torch.Tensor | None) -> torch.Tensor:
        # `quantize` rejects a missing importance (``requires_importance``).
        assert importance is not None
        lead = x.shape[:-1]
        blocks = x.reshape(-1, self.block_size)
        weights = importance.reshape(-1, self.block_size)
        grid = _DeviceGrid(get_iq2_grid(_GRID_SIZE), x.device)
        encoded = [
            _quantize_blocks(block_chunk, importance_chunk, grid)
            for block_chunk, importance_chunk in zip(
                blocks.split(_CHUNK_BLOCKS), weights.split(_CHUNK_BLOCKS), strict=True
            )
        ]
        return torch.cat(encoded).reshape(*lead, -1)

    def _dequantize(self, packed: torch.Tensor) -> torch.Tensor:
        lead = packed.shape[:-1]
        blocks = packed.reshape(-1, self.type_size)
        d = bytes_to_fp16(blocks[:, :2])
        qs = blocks[:, 2:].reshape(-1, self.block_size // _SUB_BLOCK, 8).to(torch.int64)
        grid_index = qs[..., :4]
        byte_shifts = 8 * torch.arange(4, dtype=torch.int64, device=packed.device)
        high_word = (qs[..., 4:] << byte_shifts).sum(-1)

        # db = d * (0.5f + (aux32[1] >> 28)) * 0.25f
        db = (d * (0.5 + (high_word >> 28).to(torch.float32))) * 0.25
        signs = (high_word.unsqueeze(-1) >> (7 * torch.arange(4, device=packed.device))) & 127
        # ggml ``ksigns_iq2xs``: the eighth sign bit makes the number of negative values even.
        parity = signs.clone()
        for shift in (4, 2, 1):
            parity = parity ^ (parity >> shift)
        signs = signs | ((parity & 1) << 7)
        negative = ((signs.unsqueeze(-1) >> torch.arange(_GROUP, device=packed.device)) & 1).bool()

        decoded_points = get_iq2_decoded_points(_GRID_SIZE).to(packed.device)
        values = db.unsqueeze(-1).unsqueeze(-1) * decoded_points[grid_index]
        values = torch.where(negative, -values, values)
        return values.reshape(*lead, -1)
