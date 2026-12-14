#
# Modifications copyright(c) 2026 Advanced Micro Devices,Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Copyright (c) 2023-2026 The ggml authors
# SPDX-License-Identifier: MIT
#
# Ported from ggml/src/ggml-quants.c of llama.cpp (https://github.com/ggml-org/llama.cpp),
# commit 7170cad4d02f7907517613931840cbb2367399a3.
#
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
    nearest_int,
)

_GRID_SIZE = 1024
# Weights sharing one 4-bit scale, and weights sharing one grid point (and one byte of sign bits).
_GROUP = 16
_HALF = 8
_GROUPS_PER_BLOCK = 16
# ggml `kMaxQ`: levels 0..2, values 2 * l + 1.
_K_MAX_Q = 3
_GROUP_MAX_EPS_IQ2_S = 1e-8
_SCALE_STEPS = range(-9, 10)
_MAX_SCALE_LEVEL = 31.0
_STORED_D_FACTOR = 0.9875
# Super-blocks encoded at once; bounds the neighbour-search temporaries (up to 70 candidates per group of 8).
_CHUNK_BLOCKS = 1 << 12


class IQ2_S(GgufBlockFormat):
    """GGML ``IQ2_S``: 256 weights as 16 groups of 16 with 4-bit scales; every 8 weights are one point of a
    1024-entry lattice codebook (10-bit index) plus 8 free sign bits."""

    name = "iq2_s"
    block_size = 256
    type_size = 82
    supports_importance = True
    requires_importance = False

    def _quantize(self, x: torch.Tensor, importance: torch.Tensor | None) -> torch.Tensor:
        lead = x.shape[:-1]
        blocks = x.reshape(-1, self.block_size)
        weights = None if importance is None else importance.reshape(-1, self.block_size)
        grid = _grid_on_device(x.device)
        chunks = []
        for start in range(0, blocks.shape[0], _CHUNK_BLOCKS):
            stop = start + _CHUNK_BLOCKS
            chunk_weights = None if weights is None else weights[start:stop]
            chunks.append(_encode_blocks(blocks[start:stop], chunk_weights, grid))
        return torch.cat(chunks, dim=0).reshape(*lead, -1)

    def _dequantize(self, packed: torch.Tensor) -> torch.Tensor:
        lead = packed.shape[:-1]
        blocks = packed.reshape(-1, self.type_size)
        num_blocks = blocks.shape[0]
        d = bytes_to_fp16(blocks[:, :2])
        qs = blocks[:, 2:34].to(torch.int64)
        signs = blocks[:, 34:66].to(torch.int64)
        qh = blocks[:, 66:74].to(torch.int64)
        scales = blocks[:, 74:82].to(torch.int64)

        nibbles = torch.stack([scales & 0xF, scales >> 4], dim=-1).reshape(num_blocks, _GROUPS_PER_BLOCK)
        # db = d * (0.5f + nibble) * 0.25f, one scale per group of 16, i.e. per pair of grid points.
        db = (d * (nibbles.to(torch.float32) + 0.5)) * 0.25
        dl = db.repeat_interleave(2, dim=-1).unsqueeze(-1)

        point_position = torch.arange(qs.shape[-1], device=packed.device)
        high_bits = (qh[:, point_position // 4] >> (2 * (point_position % 4))) & 0x3
        grid_index = qs | (high_bits << 8)
        decoded_points = get_iq2_decoded_points(_GRID_SIZE).to(packed.device)
        grid_values = decoded_points[grid_index]

        bit_shifts = torch.arange(_HALF, device=packed.device)
        negative = ((signs.unsqueeze(-1) >> bit_shifts) & 1).bool()
        sign = 1.0 - 2.0 * negative.to(torch.float32)
        return ((dl * grid_values) * sign).reshape(*lead, -1)


def _grid_on_device(device: torch.device) -> Iq2Grid:
    grid = get_iq2_grid(_GRID_SIZE)
    return Iq2Grid(
        points=grid.points.to(device),
        decoded_points=grid.decoded_points.to(device),
        pattern_to_point=grid.pattern_to_point.to(device),
        neighbour_offsets=grid.neighbour_offsets.to(device),
        neighbour_counts=grid.neighbour_counts.to(device),
        neighbours=grid.neighbours.to(device),
    )


def _pattern_codes(levels: torch.Tensor) -> torch.Tensor:
    """``(M, 8)`` levels -> ``(M,)`` ggml pattern code ``u = sum(l[i] << 2 * i)``."""
    shifts = 2 * torch.arange(_HALF, device=levels.device)
    return (levels.to(torch.int64) << shifts).sum(dim=-1)


def _best_neighbour(
    xval: torch.Tensor, waux: torch.Tensor, scale: torch.Tensor, codes: torch.Tensor, grid: Iq2Grid
) -> torch.Tensor:
    """ggml ``iq2_find_best_neighbour`` for ``M`` groups of 8: the levels ``(M, 8)`` of the first neighbour of the
    off-grid pattern ``codes`` with the strictly smallest weighted distance to ``xval / scale``."""
    device = codes.device
    num_groups = codes.shape[0]
    offsets = grid.neighbour_offsets[codes]
    counts = grid.neighbour_counts[codes]
    # The lists have 1 to 70 entries; they are evaluated flattened (one row per candidate) instead of padded.
    owner = torch.repeat_interleave(torch.arange(num_groups, device=device), counts)
    list_start = torch.cumsum(counts, dim=0) - counts
    position = torch.arange(owner.shape[0], device=device) - list_start[owner]
    candidates = grid.neighbours[offsets[owner] + position]

    candidate_values = grid.points[candidates].to(torch.float32)
    candidate_x, candidate_w, candidate_scale = xval[owner], waux[owner], scale[owner]
    distance = torch.zeros(owner.shape, dtype=torch.float32, device=device)
    for i in range(_HALF):
        diff = candidate_scale * candidate_values[:, i] - candidate_x[:, i]
        distance = distance + (candidate_w[:, i] * diff) * diff

    # The scan keeps the first candidate of strictly smallest distance.
    min_distance = torch.full((num_groups,), float("inf"), dtype=torch.float32, device=device)
    min_distance = min_distance.scatter_reduce(0, owner, distance, reduce="amin")
    if not bool((min_distance < torch.finfo(torch.float32).max).all()):
        # ggml starts from FLT_MAX and aborts with GGML_ASSERT(grid_index >= 0) when no distance is below it.
        raise ValueError(
            "iq2_s: no grid neighbour at a finite weighted distance, where llama.cpp aborts; this happens with a "
            "negative importance (its square root is NaN)."
        )
    beyond_list = torch.full_like(position, int(counts.max()))
    min_position = torch.where(distance == min_distance[owner], position, beyond_list)
    first = beyond_list[:num_groups].scatter_reduce(0, owner, min_position, reduce="amin")
    best_point = grid.neighbours[offsets + first]
    return (grid.points[best_point] - 1) // 2


def _round_to_grid(
    xval: torch.Tensor,
    waux: torch.Tensor,
    inverse_scale: torch.Tensor,
    neighbour_scale: torch.Tensor,
    grid: Iq2Grid,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Levels of every group of 16 ``(G, 16)`` rounded with ``inverse_scale`` and, for each half that is not a grid
    point, replaced by its best neighbour at ``neighbour_scale``; also whether each half ``(G, 2)`` was on the grid."""
    levels = nearest_int(0.5 * (inverse_scale.unsqueeze(-1) * xval - 1)).clamp(0, _K_MAX_Q - 1).to(torch.int64)
    half_levels = levels.reshape(-1, _HALF)
    codes = _pattern_codes(half_levels)
    off_grid = grid.pattern_to_point[codes] < 0
    off_index = torch.nonzero(off_grid).squeeze(-1)
    if off_index.numel() > 0:
        group_index = off_index // 2
        half_levels = half_levels.clone()
        half_levels[off_index] = _best_neighbour(
            xval.reshape(-1, _HALF)[off_index],
            waux.reshape(-1, _HALF)[off_index],
            neighbour_scale[group_index],
            codes[off_index],
            grid,
        )
    return half_levels.reshape(-1, _GROUP), ~off_grid.reshape(-1, 2)


def _weighted_sums(xval: torch.Tensor, weight: torch.Tensor, levels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``sumqx = sum(w * x * q)`` and ``sumq2 = sum(w * q * q)`` with ``q = 2 * l + 1``, accumulated like ggml."""
    q = (2 * levels + 1).to(torch.float32)
    return sequential_sum((weight * xval) * q), sequential_sum((weight * q) * q)


def _encode_blocks(blocks: torch.Tensor, importance: torch.Tensor | None, grid: Iq2Grid) -> torch.Tensor:
    """Port of ggml ``quantize_row_iq2_s_impl`` for ``(N, 256)`` blocks: returns ``(N, 82)`` ``block_iq2_s`` bytes."""
    num_blocks = blocks.shape[0]
    device = blocks.device
    sumx2 = sequential_sum(blocks * blocks)
    sigma2 = div_const(2 * sumx2, float(blocks.shape[-1])).reshape(num_blocks, 1, 1)
    xb = blocks.reshape(num_blocks, _GROUPS_PER_BLOCK, _GROUP)
    if importance is None:
        weight = 0.25 * sigma2 + xb * xb
    else:
        weight = imatrix_weights(xb, importance.reshape(xb.shape), sigma2)
    weight = weight.reshape(-1, _GROUP)
    # C sqrtf: float64 sqrt rounded to float32 (torch's float32 CPU sqrt is not correctly rounded).
    waux = torch.sqrt(weight.double()).float()

    xg = xb.reshape(-1, _GROUP)
    negative = xg < 0
    xval = torch.where(negative, -xg, xg)
    group_max = xval.amax(dim=-1)
    active = ~(group_max < float32_scalar(_GROUP_MAX_EPS_IQ2_S).to(device))
    ones = torch.ones_like(group_max)
    safe_max = torch.where(active, group_max, ones)

    # Search the scale (2*kMaxQ - 1 + is*0.1f) / max over 19 steps, keeping the best weighted fit.
    best = torch.zeros_like(group_max)
    scale = div_const(safe_max, float(2 * _K_MAX_Q - 1))
    levels = torch.zeros(xval.shape, dtype=torch.int64, device=device)
    on_grid = torch.ones((xval.shape[0], 2), dtype=torch.bool, device=device)
    for step in _SCALE_STEPS:
        numerator = float32_value(
            float32_scalar(float(2 * _K_MAX_Q - 1)) + float32_scalar(float(step)) * float32_scalar(0.1)
        )
        inverse_scale = const_div(numerator, safe_max)
        this_scale = const_div(1.0, inverse_scale)
        step_levels, step_on_grid = _round_to_grid(xval, waux, inverse_scale, this_scale, grid)
        sumqx, sumq2 = _weighted_sums(xval, weight, step_levels)
        positive = sumq2 > 0
        accept = positive & (sumqx * sumqx > best * sumq2)
        step_scale = sumqx / torch.where(positive, sumq2, ones)
        scale = torch.where(accept, step_scale, scale)
        best = torch.where(accept, step_scale * sumqx, best)
        levels = torch.where(accept.unsqueeze(-1), step_levels, levels)
        on_grid = torch.where(accept.unsqueeze(-1), step_on_grid, on_grid)

    # Halves of the best fit that needed a neighbour are rounded again at the final scale, then the scale is refit.
    refit = (~on_grid).any(dim=-1) & (scale > 0)
    safe_scale = torch.where(refit, scale, ones)
    refit_levels, _ = _round_to_grid(xval, waux, const_div(1.0, safe_scale), safe_scale, grid)
    redo_half = (refit.unsqueeze(-1) & ~on_grid).repeat_interleave(_HALF, dim=-1)
    levels = torch.where(redo_half, refit_levels, levels)
    sumqx, sumq2 = _weighted_sums(xval, weight, levels)
    positive = sumq2 > 0
    scale = torch.where(refit & positive, sumqx / torch.where(positive, sumq2, ones), scale)

    # Defensive branch of ggml (only reachable with negative importance): flip the scale sign into the sign bits.
    flipped = scale < 0
    scale = torch.where(flipped, -scale, scale)
    negative = negative ^ flipped.unsqueeze(-1)

    grid_index = grid.pattern_to_point[_pattern_codes(levels.reshape(-1, _HALF))].reshape(-1, 2)
    bit_shifts = torch.arange(_HALF, device=device)
    block_signs = (negative.reshape(-1, 2, _HALF).to(torch.int64) << bit_shifts).sum(dim=-1)
    # Groups below the epsilon are skipped by ggml: scale, grid index and signs stay zero.
    scale = torch.where(active, scale, torch.zeros_like(scale))
    grid_index = torch.where(active.unsqueeze(-1), grid_index, torch.zeros_like(grid_index))
    block_signs = torch.where(active.unsqueeze(-1), block_signs, torch.zeros_like(block_signs))

    scales = scale.reshape(num_blocks, _GROUPS_PER_BLOCK)
    max_scale = scales.amax(dim=-1, keepdim=True)
    has_scale = max_scale != 0
    d = torch.where(has_scale, div_const(max_scale, _MAX_SCALE_LEVEL), torch.zeros_like(max_scale))
    stored_d = d * torch.full_like(d, _STORED_D_FACTOR)
    inverse_d = const_div(1.0, torch.where(has_scale, d, torch.ones_like(d)))
    scale_levels = nearest_int(0.5 * (inverse_d * scales - 1)).clamp(0, 15)
    scale_levels = torch.where(has_scale, scale_levels, torch.zeros_like(scale_levels))
    scale_bytes = scale_levels[:, 0::2] | (scale_levels[:, 1::2] << 4)

    grid_index = grid_index.reshape(num_blocks, -1)
    qs = grid_index & 0xFF
    qh_shifts = 2 * torch.arange(4, device=device)
    qh = ((grid_index >> 8).reshape(num_blocks, -1, 4) << qh_shifts).sum(dim=-1)
    signs = block_signs.reshape(num_blocks, -1)
    packed_bytes = torch.cat([qs, signs, qh, scale_bytes.to(torch.int64)], dim=-1).to(torch.uint8)
    return torch.cat([fp16_to_bytes(stored_d), packed_bytes], dim=-1)
