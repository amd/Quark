#
# Modifications copyright(c) 2026 Advanced Micro Devices,Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Copyright (c) 2023-2026 The ggml authors
# SPDX-License-Identifier: MIT
#
# Ported from ggml/src/ggml-quants.c of llama.cpp (https://github.com/ggml-org/llama.cpp).
#
from __future__ import annotations

import torch

from quark.torch.kernel.hw_emulation.gguf_formats.base import GgufBlockFormat, bytes_to_fp16, fp16_to_bytes
from quark.torch.kernel.hw_emulation.gguf_formats.qx_quants import make_qx_quants, sigma_scaled_weights, signed_absmax

_NMAX = 16
# Blocks encoded at once; bounds the temporaries of the importance path.
_CHUNK_BLOCKS = 1 << 18


def _pack(d: torch.Tensor, levels: torch.Tensor) -> torch.Tensor:
    """``d`` ``(M, 1)`` and 5-bit ``levels`` ``(M, 32)`` -> ``(M, 22)`` bytes: fp16 d, uint32 qh, 16 nibble pairs."""
    levels = levels.to(torch.int32)
    half = levels.shape[-1] // 2
    qs = ((levels[:, :half] & 0x0F) | ((levels[:, half:] & 0x0F) << 4)).to(torch.uint8)
    # Bit i of the little endian qh word is the 5th bit of weight i.
    high_bits = (levels >> 4) & 1
    shifts = torch.arange(levels.shape[-1], device=levels.device, dtype=torch.int32)
    qh = (high_bits << shifts).sum(dim=-1, keepdim=True, dtype=torch.int64)
    qh_bytes = torch.cat([((qh >> (8 * i)) & 0xFF).to(torch.uint8) for i in range(4)], dim=-1)
    return torch.cat([fp16_to_bytes(d), qh_bytes, qs], dim=-1)


class Q5_0(GgufBlockFormat):
    """GGML ``Q5_0``: 32 weights per block, one fp16 scale, symmetric 5-bit values with an offset of 16."""

    name = "q5_0"
    block_size = 32
    type_size = 22
    supports_importance = True
    importance_uses_row_statistics = True

    def _quantize(self, x: torch.Tensor, importance: torch.Tensor | None) -> torch.Tensor:
        lead = x.shape[:-1]
        blocks = x.reshape(-1, self.block_size)
        if importance is None:
            return _pack_blocks_unweighted(blocks).reshape(*lead, -1)
        weights = sigma_scaled_weights(x, importance).reshape(-1, self.block_size)
        chunks = []
        for chunk, chunk_weights in zip(blocks.split(_CHUNK_BLOCKS), weights.split(_CHUNK_BLOCKS), strict=True):
            d, levels = make_qx_quants(chunk, _NMAX, chunk_weights)
            chunks.append(_pack(d.unsqueeze(-1), levels))
        return torch.cat(chunks, dim=0).reshape(*lead, -1)

    def _dequantize(self, packed: torch.Tensor) -> torch.Tensor:
        lead = packed.shape[:-1]
        blocks = packed.reshape(-1, self.type_size)
        d = bytes_to_fp16(blocks[:, :2])
        qh = blocks[:, 2:6].to(torch.int32)
        qh = qh[:, 0] | (qh[:, 1] << 8) | (qh[:, 2] << 16) | (qh[:, 3] << 24)
        shifts = torch.arange(self.block_size, device=packed.device, dtype=torch.int32)
        high = ((qh.unsqueeze(-1) >> shifts) & 1) << 4
        qs = blocks[:, 6:].to(torch.int32)
        low = torch.cat([qs & 0x0F, qs >> 4], dim=-1)
        return (((low | high) - 16).to(torch.float32) * d).reshape(*lead, -1)


def _pack_blocks_unweighted(blocks: torch.Tensor) -> torch.Tensor:
    # The value with the largest magnitude (first one on ties) maps to -16.
    _, max_val = signed_absmax(blocks)
    d = torch.div(max_val, torch.full_like(max_val, -float(_NMAX)))
    inv_d = torch.where(d != 0, 1.0 / d, torch.zeros_like(d))
    levels = (blocks * inv_d + 16.5).trunc().clamp(max=31)
    return _pack(d, levels)
