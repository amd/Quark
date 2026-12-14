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
from quark.torch.kernel.hw_emulation.gguf_formats.qx_quants import make_qx_quants, sigma_scaled_weights

_NMAX = 8
# Blocks searched at once; bounds the temporaries of the importance path.
_CHUNK_BLOCKS = 1 << 18


class Q4_0(GgufBlockFormat):
    """GGML ``Q4_0``: 32 weights per block, one fp16 scale, symmetric 4-bit values with an offset of 8."""

    name = "q4_0"
    block_size = 32
    type_size = 18
    supports_importance = True
    importance_uses_row_statistics = True

    def _quantize(self, x: torch.Tensor, importance: torch.Tensor | None) -> torch.Tensor:
        lead = x.shape[:-1]
        if importance is not None:
            return self._quantize_weighted(x, importance).reshape(*lead, -1)
        blocks = x.reshape(-1, self.block_size)

        # The value with the largest magnitude (first one on ties) maps to -8.
        idx = blocks.abs().argmax(dim=-1, keepdim=True)
        # `+ 0.0` turns -0.0 into +0.0, as in ggml where max starts at +0 and only moves on strictly larger |x|.
        max_val = blocks.gather(-1, idx) + 0.0
        d = torch.div(max_val, torch.full_like(max_val, -8.0))
        inv_d = torch.where(d != 0, 1.0 / d, torch.zeros_like(d))

        q = (blocks * inv_d + 8.5).trunc().clamp(max=15).to(torch.uint8)
        half = self.block_size // 2
        nibbles = q[:, :half] | (q[:, half:] << 4)

        out = torch.cat([fp16_to_bytes(d), nibbles], dim=-1)
        return out.reshape(*lead, -1)

    def _quantize_weighted(self, x: torch.Tensor, importance: torch.Tensor) -> torch.Tensor:
        weights = sigma_scaled_weights(x, importance).reshape(-1, self.block_size)
        chunks = []
        for blocks, block_weights in zip(
            x.reshape(-1, self.block_size).split(_CHUNK_BLOCKS), weights.split(_CHUNK_BLOCKS), strict=True
        ):
            d, levels = make_qx_quants(blocks, _NMAX, block_weights)
            half = self.block_size // 2
            nibbles = (levels[:, :half] | (levels[:, half:] << 4)).to(torch.uint8)
            chunks.append(torch.cat([fp16_to_bytes(d.unsqueeze(-1)), nibbles], dim=-1))
        return torch.cat(chunks, dim=0)

    def _dequantize(self, packed: torch.Tensor) -> torch.Tensor:
        lead = packed.shape[:-1]
        blocks = packed.reshape(-1, self.type_size)
        d = bytes_to_fp16(blocks[:, :2])
        qs = blocks[:, 2:]
        low = (qs & 0x0F).to(torch.float32) - 8.0
        high = (qs >> 4).to(torch.float32) - 8.0
        out = torch.cat([low, high], dim=-1) * d
        return out.reshape(*lead, -1)
