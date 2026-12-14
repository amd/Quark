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
from quark.torch.kernel.hw_emulation.gguf_formats.qkx_quants import div_const, first_match, fit_rows_imatrix


class Q4_1(GgufBlockFormat):
    """GGML ``Q4_1``: 32 weights per block, fp16 scale ``d`` and fp16 minimum ``m``, ``x = q * d + m``."""

    name = "q4_1"
    block_size = 32
    type_size = 20
    supports_importance = True
    importance_uses_row_statistics = True

    def _quantize(self, x: torch.Tensor, importance: torch.Tensor | None) -> torch.Tensor:
        lead = x.shape[:-1]
        if importance is not None:
            return self._quantize_weighted(x, importance).reshape(*lead, -1)
        blocks = x.reshape(-1, self.block_size)

        min_val = first_match(blocks, blocks.amin(dim=-1, keepdim=True))
        max_val = first_match(blocks, blocks.amax(dim=-1, keepdim=True))
        d = div_const(max_val - min_val, 15.0)
        inv_d = torch.where(d != 0, 1.0 / d, torch.zeros_like(d))

        q = ((blocks - min_val) * inv_d + 0.5).trunc().clamp(max=15).to(torch.uint8)
        half = self.block_size // 2
        nibbles = q[:, :half] | (q[:, half:] << 4)

        out = torch.cat([fp16_to_bytes(d), fp16_to_bytes(min_val), nibbles], dim=-1)
        return out.reshape(*lead, -1)

    def _quantize_weighted(self, x: torch.Tensor, importance: torch.Tensor) -> torch.Tensor:
        rows = x.reshape(-1, x.shape[-1])
        scale, neg_min, levels = fit_rows_imatrix(rows, importance.reshape(rows.shape), 15)
        q = levels.to(torch.uint8)
        half = self.block_size // 2
        nibbles = q[..., :half] | (q[..., half:] << 4)
        out = torch.cat([fp16_to_bytes(scale.unsqueeze(-1)), fp16_to_bytes(-neg_min.unsqueeze(-1)), nibbles], dim=-1)
        return out.reshape(rows.shape[0], -1)

    def _dequantize(self, packed: torch.Tensor) -> torch.Tensor:
        lead = packed.shape[:-1]
        blocks = packed.reshape(-1, self.type_size)
        d = bytes_to_fp16(blocks[:, 0:2])
        m = bytes_to_fp16(blocks[:, 2:4])
        qs = blocks[:, 4:]
        q = torch.cat([qs & 0x0F, qs >> 4], dim=-1).to(torch.float32)
        return (q * d + m).reshape(*lead, -1)
