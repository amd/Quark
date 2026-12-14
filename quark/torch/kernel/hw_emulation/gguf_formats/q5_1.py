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

from quark.torch.kernel.hw_emulation.gguf_formats import gpu_encoders
from quark.torch.kernel.hw_emulation.gguf_formats.base import GgufBlockFormat, bytes_to_fp16, fp16_to_bytes
from quark.torch.kernel.hw_emulation.gguf_formats.qkx_quants import div_const, first_match, fit_rows_imatrix


class Q5_1(GgufBlockFormat):
    """GGML ``Q5_1``: 32 weights per block, fp16 scale ``d`` and minimum ``m``, 5-bit levels, ``x = q * d + m``."""

    name = "q5_1"
    block_size = 32
    type_size = 24
    supports_importance = True
    importance_uses_row_statistics = True

    def _quantize(self, x: torch.Tensor, importance: torch.Tensor | None) -> torch.Tensor:
        fused_blocks = gpu_encoders.try_q5_1(x, importance)
        if fused_blocks is not None:
            return fused_blocks
        lead = x.shape[:-1]
        if importance is None:
            blocks = x.reshape(-1, self.block_size)
            min_val = first_match(blocks, blocks.amin(dim=-1, keepdim=True))
            max_val = first_match(blocks, blocks.amax(dim=-1, keepdim=True))
            d = div_const(max_val - min_val, 31.0)
            inv_d = torch.where(d != 0, 1.0 / d, torch.zeros_like(d))
            levels = ((blocks - min_val) * inv_d + 0.5).trunc().clamp(max=31).to(torch.int32)
            m = min_val
        else:
            rows = x.reshape(-1, x.shape[-1])
            scale, neg_min, fitted = fit_rows_imatrix(rows, importance.reshape(rows.shape), 31)
            d, m = scale.reshape(-1, 1), -neg_min.reshape(-1, 1)
            levels = fitted.reshape(-1, self.block_size).to(torch.int32)

        half = self.block_size // 2
        low, high = levels[:, :half], levels[:, half:]
        nibbles = ((low & 0x0F) | ((high & 0x0F) << 4)).to(torch.uint8)
        shifts = torch.arange(half, dtype=torch.int32, device=x.device)
        qh = (((low >> 4) << shifts) | ((high >> 4) << (shifts + half))).sum(dim=-1, keepdim=True)
        qh_bytes = torch.cat([(qh >> (8 * i)) & 0xFF for i in range(4)], dim=-1).to(torch.uint8)

        out = torch.cat([fp16_to_bytes(d), fp16_to_bytes(m), qh_bytes, nibbles], dim=-1)
        return out.reshape(*lead, -1)

    def _dequantize(self, packed: torch.Tensor) -> torch.Tensor:
        lead = packed.shape[:-1]
        blocks = packed.reshape(-1, self.type_size)
        d = bytes_to_fp16(blocks[:, 0:2])
        m = bytes_to_fp16(blocks[:, 2:4])
        qh = blocks[:, 4:8].to(torch.int32)
        qh = qh[:, 0] | (qh[:, 1] << 8) | (qh[:, 2] << 16) | (qh[:, 3] << 24)
        qs = blocks[:, 8:].to(torch.int32)
        half = self.block_size // 2
        shifts = torch.arange(half, dtype=torch.int32, device=packed.device)
        low = (qs & 0x0F) | (((qh.unsqueeze(-1) >> shifts) & 1) << 4)
        high = (qs >> 4) | (((qh.unsqueeze(-1) >> (shifts + half)) & 1) << 4)
        q = torch.cat([low, high], dim=-1).to(torch.float32)
        return (q * d + m).reshape(*lead, -1)
