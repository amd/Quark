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
from quark.torch.kernel.hw_emulation.gguf_formats.base import GgufBlockFormat, bytes_to_fp16
from quark.torch.kernel.hw_emulation.gguf_formats.kquant import (
    BLOCK,
    NUM_SUB_BLOCKS,
    Q5_K_PARAMS,
    SUB_BLOCK,
    encode_chunked,
    unpack_scales,
)


class Q5_K(GgufBlockFormat):
    """GGML ``Q5_K``: like ``Q4_K`` with 5-bit levels; the fifth bits of each 64 weights live in ``qh``."""

    name = "q5_k"
    block_size = BLOCK
    type_size = 176
    supports_importance = True

    def _quantize(self, x: torch.Tensor, importance: torch.Tensor | None) -> torch.Tensor:
        fused_blocks = gpu_encoders.try_kquant(x, importance, Q5_K_PARAMS, is_q5=True)
        if fused_blocks is not None:
            return fused_blocks
        lead = x.shape[:-1]
        d_bytes, dmin_bytes, scales, levels = encode_chunked(x, importance, Q5_K_PARAMS)
        levels = levels.reshape(-1, 4, 2, SUB_BLOCK).to(torch.int32)
        low, high = levels[:, :, 0], levels[:, :, 1]
        qs = ((low & 0x0F) | ((high & 0x0F) << 4)).reshape(levels.shape[0], -1).to(torch.uint8)
        # Bit 2*g of qh[j] is the fifth bit of the first sub-block of group g, bit 2*g+1 that of the second.
        group_shifts = 2 * torch.arange(4, device=x.device, dtype=torch.int32).view(1, 4, 1)
        qh = (((low >> 4) << group_shifts) | ((high >> 4) << (group_shifts + 1))).sum(dim=1).to(torch.uint8)
        return torch.cat([d_bytes, dmin_bytes, scales, qh, qs], dim=-1).reshape(*lead, -1)

    def _dequantize(self, packed: torch.Tensor) -> torch.Tensor:
        lead = packed.shape[:-1]
        blocks = packed.reshape(-1, self.type_size)
        d = bytes_to_fp16(blocks[:, 0:2])
        dmin = bytes_to_fp16(blocks[:, 2:4])
        scale_q, min_q = unpack_scales(blocks[:, 4:16])
        qh = blocks[:, 16:48].to(torch.int32).unsqueeze(1)
        qs = blocks[:, 48:].reshape(-1, 4, SUB_BLOCK).to(torch.int32)
        group_shifts = 2 * torch.arange(4, device=packed.device, dtype=torch.int32).view(1, 4, 1)
        low = (qs & 0x0F) | (((qh >> group_shifts) & 1) << 4)
        high = (qs >> 4) | (((qh >> (group_shifts + 1)) & 1) << 4)
        q = torch.stack([low, high], dim=2).reshape(-1, NUM_SUB_BLOCKS, SUB_BLOCK).to(torch.float32)
        step = (d * scale_q.to(torch.float32)).unsqueeze(-1)
        offset = (dmin * min_q.to(torch.float32)).unsqueeze(-1)
        return (step * q - offset).reshape(*lead, -1)
