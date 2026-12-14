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
    Q4_K_PARAMS,
    SUB_BLOCK,
    encode_chunked,
    unpack_scales,
)


class Q4_K(GgufBlockFormat):
    """GGML ``Q4_K``: 256 weights per block as 8 sub-blocks of 32, 6-bit sub-block scales and mins, ``x = d*sc*q - dmin*m``."""

    name = "q4_k"
    block_size = BLOCK
    type_size = 144
    supports_importance = True

    def _quantize(self, x: torch.Tensor, importance: torch.Tensor | None) -> torch.Tensor:
        fused_blocks = gpu_encoders.try_kquant(x, importance, Q4_K_PARAMS, is_q5=False)
        if fused_blocks is not None:
            return fused_blocks
        lead = x.shape[:-1]
        d_bytes, dmin_bytes, scales, levels = encode_chunked(x, importance, Q4_K_PARAMS)
        levels = levels.reshape(-1, 4, 2, SUB_BLOCK)
        qs = (levels[:, :, 0] | (levels[:, :, 1] << 4)).reshape(levels.shape[0], -1)
        return torch.cat([d_bytes, dmin_bytes, scales, qs], dim=-1).reshape(*lead, -1)

    def _dequantize(self, packed: torch.Tensor) -> torch.Tensor:
        lead = packed.shape[:-1]
        blocks = packed.reshape(-1, self.type_size)
        d = bytes_to_fp16(blocks[:, 0:2])
        dmin = bytes_to_fp16(blocks[:, 2:4])
        scale_q, min_q = unpack_scales(blocks[:, 4:16])
        qs = blocks[:, 16:].reshape(-1, 4, SUB_BLOCK)
        q = torch.stack([qs & 0x0F, qs >> 4], dim=2).reshape(-1, NUM_SUB_BLOCKS, SUB_BLOCK).to(torch.float32)
        step = (d * scale_q.to(torch.float32)).unsqueeze(-1)
        offset = (dmin * min_q.to(torch.float32)).unsqueeze(-1)
        return (step * q - offset).reshape(*lead, -1)
