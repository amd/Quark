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
from quark.torch.kernel.hw_emulation.gguf_formats.codebook import (
    best_index,
    importance_weight,
    kvalues,
    search_block_scale,
)


class IQ4_NL(GgufBlockFormat):
    """GGML ``IQ4_NL``: 32 weights per block, fp16 scale, 4-bit indices into a non-linear 16-entry codebook."""

    name = "iq4_nl"
    block_size = 32
    type_size = 18
    supports_importance = True

    def _quantize(self, x: torch.Tensor, importance: torch.Tensor | None) -> torch.Tensor:
        fused_blocks = gpu_encoders.try_iq4_nl(x, importance)
        if fused_blocks is not None:
            return fused_blocks
        lead = x.shape[:-1]
        blocks = x.reshape(-1, self.block_size)
        values = kvalues(x.device)

        weight = None
        if importance is not None:
            weight = importance_weight(blocks.unsqueeze(1), importance.reshape(-1, 1, self.block_size))[:, 0]
        d = search_block_scale(blocks, values, weight).unsqueeze(-1)
        inv_d = torch.where(d != 0, 1.0 / d, torch.zeros_like(d))
        # Indices come from the unrounded float scale; only the stored scale is rounded to fp16.
        idx = best_index(values, inv_d * blocks).to(torch.uint8)

        half = self.block_size // 2
        nibbles = idx[:, :half] | (idx[:, half:] << 4)
        return torch.cat([fp16_to_bytes(d), nibbles], dim=-1).reshape(*lead, -1)

    def _dequantize(self, packed: torch.Tensor) -> torch.Tensor:
        lead = packed.shape[:-1]
        blocks = packed.reshape(-1, self.type_size)
        d = bytes_to_fp16(blocks[:, :2])
        qs = blocks[:, 2:]
        values = kvalues(packed.device)
        q = torch.cat([values[(qs & 0x0F).long()], values[(qs >> 4).long()]], dim=-1)
        return (q * d).reshape(*lead, -1)
