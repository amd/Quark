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


def _round_half_away(t: torch.Tensor) -> torch.Tensor:
    """C ``roundf``: ties go away from zero (``torch.round`` ties to even; ``floor(|t| + 0.5)`` misrounds 0.49999997)."""
    truncated = t.trunc()
    # t - trunc(t) is exact in float32, so the comparison with 0.5 is exact too.
    away = (t - truncated).abs() >= 0.5
    return truncated + torch.where(away, torch.sign(t), torch.zeros_like(t))


class Q8_0(GgufBlockFormat):
    """GGML ``Q8_0``: 32 weights per block, one fp16 scale, int8 values. llama.cpp ignores the imatrix for this type."""

    name = "q8_0"
    block_size = 32
    type_size = 34
    ignores_importance = True

    def _quantize(self, x: torch.Tensor, importance: torch.Tensor | None) -> torch.Tensor:
        fused_blocks = gpu_encoders.try_q8_0(x)
        if fused_blocks is not None:
            return fused_blocks
        lead = x.shape[:-1]
        blocks = x.reshape(-1, self.block_size)
        amax = blocks.abs().amax(dim=-1, keepdim=True)
        d = torch.div(amax, torch.full_like(amax, 127.0))
        inv_d = torch.where(d != 0, 1.0 / d, torch.zeros_like(d))
        levels = _round_half_away(blocks * inv_d).to(torch.int8).view(torch.uint8)
        return torch.cat([fp16_to_bytes(d), levels], dim=-1).reshape(*lead, -1)

    def _dequantize(self, packed: torch.Tensor) -> torch.Tensor:
        lead = packed.shape[:-1]
        blocks = packed.reshape(-1, self.type_size)
        d = bytes_to_fp16(blocks[:, :2])
        levels = blocks[:, 2:].contiguous().view(torch.int8).to(torch.float32)
        return (levels * d).reshape(*lead, -1)
