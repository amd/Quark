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
from quark.torch.kernel.hw_emulation.gguf_formats.qkx_quants import nearest_int
from quark.torch.kernel.hw_emulation.gguf_formats.qx_quants import GROUP_MAX_EPS, make_qx_quants, signed_absmax

_GROUP = 16
_NUM_GROUPS = 16
_NMAX = 32
_SCALE_LEVELS = 128.0
# Super-blocks encoded at once; bounds the temporaries.
_CHUNK_BLOCKS = 1 << 14


class Q6_K(GgufBlockFormat):
    """GGML ``Q6_K``: 256 weights per block as 16 groups of 16, int8 group scales, ``x = d * scale * (q - 32)``."""

    name = "q6_k"
    block_size = 256
    type_size = 210
    supports_importance = True

    def _quantize(self, x: torch.Tensor, importance: torch.Tensor | None) -> torch.Tensor:
        lead = x.shape[:-1]
        blocks = x.reshape(-1, self.block_size)
        # Unlike Q3_K, ggml hands the raw importance (no sigma scaling) to make_qx_quants here.
        weights = None if importance is None else importance.reshape(-1, self.block_size)
        chunks = []
        for start in range(0, blocks.shape[0], _CHUNK_BLOCKS):
            stop = start + _CHUNK_BLOCKS
            chunk_weights = None if weights is None else weights[start:stop]
            chunks.append(self._encode_blocks(blocks[start:stop], chunk_weights))
        return torch.cat(chunks, dim=0).reshape(*lead, -1)

    def _encode_blocks(self, blocks: torch.Tensor, weights: torch.Tensor | None) -> torch.Tensor:
        num_blocks = blocks.shape[0]
        groups = blocks.reshape(-1, _GROUP)
        group_weights = None if weights is None else weights.reshape(-1, _GROUP)
        scale, levels = make_qx_quants(groups, _NMAX, group_weights)
        scale = scale.reshape(num_blocks, _NUM_GROUPS)
        levels = levels.reshape(num_blocks, _NUM_GROUPS, _GROUP)

        max_abs_scale, max_scale = signed_absmax(scale)
        is_zero_block = max_abs_scale < torch.full_like(max_abs_scale, GROUP_MAX_EPS)
        iscale = torch.div(torch.full_like(max_scale, -_SCALE_LEVELS), max_scale)
        d_bytes = fp16_to_bytes(torch.div(torch.ones_like(iscale), iscale))
        d = bytes_to_fp16(d_bytes)
        scale_q = nearest_int(iscale * scale).clamp(max=127)

        # Re-quantize against the stored (rounded) scales; groups whose product is zero keep the search levels.
        step = d * scale_q.to(torch.float32)
        has_step = step != 0
        safe_step = torch.where(has_step, step, torch.ones_like(step)).unsqueeze(-1)
        refit = nearest_int(blocks.reshape(num_blocks, _NUM_GROUPS, _GROUP) / safe_step).clamp(-32, 31) + 32
        levels = torch.where(has_step.unsqueeze(-1), refit, levels)

        levels = levels.reshape(num_blocks, 2, 4, 32)
        low = levels & 0x0F
        ql = torch.cat([low[:, :, 0] | (low[:, :, 2] << 4), low[:, :, 1] | (low[:, :, 3] << 4)], dim=-1)
        high = levels >> 4
        qh = high[:, :, 0] | (high[:, :, 1] << 2) | (high[:, :, 2] << 4) | (high[:, :, 3] << 6)
        out = torch.cat(
            [
                ql.reshape(num_blocks, -1).to(torch.uint8),
                qh.reshape(num_blocks, -1).to(torch.uint8),
                (scale_q & 0xFF).to(torch.uint8),
                d_bytes,
            ],
            dim=-1,
        )
        return torch.where(is_zero_block, torch.zeros_like(out), out)

    def _dequantize(self, packed: torch.Tensor) -> torch.Tensor:
        lead = packed.shape[:-1]
        blocks = packed.reshape(-1, self.type_size)
        num_blocks = blocks.shape[0]
        ql = blocks[:, :128].to(torch.int32).reshape(num_blocks, 2, 2, 32)
        qh = blocks[:, 128:192].to(torch.int32).reshape(num_blocks, 2, 32)
        scales = blocks[:, 192:208].contiguous().view(torch.int8).to(torch.float32).reshape(num_blocks, 2, 8)
        d = bytes_to_fp16(blocks[:, 208:210]).unsqueeze(-1)
        quarters = [
            (ql[:, :, 0] & 0x0F) | (((qh >> 0) & 3) << 4),
            (ql[:, :, 1] & 0x0F) | (((qh >> 2) & 3) << 4),
            (ql[:, :, 0] >> 4) | (((qh >> 4) & 3) << 4),
            (ql[:, :, 1] >> 4) | (((qh >> 6) & 3) << 4),
        ]
        out = []
        for index, quarter in enumerate(quarters):
            # Each 32-wide quarter spans two scales: positions 0..15 use scale 2q, 16..31 use scale 2q + 1.
            quarter_scales = scales[:, :, 2 * index : 2 * index + 2].repeat_interleave(16, dim=-1)
            out.append((d * quarter_scales) * (quarter - 32).to(torch.float32))
        return torch.cat(out, dim=-1).reshape(*lead, -1)
