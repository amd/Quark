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
from quark.torch.kernel.hw_emulation.gguf_formats.codebook import (
    best_index,
    importance_weight,
    kvalues,
    search_block_scale,
)
from quark.torch.kernel.hw_emulation.gguf_formats.qkx_quants import nearest_int

_SUB_BLOCK = 32


class IQ4_XS(GgufBlockFormat):
    """GGML ``IQ4_XS``: 256 weights, fp16 super-scale, eight 6-bit sub-block scales, 4-bit codebook indices."""

    name = "iq4_xs"
    block_size = 256
    type_size = 136
    supports_importance = True

    def _quantize(self, x: torch.Tensor, importance: torch.Tensor | None) -> torch.Tensor:
        lead = x.shape[:-1]
        n_sub = self.block_size // _SUB_BLOCK
        xb = x.reshape(-1, n_sub, _SUB_BLOCK)
        n = xb.shape[0]
        values = kvalues(x.device)

        weight = None
        if importance is not None:
            weight = importance_weight(xb, importance.reshape(n, n_sub, _SUB_BLOCK)).reshape(-1, _SUB_BLOCK)
        scales = search_block_scale(xb.reshape(-1, _SUB_BLOCK), values, weight).reshape(n, n_sub)
        abs_scales = scales.abs()
        # As in ggml, the first sub-block of largest magnitude wins (argmax returns the first maximal index).
        imax = (abs_scales == abs_scales.amax(dim=-1, keepdim=True)).int().argmax(dim=-1, keepdim=True)
        max_scale = scales.gather(-1, imax)
        d = -max_scale / 32
        inv_d = torch.where(d != 0, 1.0 / d, torch.zeros_like(d))
        ls = nearest_int(inv_d * scales).clamp(-32, 31)

        # Indices use the unrounded float d; only the stored super-scale is rounded to fp16.
        dl = d * ls
        inv_dl = torch.where(dl != 0, 1.0 / dl, torch.zeros_like(dl))
        idx = best_index(values, inv_dl.unsqueeze(-1) * xb).to(torch.uint8)

        half = _SUB_BLOCK // 2
        qs = (idx[..., :half] | (idx[..., half:] << 4)).reshape(n, -1)

        ls = (ls + 32).to(torch.int32)
        scales_l = ((ls[:, 0::2] & 0xF) | ((ls[:, 1::2] & 0xF) << 4)).to(torch.uint8)
        shifts = 2 * torch.arange(n_sub, dtype=torch.int32, device=x.device)
        scales_h = ((ls >> 4) << shifts).sum(dim=-1, keepdim=True)
        scales_h_bytes = torch.cat([scales_h & 0xFF, scales_h >> 8], dim=-1).to(torch.uint8)

        return torch.cat([fp16_to_bytes(d), scales_h_bytes, scales_l, qs], dim=-1).reshape(*lead, -1)

    def _dequantize(self, packed: torch.Tensor) -> torch.Tensor:
        lead = packed.shape[:-1]
        blocks = packed.reshape(-1, self.type_size)
        n_sub = self.block_size // _SUB_BLOCK
        d = bytes_to_fp16(blocks[:, :2])
        scales_h = blocks[:, 2].to(torch.int32) | (blocks[:, 3].to(torch.int32) << 8)
        scales_l = blocks[:, 4:8].to(torch.int32)
        qs = blocks[:, 8:].reshape(-1, n_sub, _SUB_BLOCK // 2)

        ib = torch.arange(n_sub, device=packed.device)
        low = (scales_l[:, ib // 2] >> (4 * (ib % 2))) & 0xF
        high = (scales_h.unsqueeze(-1) >> (2 * ib)) & 3
        dl = d * ((low | (high << 4)) - 32).to(torch.float32)

        values = kvalues(packed.device)
        q = torch.cat([values[(qs & 0x0F).long()], values[(qs >> 4).long()]], dim=-1)
        return (q * dl.unsqueeze(-1)).reshape(*lead, -1)
