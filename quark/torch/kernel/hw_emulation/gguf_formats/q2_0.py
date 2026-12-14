#
# Modifications copyright(c) 2026 Advanced Micro Devices,Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 AND MIT
#
# Copyright (c) 2023-2026 The ggml authors
# SPDX-License-Identifier: MIT
#
# Ported from ggml/src/ggml-quants.c of llama.cpp (https://github.com/ggml-org/llama.cpp).
#
# The encoder of ``Q2_0Imatrix`` is adapted from the patch
# patches/ggml-fit-q2_0-block-scales-to-the-weights-and-the-importance-matrix.patch of NeMo-Speech.cpp
# (https://github.com/NVIDIA/NeMo-Speech.cpp, commit 536b17a41bef62d2a67a40ed3df61df26a4389fe).
#
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
from __future__ import annotations

import torch

from quark.torch.kernel.hw_emulation.gguf_formats.base import (
    GgufBlockFormat,
    bytes_to_fp16,
    fp16_to_bytes,
    round_half_away,
)
from quark.torch.kernel.hw_emulation.gguf_formats.qx_quants import make_qx_quants, sigma_scaled_weights

# Blocks searched at once; bounds the temporaries of the scale search.
_CHUNK_BLOCKS = 1 << 18


class Q2_0(GgufBlockFormat):
    """
    GGML ``Q2_0``: 64 weights per block, one fp16 scale, 2-bit values ``-1, 0, +1, +2`` times the scale. The scale is
    the largest magnitude of the block. llama.cpp ignores the imatrix for this type.
    """

    name = "q2_0"
    block_size = 64
    type_size = 18
    ignores_importance = True

    def _quantize(self, x: torch.Tensor, importance: torch.Tensor | None) -> torch.Tensor:
        lead = x.shape[:-1]
        blocks = x.reshape(-1, self.block_size)
        d = blocks.abs().amax(dim=-1, keepdim=True)
        # The inverse scale uses the float32 scale, not the fp16 one that is stored.
        inv_d = torch.where(d > 0, 1.0 / d, torch.zeros_like(d))
        levels = (round_half_away(blocks * inv_d) + 1).clamp(0, 3).to(torch.uint8)
        # Value j of a block sits in bits 2 * (j % 4) of byte j // 4.
        quads = levels.reshape(-1, self.block_size // 4, 4)
        qs = quads[..., 0] | (quads[..., 1] << 2) | (quads[..., 2] << 4) | (quads[..., 3] << 6)
        return torch.cat([fp16_to_bytes(d), qs], dim=-1).reshape(*lead, -1)

    def _dequantize(self, packed: torch.Tensor) -> torch.Tensor:
        lead = packed.shape[:-1]
        blocks = packed.reshape(-1, self.type_size)
        d = bytes_to_fp16(blocks[:, :2])
        qs = blocks[:, 2:].to(torch.int32)
        shifts = torch.arange(0, 8, 2, device=packed.device, dtype=torch.int32)
        levels = ((qs.unsqueeze(-1) >> shifts) & 0x03).reshape(-1, self.block_size)
        return ((levels - 1).to(torch.float32) * d).reshape(*lead, -1)


class Q2_0Imatrix(Q2_0):
    """
    ``Q2_0`` blocks whose scale is fitted to the weights and the importance matrix; the bytes are plain GGML ``Q2_0``.

    llama.cpp's ``quantize_q2_0`` (above) ignores the imatrix and scales by the block maximum, so a block uses only
    three of its four levels. This opt-in variant gives each 64-weight block the scale that ``make_qx_quants`` finds for
    the levels ``-2..1`` (stored as ``-1..2`` with the sign of ``d`` flipped), weighting each value by its importance
    (1 without an imatrix) times ``sqrt(sigma2 + x^2)``, as llama.cpp's ``Q4_0`` / ``Q5_0`` do with an imatrix.
    This is the ``quantize_q2_0`` of the NeMo-Speech.cpp patch "ggml: fit Q2_0 block scales to the weights and the
    importance matrix" (Apache-2.0, see the file header), which is not in upstream llama.cpp.
    """

    name = "q2_0_imatrix"
    ignores_importance = False
    supports_importance = True
    importance_uses_row_statistics = True

    def _quantize(self, x: torch.Tensor, importance: torch.Tensor | None) -> torch.Tensor:
        lead = x.shape[:-1]
        if importance is None:
            importance = torch.ones_like(x)
        weights = sigma_scaled_weights(x, importance).reshape(-1, self.block_size)
        chunks = []
        for blocks, block_weights in zip(
            x.reshape(-1, self.block_size).split(_CHUNK_BLOCKS), weights.split(_CHUNK_BLOCKS), strict=True
        ):
            scale, levels = make_qx_quants(blocks, 2, block_weights)
            # Level l of make_qx_quants means (l - 2) * scale; Q2_0 code q means (q - 1) * d, so d = -scale, q = 3 - l.
            codes = (3 - levels).to(torch.uint8)
            quads = codes.reshape(-1, self.block_size // 4, 4)
            qs = quads[..., 0] | (quads[..., 1] << 2) | (quads[..., 2] << 4) | (quads[..., 3] << 6)
            chunks.append(torch.cat([fp16_to_bytes((-scale).unsqueeze(-1)), qs], dim=-1))
        return torch.cat(chunks, dim=0).reshape(*lead, -1)
