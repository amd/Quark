#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Block quantization formats of llama.cpp / GGML, implemented in pure PyTorch.

Local variable names in this package follow the ggml C sources (``d``, ``dmin``, ``qs``, ``qh``, ...) on purpose, so
that each function can be compared line by line with the ggml function it ports.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch


class GgufBlockFormat(ABC):
    """A GGML block format: encodes ``block_size`` floats into ``type_size`` bytes.

    The byte layout is identical to GGML's ``block_*`` structs, so the output of :meth:`quantize` can be written to
    a GGUF file as is. Quantization runs on the device of the input tensor.
    """

    #: Lower-case GGML type name, e.g. ``"q4_0"``.
    name: str
    #: Number of weights covered by one block along the last dimension.
    block_size: int
    #: Number of bytes of one encoded block.
    type_size: int
    #: Whether :meth:`quantize` implements llama.cpp's importance-weighted (imatrix) path for this format.
    supports_importance: bool = False
    #: Whether llama.cpp accepts but ignores an importance vector for this type (e.g. ``Q8_0``); the output is then
    #: independent of it.
    ignores_importance: bool = False
    #: Whether llama.cpp refuses to quantize this type without an importance vector (``ggml_quantize_requires_imatrix``,
    #: e.g. ``IQ2_XXS``): its codebook search is only meaningful when weighted by the imatrix.
    requires_importance: bool = False
    #: Whether the importance-weighted path weights each value with statistics of its whole row (llama.cpp's
    #: ``sigma2`` in ``quantize_row_q4_0_impl`` and its siblings), so a block's codes depend on the rest of its row.
    importance_uses_row_statistics: bool = False

    def _check_in_features(self, in_features: int) -> None:
        if in_features % self.block_size != 0:
            raise ValueError(
                f"{self.name}: last dimension {in_features} is not a multiple of the block size {self.block_size}."
            )

    def quantize(self, x: torch.Tensor, importance: torch.Tensor | None = None) -> torch.Tensor:
        """Encode ``x`` of shape ``(..., K)`` into a ``uint8`` tensor of shape ``(..., K / block_size * type_size)``.

        ``importance`` is llama.cpp's per-input-channel weight vector (the imatrix): shape ``(K,)``, or
        ``x.shape[:-2] + (K,)`` for tensors holding one matrix per expert. It reaches :meth:`_quantize` broadcast to
        ``x.shape`` in float32. ``None`` selects llama.cpp's unweighted path.

        Known limitation: a block whose values are all subnormal floats (below about ``1e-37``) can be encoded
        differently from llama.cpp. Its scale is subnormal, so the inverse scale overflows to infinity, and llama.cpp
        then converts infinity or NaN to an integer, which is undefined behavior in C and differs between platforms.
        """
        self._check_in_features(x.shape[-1])
        if importance is None and self.requires_importance:
            raise ValueError(
                f"{self.name}: quantization requires an importance vector (imatrix), like llama.cpp's "
                "`ggml_quantize_requires_imatrix`; none was given."
            )
        x = x.to(torch.float32)
        if not bool(torch.isfinite(x).all()):
            raise ValueError(f"{self.name}: cannot quantize a tensor containing NaN or infinity.")
        return self._quantize(x, None if importance is None else self._expand_importance(x, importance))

    def _expand_importance(self, x: torch.Tensor, importance: torch.Tensor) -> torch.Tensor:
        k = x.shape[-1]
        imp = importance.to(device=x.device, dtype=torch.float32)
        if not bool(torch.isfinite(imp).all()):
            raise ValueError(f"{self.name}: importance contains NaN or infinity.")
        if imp.ndim == 1 and imp.shape[0] == k:
            return imp.expand(x.shape)
        if x.ndim >= 2 and imp.shape == (*x.shape[:-2], k):
            return imp.unsqueeze(-2).expand(x.shape)
        raise ValueError(
            f"{self.name}: importance of shape {tuple(importance.shape)} does not fit a tensor of shape "
            f"{tuple(x.shape)}; expected ({k},) or {(*x.shape[:-2], k)}."
        )

    def dequantize(self, packed: torch.Tensor) -> torch.Tensor:
        """Decode a ``uint8`` tensor produced by :meth:`quantize` back into ``float32`` of shape ``(..., K)``."""
        if packed.dtype != torch.uint8:
            raise ValueError(f"{self.name}: expected a uint8 tensor, got {packed.dtype}.")
        if packed.shape[-1] % self.type_size != 0:
            raise ValueError(
                f"{self.name}: last dimension {packed.shape[-1]} is not a multiple of the type size {self.type_size}."
            )
        return self._dequantize(packed)

    @abstractmethod
    def _quantize(self, x: torch.Tensor, importance: torch.Tensor | None) -> torch.Tensor:
        """Encode float32 ``x``; ``importance`` is ``None`` or has the same shape as ``x``."""
        ...

    @abstractmethod
    def _dequantize(self, packed: torch.Tensor) -> torch.Tensor: ...


def sequential_sum(t: torch.Tensor) -> torch.Tensor:
    """Sum over the last dim in float32, left to right, like the scalar C loops (torch's own reduction reorders)."""
    acc = torch.zeros(t.shape[:-1], dtype=torch.float32, device=t.device)
    for j in range(t.shape[-1]):
        acc = acc + t[..., j]
    return acc


def round_half_away(t: torch.Tensor) -> torch.Tensor:
    """C ``roundf``: ties go away from zero (``torch.round`` ties to even; ``floor(|t| + 0.5)`` misrounds 0.49999997)."""
    truncated = t.trunc()
    # t - trunc(t) is exact in float32, so the comparison with 0.5 is exact too.
    away = (t - truncated).abs() >= 0.5
    return truncated + torch.where(away, torch.sign(t), torch.zeros_like(t))


def fp16_to_bytes(t: torch.Tensor) -> torch.Tensor:
    """``(..., 1)`` float tensor -> ``(..., 2)`` uint8, little endian IEEE fp16."""
    return t.to(torch.float16).contiguous().view(torch.uint8)


def bytes_to_fp16(b: torch.Tensor) -> torch.Tensor:
    """``(..., 2)`` uint8 -> ``(..., 1)`` float32 holding the fp16 value."""
    return b.contiguous().view(torch.float16).to(torch.float32)
