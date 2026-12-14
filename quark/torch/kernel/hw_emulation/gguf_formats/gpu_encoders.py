#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Fused GPU encoders for the GGUF formats Q4_K, Q5_K, Q5_1, IQ4_NL and Q8_0.

The kernels live in ``csrc/gguf/gguf_encode.cu`` and are part of the ``hw_emulation`` extension (ops
``quark_hw_emulation.gguf_encode_*``). They reproduce the PyTorch reference encoders of this package op by op, so the
encoded bytes are identical on ROCm; they only fuse the thousands of tiny elementwise ops of the reference into one
launch.

The fused path is used on ROCm GPUs only. On CUDA the kernels compile but are not bit-exact with the reference (most of
the byte comparisons of ``test_gguf_gpu_encoders.py`` differ when the fused path is forced on an H100), so CUDA tensors
always use the PyTorch reference.

Every ``try_*`` function returns ``None`` when the fused op cannot be used (input not on a ROCm GPU, extension built
without GPU support or without these ops, ...), and the caller then runs the PyTorch reference on the same device.
Set ``QUARK_GGUF_DISABLE_FUSED_ENCODERS=1`` to always use the reference.
"""

from __future__ import annotations

import functools
import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch

from quark.torch.kernel.hw_emulation.extensions import kernel_ext
from quark.torch.kernel.hw_emulation.gguf_formats.kquant import KQuantParams

_REQUIRED_OPERATIONS = ("gguf_encode_kquant", "gguf_encode_q5_1", "gguf_encode_iq4_nl", "gguf_encode_q8_0")

# Set by :func:`disabled` while the PyTorch reference encoders must be used.
_fused_encoders_disabled = False


@functools.cache
def load_fused_operations() -> Any | None:
    """
    Return the ``quark_hw_emulation`` op namespace if it provides the fused GGUF encoders.

    The result is cached for the lifetime of the process, including the value of the environment variable
    ``QUARK_GGUF_DISABLE_FUSED_ENCODERS`` at the time of the first call.

    :return: The op namespace of the ``hw_emulation`` extension, or ``None`` if the fused encoders are disabled
        through ``QUARK_GGUF_DISABLE_FUSED_ENCODERS=1`` or the extension was built without them.
    """
    if os.environ.get("QUARK_GGUF_DISABLE_FUSED_ENCODERS") == "1":
        return None
    for operation_name in _REQUIRED_OPERATIONS:
        if not hasattr(kernel_ext, operation_name):
            return None
    return kernel_ext


@contextmanager
def disabled() -> Iterator[None]:
    """
    Run the PyTorch reference encoders inside the ``with`` block (for tests and debugging).

    The previous state is restored when the block exits, also if it raises.

    :return: A context manager.
    """
    global _fused_encoders_disabled
    previous_state = _fused_encoders_disabled
    _fused_encoders_disabled = True
    try:
        yield
    finally:
        _fused_encoders_disabled = previous_state


def _fused_operations_for(weight: torch.Tensor) -> Any | None:
    """Return the fused op namespace if ``weight`` can be encoded by it, else ``None``."""
    if _fused_encoders_disabled:
        return None
    # The kernels are bit-exact on ROCm only. A CUDA GPU keeps the PyTorch reference.
    is_rocm_tensor = weight.is_cuda and torch.version.hip is not None
    if not (is_rocm_tensor and weight.dtype == torch.float32 and weight.numel() > 0):
        return None
    return load_fused_operations()


def _compact_importance(weight: torch.Tensor, importance: torch.Tensor | None) -> tuple[torch.Tensor, int] | None:
    """
    Compact the broadcast importance to ``(compact_importance, rows_per_matrix)`` for the fused ops.

    :param torch.Tensor weight: The float32 tensor to encode, of shape ``(..., rows, columns)`` or ``(columns,)``.
    :param torch.Tensor | None importance: The importance of ``weight``, broadcast to its shape, or ``None``.

    :return: The compact importance of shape ``(..., 1, columns)`` (``(columns,)`` for a 1-D ``weight``, an empty
        tensor if ``importance`` is ``None``) and the number of rows per matrix, or ``None`` if ``importance`` is not
        a per-matrix broadcast of a vector.
    """
    if importance is None:
        return torch.empty(0, dtype=torch.float32, device=weight.device), 1
    if importance.shape != weight.shape or importance.dtype != torch.float32 or importance.device != weight.device:
        return None
    if weight.ndim == 1:
        return importance.contiguous(), 1
    if importance.stride(-2) != 0 and weight.shape[-2] != 1:
        return None
    return importance[..., :1, :].contiguous(), weight.shape[-2]


def try_kquant(
    weight: torch.Tensor, importance: torch.Tensor | None, params: KQuantParams, is_q5: bool
) -> torch.Tensor | None:
    """
    Encode ``weight`` as Q4_K or Q5_K with the fused kernel.

    :param torch.Tensor weight: The tensor to encode, of shape ``(..., columns)`` with ``columns`` a multiple of 256.
    :param torch.Tensor | None importance: The importance of ``weight``, broadcast to its shape, or ``None``.
    :param KQuantParams params: The format constants (``Q4_K_PARAMS`` or ``Q5_K_PARAMS``).
    :param bool is_q5: ``True`` for Q5_K, ``False`` for Q4_K.

    :return: The encoded blocks of shape ``(..., bytes_per_row)`` as uint8, or ``None`` if the fused kernel cannot be
        used for these inputs.
    """
    operations = _fused_operations_for(weight)
    compact = None if operations is None else _compact_importance(weight, importance)
    if operations is None or compact is None:
        return None
    compact_importance, rows_per_matrix = compact
    encoded: torch.Tensor = operations.gguf_encode_kquant(
        weight.contiguous(),
        compact_importance,
        rows_per_matrix,
        params.level_max,
        params.ref_rmin,
        params.ref_nstep,
        int(params.clamp_impl_scales),
        int(is_q5),
    )
    return encoded.reshape(*weight.shape[:-1], -1)


def try_q5_1(weight: torch.Tensor, importance: torch.Tensor | None) -> torch.Tensor | None:
    """
    Encode ``weight`` as Q5_1 with the fused kernel.

    :param torch.Tensor weight: The tensor to encode, of shape ``(..., columns)`` with ``columns`` a multiple of 32.
    :param torch.Tensor | None importance: The importance of ``weight``, broadcast to its shape, or ``None``.

    :return: The encoded blocks of shape ``(..., bytes_per_row)`` as uint8, or ``None`` if the fused kernel cannot be
        used for these inputs.
    """
    operations = _fused_operations_for(weight)
    compact = None if operations is None else _compact_importance(weight, importance)
    if operations is None or compact is None:
        return None
    compact_importance, rows_per_matrix = compact
    encoded: torch.Tensor = operations.gguf_encode_q5_1(weight.contiguous(), compact_importance, rows_per_matrix)
    return encoded.reshape(*weight.shape[:-1], -1)


def try_iq4_nl(weight: torch.Tensor, importance: torch.Tensor | None) -> torch.Tensor | None:
    """
    Encode ``weight`` as IQ4_NL with the fused kernel.

    :param torch.Tensor weight: The tensor to encode, of shape ``(..., columns)`` with ``columns`` a multiple of 32.
    :param torch.Tensor | None importance: The importance of ``weight``, broadcast to its shape, or ``None``.

    :return: The encoded blocks of shape ``(..., bytes_per_row)`` as uint8, or ``None`` if the fused kernel cannot be
        used for these inputs.
    """
    operations = _fused_operations_for(weight)
    compact = None if operations is None else _compact_importance(weight, importance)
    if operations is None or compact is None:
        return None
    compact_importance, rows_per_matrix = compact
    encoded: torch.Tensor = operations.gguf_encode_iq4_nl(weight.contiguous(), compact_importance, rows_per_matrix)
    return encoded.reshape(*weight.shape[:-1], -1)


def try_q8_0(weight: torch.Tensor) -> torch.Tensor | None:
    """
    Encode ``weight`` as Q8_0 with the fused kernel (Q8_0 ignores the importance).

    :param torch.Tensor weight: The tensor to encode, of shape ``(..., columns)`` with ``columns`` a multiple of 32.

    :return: The encoded blocks of shape ``(..., bytes_per_row)`` as uint8, or ``None`` if the fused kernel cannot be
        used for this input.
    """
    operations = _fused_operations_for(weight)
    if operations is None:
        return None
    encoded: torch.Tensor = operations.gguf_encode_q8_0(weight.contiguous())
    return encoded.reshape(*weight.shape[:-1], -1)
