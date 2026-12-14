#
# Portions of this file are adapted from AMD Hyperloom:
# https://github.com/AMD-AGI/Hyperloom/blob/main/src/hyperloom/orchestrator/kernel/roofline_ceiling.py
#
# MIT License
#
# Copyright (c) 2026 Advanced Micro Devices, Inc.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# Modifications copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Pure GEMM, MoE and attention formulas; independent of search and runtimes."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class OpDtypeInfo:
    """GEMM compute dtypes plus idealized HBM payload widths."""

    weight_bpe: float
    input_bpe: float
    input_compute_bpe: float
    output_bpe: float
    weight_dtype: str
    input_dtype: str
    output_dtype: str
    # Logical operand width excludes scales and other weight storage overhead.
    # Attention cores have no GEMM weight operand and retain the zero default.
    weight_compute_bpe: float = 0.0


def _gemm_flops(M: int, N: int, K: int) -> float:
    """FLOPs for a bias-free matrix multiply."""
    return 2.0 * M * N * K


def _gemm_bytes(
    M: int,
    N: int,
    K: int,
    weight_bpe: float,
    act_bpe: float | None = None,
    output_bpe: float | None = None,
) -> float:
    """HBM bytes to read activation/weight and write the GEMM output."""
    input_bytes = act_bpe if act_bpe is not None else weight_bpe
    output_bytes = output_bpe if output_bpe is not None else input_bytes
    return M * K * input_bytes + K * N * weight_bpe + M * N * output_bytes


def _mla_decode_flops(batch: int, local_heads: int, kv_seq: int, latent: int, rope: int) -> float:
    """Absorbed QK (latent + RoPE) and PV (latent) work on one TP rank."""
    return 2.0 * batch * local_heads * kv_seq * (2 * latent + rope)


def _mla_decode_bytes(
    batch: int,
    local_heads: int,
    kv_seq: int,
    latent: int,
    rope: int,
    activation_bpe: float,
    latent_bpe: float,
    rope_bpe: float,
) -> float:
    """One ideal cache read per TP rank, shared by all local heads and QK/PV.

    Query reads and latent output writes are separate from the compressed
    cache. Cache insertion and the two absorbed projection BMMs are timed by
    the caller, not by this core formula.
    """
    return (
        batch * kv_seq * (latent * latent_bpe + rope * rope_bpe)
        + batch * local_heads * (2 * latent + rope) * activation_bpe
    )


def _fused_moe_flops(M: int, K: int, N: int, topk: int) -> float:
    """FLOPs for gate/up/down projections plus top-k expert aggregation."""
    gate_and_up = 2.0 * M * K * N * topk * 2
    down = 2.0 * M * K * N * topk
    aggregation = M * K * (2 * topk - 1)
    return gate_and_up + down + aggregation


def _fused_moe_bytes(
    M: int,
    K: int,
    N: int,
    num_experts: int,
    topk: int,
    weight_bpe: float,
    act_bpe: float | None = None,
    output_bpe: float | None = None,
) -> float:
    """HBM bytes for a gated FusedMoE using expected distinct experts."""
    input_bytes = act_bpe if act_bpe is not None else weight_bpe
    output_bytes = output_bpe if output_bpe is not None else input_bytes
    active_experts = num_experts * (1.0 - ((num_experts - topk) / num_experts) ** M)
    return (
        M * K * input_bytes
        + active_experts * N * K * weight_bpe * 2
        + active_experts * N * K * weight_bpe
        + M * K * output_bytes
    )


def _sdpa_flops(
    B: int,
    N_Q: int,
    H_Q: int,
    N_KV: int,
    H_KV: int,
    d_h_qk: int,
    d_h_v: int,
    causal: bool,
) -> float:
    """FLOPs for QK-transpose and probability-V matrix multiplications."""
    del H_KV  # KV heads affect storage, while every query head still computes.
    flops_qk = B * H_Q * (2.0 * N_Q * N_KV * d_h_qk)
    flops_pv = B * H_Q * (2.0 * N_Q * d_h_v * N_KV)
    total = flops_qk + flops_pv
    if causal and N_Q == N_KV:
        total /= 2.0
    return total


def _sdpa_bytes(
    B: int,
    N_Q: int,
    H_Q: int,
    N_KV: int,
    H_KV: int,
    d_h_qk: int,
    d_h_v: int,
    causal: bool,
    bpe: float,
    *,
    kv_bpe: float | None = None,
    output_bpe: float | None = None,
) -> float:
    """HBM bytes to read Q/K/V and write the fused SDPA output.

    ``kv_bpe`` extends Hyperloom's single-dtype formula so a mix-precision
    config can model an FP8 KV cache with native Q/output activations.
    """
    del causal  # Masking changes arithmetic, not the logical Q/K/V tensor IO.
    kv_bytes = bpe if kv_bpe is None else kv_bpe
    out_bytes = bpe if output_bpe is None else output_bpe
    return float(
        B * N_Q * H_Q * d_h_qk * bpe
        + B * N_KV * H_KV * d_h_qk * kv_bytes
        + B * N_KV * H_KV * d_h_v * kv_bytes
        + B * N_Q * H_Q * d_h_v * out_bytes
    )


def _linear_attention_flops(
    B: int,
    S: int,
    H: int,
    H_V: int,
    d_k: int,
    d_v: int,
) -> float:
    """Ideal Gated-Delta recurrent FLOPs for decode or prefill tokens.

    Dominant work follows the packed decode recurrence: state decay (1),
    state-key reduction (2), rank-1 state update (2), and state-query
    reduction (2) per state element. Q/K L2 normalization and vector gates are
    included as lower-order terms. Prefill applies the same mathematical work
    across ``S`` tokens; chunk-kernel-specific intermediates are omitted.
    """
    state_work = B * S * H_V * d_v * d_k
    qk_norm = 6.0 * B * S * H_V * d_k
    vector_gates = 2.0 * B * S * H_V * d_v
    return 7.0 * state_work + qk_norm + vector_gates


def _linear_attention_bytes(
    B: int,
    S: int,
    H: int,
    H_V: int,
    d_k: int,
    d_v: int,
    activation_bpe: float,
    output_bpe: float,
    state_bpe: float = 4.0,
) -> float:
    """Ideal Gated-Delta HBM traffic with one state read/write per sequence.

    Counts packed Q/K/V plus a/b, A_log/dt_bias, output, and the FP32 recurrent
    state. The state is held across all ``S`` prefill tokens in this ideal
    model; Conv1D and chunk-algorithm intermediate buffers are intentionally
    excluded.
    """
    qkv_elems = B * S * (2 * H * d_k + H_V * d_v)
    gate_elems = 2 * B * S * H_V
    output_elems = B * S * H_V * d_v
    state_elems = B * H_V * d_v * d_k
    parameter_bytes = 2 * H_V * 4.0  # A_log + dt_bias are FP32.
    state_index_bytes = B * 8.0
    return (
        (qkv_elems + gate_elems) * activation_bpe
        + output_elems * output_bpe
        + 2 * state_elems * state_bpe
        + parameter_bytes
        + state_index_bytes
    )


@dataclass(frozen=True)
class OpBreakdown:
    """One logical operator's roofline contribution.

    FLOPs and bytes are totals across the TP group, including replicas.
    Divide by ``num_gpus`` for per-rank work; time uses the matching group
    bandwidth/compute. ``tp_layout`` identifies explicit MLA placement.
    """

    name: str
    op_type: str
    partition: str
    mode: str
    weight_bpe: float
    input_bpe: float
    input_compute_bpe: float
    output_bpe: float
    weight_dtype: str
    input_dtype: str
    output_dtype: str
    flops: float
    bytes_moved: float
    ai: float
    time_s: float
    bound: str
    pct_time: float
    tp_layout: str = "ideal_sharded"


@dataclass(frozen=True)
class OpRooflineResult:
    """Bottom-up decode/prefill ceilings and operator details."""

    decode_tok_per_s: float
    decode_mem_tok_per_s: float
    decode_cmp_tok_per_s: float
    ops: tuple[OpBreakdown, ...]
    bound_kind: str
    prefill_tok_per_s: float = 0.0
    prefill_mem_tok_per_s: float = 0.0
    prefill_cmp_tok_per_s: float = 0.0
    prefill_bound_kind: str = "unknown"
    prefill_ops: tuple[OpBreakdown, ...] = ()
