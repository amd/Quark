#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

"""Equivalence test for batched per-expert Qronos.

The fused-experts Qronos path quantizes all E experts of a fused MoE projection in one batched
pass ([E, rows, cols] weights, [E, cols, cols] H and G matrices). This test pins that batched
path against an independent oracle: the pristine 2-D Qronos algorithm (the code as it shipped
before the batching change) run once per expert in a plain Python loop.

The oracle is copied from the pre-change algorithm (see
``git show <pre-batch>:quark/torch/algorithm/qronos/qronos.py``) and shares nothing with the
batched implementation except the leaf fake-quant primitive and the observer's per-group scale
math. Everything the batching touched -- H/G capture, activation ordering, power-iteration
damping, the first-column Qronos step, the Sherman-Morrison inverse update and the error-feedback
core -- is reimplemented on the 2-D path, so any divergence localizes to the batch dimension.
"""

from __future__ import annotations

import copy
import math

import pytest
import torch

from quark.common.utils.testing_utils import require_torch_higher_or_equal, skip_if_no_gpu, torch_device
from quark.torch.algorithm.qronos.qronos import Qronos
from quark.torch.quantization import QLayerConfig
from quark.torch.quantization.config.config import QTensorConfig
from quark.torch.quantization.config.type import Dtype, QSchemeType, RoundType, ScaleType
from quark.torch.quantization.nn.modules.quantize_fused_experts import QuantBatchedExpertLinear
from quark.torch.quantization.observer.observer import PerGroupMinMaxObserver
from quark.torch.quantization.tensor_quantize import FakeQuantizeBase

CPU = torch.device("cpu")


# --------------------------------------------------------------------------------------------
# Oracle: pristine 2-D Qronos (pre-batching), one expert at a time.
# --------------------------------------------------------------------------------------------
def _power_iteration_2d(H: torch.Tensor, num_iterations: int, eps: float = 1e-12) -> float:
    torch_default_device = torch.tensor([0]).device
    b_k_device = CPU if torch_default_device == CPU else H.device
    b_k = torch.ones(H.shape[1], device=b_k_device)
    c_k = H.max().abs()
    H_k = (H / c_k).to(b_k.device)
    for _ in range(num_iterations):
        b_k1 = torch.mv(H_k, b_k)
        b_k1_norm = torch.norm(b_k1)
        b_k = b_k1 / (b_k1_norm + eps)
    return (torch.dot(b_k, torch.mv(H_k, b_k)) * c_k).item()


def _get_quantizer_2d(group_size, static_groups, quantizers, W, i1, i, now_idx, scale, zero, actorder, perm):
    quantizer = quantizers[0]
    if group_size is not None and group_size > 0:
        if not static_groups:
            if (i1 + i) % group_size == 0:
                quantizer = quantizers[0]
                quantizer.observer.reset_min_max_vals()
                quantizer.observe(W[:, (i1 + i) : (i1 + i + group_size)])
            if ((i1 + i) // group_size) - now_idx == -1:
                scale.append(quantizer.scale)
                zero.append(quantizer.zero_point)
                now_idx += 1
        else:
            idx = i1 + i
            if actorder:
                idx = perm[idx]
            quantizer = quantizers[idx // group_size]
    return quantizer


def _ref_qronos_quantize_2d(
    W: torch.Tensor,
    H: torch.Tensor,
    G: torch.Tensor,
    quant_template: FakeQuantizeBase,
    group_size: int,
    blocksize: int,
    alpha: float,
    beta: float,
    actorder: bool,
) -> torch.Tensor:
    W = W.clone().float()
    H = H.clone()
    G = G.clone()
    device = W.device
    columns = W.shape[1]

    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0

    quantizers: list[FakeQuantizeBase] = []
    for i in range(0, columns, group_size):
        q = copy.deepcopy(quant_template)
        q.observe(W[:, i : (i + group_size)])
        quantizers.append(q)

    perm = invperm = None
    if actorder:
        perm = torch.argsort(torch.diag(H), descending=True)
        W = W[:, perm]
        H = H[perm][:, perm]
        G = G[perm][:, perm]
        invperm = torch.argsort(perm)

    Hinv = H.clone()
    damp = alpha * _power_iteration_2d(H, 30)
    diag = torch.arange(columns, device=device)
    Hinv[diag, diag] += damp
    Hinv = torch.linalg.cholesky(Hinv)
    Hinv = torch.cholesky_inverse(Hinv)

    Q = torch.zeros_like(W)

    if group_size is not None and group_size > 0:
        first_idx = perm[0] if actorder else 0
        quantizer = quantizers[first_idx // group_size]
    else:
        quantizer = quantizers[0]

    Dhi_0 = 0 if H[0, 0] == 0 else 1.0 / H[0, 0]
    H_0 = H[0, :].clone()
    H_0[0] = 0

    Gw = W.matmul(G[:, 0] * Dhi_0)
    Hv = W.matmul(H_0 * Dhi_0)
    q_arg = Gw - Hv
    q_0 = quantizer.fake_quantize_with_qparams(
        q_arg.unsqueeze(1), scale=quantizer.scale, zero_point=quantizer.zero_point
    ).squeeze(1)
    Q[:, 0] = q_0

    A = Hinv[1:, 1:]
    c = Hinv[0, 0]
    b = Hinv[1:, [0]]
    A -= (b.matmul(b.T)) / c
    Hinv = A

    diag_damp = torch.diag(torch.full(size=(columns,), fill_value=damp, device=device))
    G_damp = G + diag_damp
    Gw = W.matmul(G_damp[:, 1:] @ Hinv)
    Hq = q_0.unsqueeze(1).matmul(H[:1, 1:] @ Hinv)
    W[:, 1:] = Gw - Hq

    scale: list[torch.Tensor] = []
    zero: list[torch.Tensor] = []
    now_idx = 1

    L = torch.linalg.cholesky(Hinv * beta, upper=True) / math.sqrt(beta)

    for i1 in range(1, columns, blocksize):
        i2 = min(i1 + blocksize, columns)
        count = i2 - i1

        W1 = W[:, i1:i2]
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = L[i1 - 1 : i2 - 1, i1 - 1 : i2 - 1]

        for i in range(count):
            w = W1[:, i]
            d = Hinv1[i, i]
            quantizer = _get_quantizer_2d(group_size, True, quantizers, W, i1, i, now_idx, scale, zero, actorder, perm)
            q = quantizer.fake_quantize_with_qparams(
                w.unsqueeze(1), scale=quantizer.scale, zero_point=quantizer.zero_point
            ).squeeze(1)
            Q1[:, i] = q
            err1 = (w - q) / d
            W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
            Err1[:, i] = err1

        Q[:, i1:i2] = Q1
        W[:, i2:] -= Err1.matmul(L[i1 - 1 : i2 - 1, i2 - 1 :])

    if actorder:
        Q = Q[:, invperm]
    return Q


def _hessian(x: torch.Tensor) -> torch.Tensor:
    """H for one expert from a single calib batch (matches add_batch_quantized, one batch)."""
    inp = x.t()
    nsamples = inp.shape[1]
    return inp.matmul(inp.t()).float() / nsamples


def _gmat(x_orig: torch.Tensor, x_q: torch.Tensor) -> torch.Tensor:
    """G = X @ Xq^T for one expert from a single batch (matches add_batch_nonquantized)."""
    o = x_orig.t().float()
    q = x_q.t().float()
    nsamples = q.shape[1]
    return o.matmul(q.t()) / nsamples


def _build_weight_spec(group_size: int, symmetric: bool) -> QTensorConfig:
    return QTensorConfig(
        dtype=Dtype.int4,
        qscheme=QSchemeType.per_group,
        observer_cls=PerGroupMinMaxObserver,
        symmetric=symmetric,
        scale_type=ScaleType.float,
        round_method=RoundType.half_even,
        group_size=group_size,
        ch_axis=-1,
        is_dynamic=False,
    )


@require_torch_higher_or_equal("2.6")
@skip_if_no_gpu
@pytest.mark.parametrize("actorder", [False, True])
@pytest.mark.parametrize("symmetric", [True, False])
def test_batched_qronos_matches_pristine_per_expert(actorder: bool, symmetric: bool) -> None:
    torch.manual_seed(0)
    device = torch_device

    E, rows, cols = 4, 48, 64
    group_size, blocksize, n_tokens, alpha, beta = 32, 16, 256, 1e-3, 1e4

    W_full = torch.randn(E, rows, cols, device=device)
    Xq = [torch.randn(n_tokens, cols, device=device) for _ in range(E)]
    Xo = [Xq[e] + 0.05 * torch.randn(n_tokens, cols, device=device) for e in range(E)]

    cfg = QLayerConfig(weight=_build_weight_spec(group_size, symmetric))
    layer = QuantBatchedExpertLinear(E, rows, cols, device, cfg).to(device)
    layer.weight.data.copy_(W_full)

    qronos = Qronos(layer)
    quant_template = copy.deepcopy(qronos.quantizer)
    quant_template.observer.keep_dims = None  # oracle runs the pristine 2-D reduction

    dummy_out = torch.empty(n_tokens, rows, device=device)
    for e in range(E):
        qronos.add_batch_quantized(Xq[e], dummy_out, "gate_up_proj", expert_idx=torch.tensor(e))
        qronos.add_batch_nonquantized(Xo[e], dummy_out, "gate_up_proj", expert_idx=torch.tensor(e))

    assert tuple(qronos.H.shape) == (E, cols, cols)
    assert tuple(qronos.G.shape) == (E, cols, cols)

    H_ref = [qronos.H[e].clone() for e in range(E)]
    G_ref = [qronos.G[e].clone() for e in range(E)]

    qronos.quantize(
        blocksize=blocksize,
        alpha=alpha,
        beta=beta,
        group_size=group_size,
        actorder=actorder,
        static_groups=True,
    )
    Q_batched = layer.weight.data
    assert tuple(Q_batched.shape) == (E, rows, cols)
    assert torch.isfinite(Q_batched).all()

    for e in range(E):
        Q_ref = _ref_qronos_quantize_2d(
            W_full[e], H_ref[e], G_ref[e], quant_template, group_size, blocksize, alpha, beta, actorder
        )
        torch.testing.assert_close(Q_batched[e], Q_ref, rtol=1e-4, atol=1e-4)


def _prepare_batched_qronos(
    *,
    num_experts: int,
    rows: int,
    cols: int,
    group_size: int,
    n_tokens: int,
    device: torch.device,
    warm_experts: list[int] | None = None,
) -> tuple[QuantBatchedExpertLinear, Qronos, torch.Tensor]:
    """Build a fused-expert layer, fill H/G for warm experts, return (layer, qronos, W_full)."""
    torch.manual_seed(0)
    warm = list(range(num_experts)) if warm_experts is None else warm_experts
    W_full = torch.randn(num_experts, rows, cols, device=device)
    cfg = QLayerConfig(weight=_build_weight_spec(group_size, symmetric=False))
    layer = QuantBatchedExpertLinear(num_experts, rows, cols, device, cfg).to(device)
    layer.weight.data.copy_(W_full)

    qronos = Qronos(layer)
    dummy_out = torch.empty(n_tokens, rows, device=device)
    for e in warm:
        xq = torch.randn(n_tokens, cols, device=device)
        xo = xq + 0.05 * torch.randn(n_tokens, cols, device=device)
        qronos.add_batch_quantized(xq, dummy_out, "gate_up_proj", expert_idx=torch.tensor(e))
        qronos.add_batch_nonquantized(xo, dummy_out, "gate_up_proj", expert_idx=torch.tensor(e))
    return layer, qronos, W_full


@require_torch_higher_or_equal("2.6")
@skip_if_no_gpu
def test_batched_qronos_cold_expert_uses_rtn_instead_of_zeroing() -> None:
    """An expert with nsamples==0 must keep non-zero weights (identity H/G → RTN)."""
    device = torch_device
    E, rows, cols, group_size = 3, 32, 64, 32
    layer, qronos, W_full = _prepare_batched_qronos(
        num_experts=E,
        rows=rows,
        cols=cols,
        group_size=group_size,
        n_tokens=128,
        device=device,
        warm_experts=[0, 1],  # expert 2 stays cold
    )
    assert float(qronos.nsamples[2]) == 0.0

    qronos.quantize(blocksize=16, alpha=1e-3, beta=1e4, group_size=group_size, actorder=False, static_groups=True)

    cold_q = layer.weight.data[2]
    assert torch.isfinite(cold_q).all()
    assert not torch.equal(cold_q, torch.zeros_like(cold_q))
    # Still a quantized weight: not bit-identical to the original float, but in the same ballpark.
    assert torch.allclose(cold_q.float(), W_full[2].float(), atol=0.5, rtol=0)


@require_torch_higher_or_equal("2.6")
@skip_if_no_gpu
def test_batched_qronos_expert_chunk_matches_full_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    """QUARK_QRONOS_EXPERT_CHUNK>0 with static per-group must chunk and match a full-batch solve."""
    import quark.torch.algorithm.qronos.qronos as qronos_mod

    device = torch_device
    E, rows, cols, group_size = 4, 32, 64, 32
    kwargs = dict(num_experts=E, rows=rows, cols=cols, group_size=group_size, n_tokens=128, device=device)

    layer_full, q_full, _ = _prepare_batched_qronos(**kwargs)
    monkeypatch.setattr(qronos_mod, "QUARK_QRONOS_EXPERT_CHUNK", 0)
    q_full.quantize(blocksize=16, alpha=1e-3, beta=1e4, group_size=group_size, actorder=False, static_groups=True)
    Q_full = layer_full.weight.data.clone()

    layer_chunk, q_chunk, _ = _prepare_batched_qronos(**kwargs)
    monkeypatch.setattr(qronos_mod, "QUARK_QRONOS_EXPERT_CHUNK", 2)
    q_chunk.quantize(blocksize=16, alpha=1e-3, beta=1e4, group_size=group_size, actorder=False, static_groups=True)
    Q_chunk = layer_chunk.weight.data

    torch.testing.assert_close(Q_chunk, Q_full, rtol=0, atol=0)


@require_torch_higher_or_equal("2.6")
@skip_if_no_gpu
def test_batched_qronos_expert_chunk_warns_when_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    """CHUNK>0 with static_groups=False must warn and keep the full-batch path."""
    import quark.torch.algorithm.qronos.qronos as qronos_mod

    device = torch_device
    E, rows, cols, group_size = 4, 32, 64, 32
    layer, qronos, _ = _prepare_batched_qronos(
        num_experts=E, rows=rows, cols=cols, group_size=group_size, n_tokens=128, device=device
    )
    monkeypatch.setattr(qronos_mod, "QUARK_QRONOS_EXPERT_CHUNK", 2)
    warnings: list[str] = []
    monkeypatch.setattr(qronos_mod.logger, "warning", lambda msg, *args, **kwargs: warnings.append(str(msg)))

    qronos.quantize(blocksize=16, alpha=1e-3, beta=1e4, group_size=group_size, actorder=False, static_groups=False)

    assert any("QUARK_QRONOS_EXPERT_CHUNK" in msg and "ignored" in msg for msg in warnings)
    assert torch.isfinite(layer.weight.data).all()
