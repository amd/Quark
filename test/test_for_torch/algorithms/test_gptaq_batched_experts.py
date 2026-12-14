#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

"""Equivalence test for batched per-expert GPTAQ.

The fused-experts GPTAQ path quantizes all E experts of a fused MoE projection in one batched
pass ([E, rows, cols] weights, [E, cols, cols] Hessians and ∆(XXᵀ) matrices). This test pins
that batched path against an independent oracle: the pristine 2-D GPTAQ algorithm (the code as
it shipped before the batching change) run once per expert in a plain Python loop.

The oracle below is copied from the pre-change algorithm (see
``git show <pre-batch>:quark/torch/algorithm/gptaq/gptaq.py``) and shares nothing with the
batched implementation except the leaf fake-quant primitive and the observer's per-group scale
math. Everything the batching touched -- Hessian / ∆(XXᵀ) capture, activation ordering, the P
correction term, group-scale selection and the error-feedback core -- is reimplemented on the
2-D path, so any divergence localizes to the batch dimension.
"""

from __future__ import annotations

import copy

import pytest
import torch

from quark.common.utils.testing_utils import require_torch_higher_or_equal, skip_if_no_gpu, torch_device
from quark.torch.algorithm.gptaq.gptaq import Gptaq
from quark.torch.quantization import QLayerConfig
from quark.torch.quantization.config.config import QTensorConfig
from quark.torch.quantization.config.type import Dtype, QSchemeType, RoundType, ScaleType
from quark.torch.quantization.nn.modules.quantize_fused_experts import QuantBatchedExpertLinear
from quark.torch.quantization.nn.modules.quantize_linear import QuantLinear
from quark.torch.quantization.observer.observer import PerGroupMinMaxObserver
from quark.torch.quantization.tensor_quantize import FakeQuantizeBase


# --------------------------------------------------------------------------------------------
# Oracle: pristine 2-D GPTAQ (pre-batching), one expert at a time.
# --------------------------------------------------------------------------------------------
def _ref_gptaq_quantize_2d(
    W: torch.Tensor,
    H: torch.Tensor,
    delta_X_Xt: torch.Tensor,
    quant_template: FakeQuantizeBase,
    group_size: int,
    blocksize: int,
    percdamp: float,
    alpha: float,
    actorder: bool,
) -> torch.Tensor:
    """Run the pristine 2-D GPTAQ pipeline on a single expert and return its quantized weight."""
    W = W.clone().float()
    H = H.clone()
    delta_X_Xt = delta_X_Xt.clone()
    columns = W.shape[1]

    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    delta_X_Xt[:, dead] = 0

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
        delta_X_Xt = delta_X_Xt[perm][:, perm]
        invperm = torch.argsort(perm)

    Q = torch.zeros_like(W)

    damp = percdamp * torch.mean(torch.diag(H))
    diag = torch.arange(columns, device=W.device)
    H[diag, diag] += damp
    Hinv = torch.linalg.cholesky(H)
    Hinv = torch.cholesky_inverse(Hinv)
    Hinv = torch.linalg.cholesky(Hinv, upper=True)

    L = Hinv.T
    P = alpha * ((delta_X_Xt @ L).triu_(diagonal=1)) @ L.T

    for i1 in range(0, columns, blocksize):
        i2 = min(i1 + blocksize, columns)
        count = i2 - i1

        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        L1T = L.T[i1:i2, i1:i2]
        P1 = P[i1:i2, i1:i2]

        for i in range(count):
            w = W1[:, i]
            d = L1T[i, i]

            idx = i1 + i
            if actorder:
                idx = perm[idx]
            quantizer = quantizers[idx // group_size]

            q = quantizer.fake_quantize_with_qparams(
                w.unsqueeze(1), scale=quantizer.scale, zero_point=quantizer.zero_point
            ).squeeze(1)
            Q1[:, i] = q
            err1 = (w - q) / d
            W1[:, i:] -= err1.unsqueeze(1).matmul(L1T[i, i:].unsqueeze(0)) - w.unsqueeze(1).matmul(
                P1[i, i:].unsqueeze(0)
            )
            Err1[:, i] = err1

        Q[:, i1:i2] = Q1
        W[:, i2:] -= Err1.matmul(L.T[i1:i2, i2:]) - W1.matmul(P[i1:i2, i2:])

    if actorder:
        Q = Q[:, invperm]
    return Q


def _hessian(x: torch.Tensor) -> torch.Tensor:
    """H for one expert from a single calibration batch (matches add_batch_quantized, one batch)."""
    inp = x.t()
    nsamples = inp.shape[1]
    inp = (2.0 / nsamples) ** 0.5 * inp.float()
    return inp.matmul(inp.t())


def _delta(x_q: torch.Tensor, x_orig: torch.Tensor) -> torch.Tensor:
    """∆(XXᵀ) for one expert from a single batch (matches add_batch_nonquantized, one batch)."""
    q = x_q.t()
    o = x_orig.t()
    nsamples = q.shape[1]
    q = (2.0 / nsamples) ** 0.5 * q.float()
    o = (2.0 / nsamples) ** 0.5 * o.float()
    return (o - q).matmul(q.t())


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
def test_batched_gptaq_matches_pristine_per_expert(actorder: bool, symmetric: bool) -> None:
    torch.manual_seed(0)
    device = torch_device

    E, rows, cols = 4, 48, 64
    group_size, blocksize, n_tokens, percdamp, alpha = 32, 16, 256, 0.01, 0.25

    W_full = torch.randn(E, rows, cols, device=device)
    Xq = [torch.randn(n_tokens, cols, device=device) for _ in range(E)]
    Xo = [Xq[e] + 0.05 * torch.randn(n_tokens, cols, device=device) for e in range(E)]

    cfg = QLayerConfig(weight=_build_weight_spec(group_size, symmetric))
    layer = QuantBatchedExpertLinear(E, rows, cols, device, cfg).to(device)
    layer.weight.data.copy_(W_full)

    gptaq = Gptaq(layer)
    quant_template = copy.deepcopy(gptaq.quantizer)
    # The oracle runs the pristine 2-D path, so its observer must reduce over the single ch_axis;
    # drop the batched keep_dims that _setup_quantizer sets on the shared quantizer.
    quant_template.observer.keep_dims = None

    dummy_out = torch.empty(n_tokens, rows, device=device)
    for e in range(E):
        # quantized then non-quantized for the same expert/batch, mirroring the processor's
        # one-sample-at-a-time collection (add_batch_nonquantized consumes the stored q_input).
        gptaq.add_batch_quantized(Xq[e], dummy_out, "gate_up_proj", expert_idx=torch.tensor(e))
        gptaq.add_batch_nonquantized(Xo[e], dummy_out, "gate_up_proj", expert_idx=torch.tensor(e))

    assert tuple(gptaq.H.shape) == (E, cols, cols)
    assert tuple(gptaq.delta_X_Xt.shape) == (E, cols, cols)

    H_ref = [gptaq.H[e].clone() for e in range(E)]
    delta_ref = [gptaq.delta_X_Xt[e].clone() for e in range(E)]

    gptaq.quantize(
        blocksize=blocksize,
        percdamp=percdamp,
        alpha=alpha,
        group_size=group_size,
        actorder=actorder,
        static_groups=True,
    )
    Q_batched = layer.weight.data
    assert tuple(Q_batched.shape) == (E, rows, cols)
    assert torch.isfinite(Q_batched).all()

    for e in range(E):
        Q_ref = _ref_gptaq_quantize_2d(
            W_full[e], H_ref[e], delta_ref[e], quant_template, group_size, blocksize, percdamp, alpha, actorder
        )
        torch.testing.assert_close(Q_batched[e], Q_ref, rtol=1e-4, atol=1e-4)


@require_torch_higher_or_equal("2.6")
@skip_if_no_gpu
def test_batched_gptaq_matches_unfused_linear_solver() -> None:
    """Fused [E, C, C] GPTAQ must match E independent QuantLinear solves on the same H / ∆."""
    torch.manual_seed(0)
    device = torch_device
    E, rows, cols = 4, 48, 64
    group_size, blocksize, n_tokens, percdamp, alpha = 32, 16, 256, 0.01, 0.25

    W_full = torch.randn(E, rows, cols, device=device)
    Xq = [torch.randn(n_tokens, cols, device=device) for _ in range(E)]
    Xo = [Xq[e] + 0.05 * torch.randn(n_tokens, cols, device=device) for e in range(E)]
    dummy_out = torch.empty(n_tokens, rows, device=device)

    cfg = QLayerConfig(weight=_build_weight_spec(group_size, True))
    layer = QuantBatchedExpertLinear(E, rows, cols, device, cfg).to(device)
    layer.weight.data.copy_(W_full)
    gptaq = Gptaq(layer)
    for e in range(E):
        gptaq.add_batch_quantized(Xq[e], dummy_out, "gate_up_proj", expert_idx=torch.tensor(e))
        gptaq.add_batch_nonquantized(Xo[e], dummy_out, "gate_up_proj", expert_idx=torch.tensor(e))
    H_ref = gptaq.H.clone()
    delta_ref = gptaq.delta_X_Xt.clone()
    nsamples_ref = gptaq.nsamples.clone().reshape(-1)

    gptaq.quantize(
        blocksize=blocksize,
        percdamp=percdamp,
        alpha=alpha,
        group_size=group_size,
        actorder=True,
        static_groups=True,
    )
    Q_batched = layer.weight.data.detach().float()

    Q_seq = []
    for e in range(E):
        linear = QuantLinear(cols, rows, device, False, cfg).to(device)
        linear.weight.data.copy_(W_full[e])
        algo = Gptaq(linear)
        algo.H.copy_(H_ref[e])
        algo.delta_X_Xt.copy_(delta_ref[e])
        # quantize() treats nsamples == 0 as a cold expert and replaces H with identity, so mirror the real count.
        algo.nsamples.copy_(nsamples_ref[e])
        algo.quantize(
            blocksize=blocksize,
            percdamp=percdamp,
            alpha=alpha,
            group_size=group_size,
            actorder=True,
            static_groups=True,
        )
        Q_seq.append(linear.weight.data.detach().float())
    torch.testing.assert_close(Q_batched, torch.stack(Q_seq), rtol=0, atol=0)


def _quantize_gptaq(gptaq: Gptaq, group_size: int) -> None:
    gptaq.quantize(
        blocksize=16,
        percdamp=0.01,
        alpha=0.25,
        group_size=group_size,
        actorder=False,
        static_groups=True,
    )


@require_torch_higher_or_equal("2.6")
@skip_if_no_gpu
def test_batched_gptaq_cold_expert_is_quantized_not_zeroed() -> None:
    """An expert no calibration token reached keeps (quantized) weights, and the others do not change."""
    torch.manual_seed(0)
    device = torch_device
    E, rows, cols, group_size, n_tokens = 4, 32, 64, 32, 128
    dead_col = 5

    W_full = torch.randn(E, rows, cols, device=device)
    Xq = [torch.randn(n_tokens, cols, device=device) for _ in range(E)]
    Xq[1][:, dead_col] = 0  # a partially dead input channel on a warm expert
    Xo = [Xq[e] + 0.05 * torch.randn(n_tokens, cols, device=device) for e in range(E)]
    Xo[1][:, dead_col] = 0
    dummy_out = torch.empty(n_tokens, rows, device=device)
    cfg = QLayerConfig(weight=_build_weight_spec(group_size, symmetric=False))

    def run(warm: list[int]) -> torch.Tensor:
        layer = QuantBatchedExpertLinear(E, rows, cols, device, cfg).to(device)
        layer.weight.data.copy_(W_full)
        gptaq = Gptaq(layer)
        for e in warm:
            gptaq.add_batch_quantized(Xq[e], dummy_out, "gate_up_proj", expert_idx=torch.tensor(e))
            gptaq.add_batch_nonquantized(Xo[e], dummy_out, "gate_up_proj", expert_idx=torch.tensor(e))
        _quantize_gptaq(gptaq, group_size)
        return layer.weight.data.clone()

    Q_all_warm = run(warm=[0, 1, 2, 3])
    Q_cold = run(warm=[0, 1, 3])  # expert 2 stays cold

    cold_q = Q_cold[2]
    assert torch.isfinite(cold_q).all()
    assert not torch.equal(cold_q, torch.zeros_like(cold_q))
    assert torch.allclose(cold_q, W_full[2], atol=0.5, rtol=0)

    for e in (0, 1, 3):
        torch.testing.assert_close(Q_cold[e], Q_all_warm[e], rtol=1e-4, atol=1e-4)
    assert torch.equal(Q_cold[1][:, dead_col], torch.zeros(rows, device=device))


@require_torch_higher_or_equal("2.6")
@skip_if_no_gpu
def test_unfused_gptaq_linear_without_calibration_tokens_is_quantized_not_zeroed() -> None:
    """The per-expert ``nn.Linear`` layout (``QUARK_UNFUSED_MOE_ALGO=1``) has the same cold-expert case."""
    torch.manual_seed(0)
    device = torch_device
    rows, cols, group_size = 32, 64, 32

    W = torch.randn(rows, cols, device=device)
    cfg = QLayerConfig(weight=_build_weight_spec(group_size, symmetric=False))
    linear = QuantLinear(cols, rows, device, False, cfg).to(device)
    linear.weight.data.copy_(W)

    gptaq = Gptaq(linear)
    assert float(gptaq.nsamples) == 0.0
    _quantize_gptaq(gptaq, group_size)

    q = linear.weight.data
    assert torch.isfinite(q).all()
    assert not torch.equal(q, torch.zeros_like(q))
    assert torch.allclose(q, W, atol=0.5, rtol=0)


def test_gptaq_batched_expert_ids_match_per_expert_collection() -> None:
    """One ``(x [N, K], expert_ids [N])`` hook call accumulates what one call per expert does."""
    torch.manual_seed(0)
    E, rows, cols, n_tokens = 4, 8, 16, 40
    cfg = QLayerConfig(weight=_build_weight_spec(group_size=8, symmetric=True))
    layer = QuantBatchedExpertLinear(E, rows, cols, torch.device("cpu"), cfg)
    layer.weight.data.copy_(torch.randn(E, rows, cols))

    batched = Gptaq(layer)
    per_expert = Gptaq(copy.deepcopy(layer))

    x_quantized = torch.randn(n_tokens, cols)
    x_original = x_quantized + 0.05 * torch.randn(n_tokens, cols)
    out = torch.randn(n_tokens, rows)
    expert_ids = torch.randint(0, E, (n_tokens,))
    assert expert_ids.unique().numel() >= 2

    batched.add_batch_quantized(x_quantized, out, "gate_up_proj", expert_idx=expert_ids)
    batched.add_batch_nonquantized(x_original, out, "gate_up_proj", expert_idx=expert_ids)
    for e in expert_ids.unique().tolist():
        mask = expert_ids == e
        per_expert.add_batch_quantized(x_quantized[mask], out[mask], "gate_up_proj", expert_idx=torch.tensor(e))
        per_expert.add_batch_nonquantized(x_original[mask], out[mask], "gate_up_proj", expert_idx=torch.tensor(e))

    assert torch.equal(batched.nsamples, per_expert.nsamples)
    torch.testing.assert_close(batched.H, per_expert.H)
    torch.testing.assert_close(batched.delta_X_Xt, per_expert.delta_X_Xt)
    assert batched.delta_X_Xt.abs().sum() > 0
