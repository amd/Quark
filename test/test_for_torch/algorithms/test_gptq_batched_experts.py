#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

"""Equivalence test for batched per-expert GPTQ.

The fused-experts GPTQ path quantizes all E experts of a fused MoE projection in one
batched pass ([E, rows, cols] weights and [E, cols, cols] Hessians). This test pins that
batched path against an independent oracle: the *pristine* 2-D GPTQ algorithm (the code as
it shipped before the batching change) run once per expert in a plain Python loop.

The oracle below is copied verbatim from the pre-change algorithm (see
``git show HEAD~1:quark/torch/algorithm/gptq/gptq.py`` and ``.../common.py``) and shares
nothing with the batched implementation except the leaf fake-quant primitive
(``fake_quantize_with_qparams``) and the observer's per-group scale math, which are the
rounding kernel we are deliberately *not* re-testing here. Everything the batching touched
-- Hessian capture, activation ordering, group-scale selection and the error-feedback core
-- is reimplemented independently on the 2-D path, so any divergence localizes to the batch
dimension.

Why this comparison is legitimate:
  * GPTQ's quantized output Q is invariant to a global positive scale on H (dead-column
    detection and actorder argsort are scale-free, damp is relative to mean(diag(H)), and the
    error-feedback ratios Hinv[i, i:]/Hinv[i, i] cancel the scale). So even where the batched
    and per-expert Hessian bookkeeping differ by a constant, Q is unaffected.
  * The modified PerChannelMinMaxObserver reduces over the last axis; on a 2-D [rows, gcols]
    slab that is identical to the pre-change flatten(start_dim=1)+aminmax(dim=1). So reusing
    the (current) leaf quantizer inside the oracle still yields the pristine per-group scales.
"""

from __future__ import annotations

import copy

import pytest
import torch

from quark.common.utils.testing_utils import require_torch_higher_or_equal, skip_if_no_gpu, torch_device
from quark.torch.algorithm.gptq.gptq import GPTQ
from quark.torch.quantization import QLayerConfig
from quark.torch.quantization.config.config import QTensorConfig
from quark.torch.quantization.config.type import Dtype, QSchemeType, RoundType, ScaleType
from quark.torch.quantization.nn.modules.quantize_fused_experts import QuantBatchedExpertLinear
from quark.torch.quantization.nn.modules.quantize_linear import QuantLinear
from quark.torch.quantization.observer.observer import PerGroupMinMaxObserver
from quark.torch.quantization.tensor_quantize import FakeQuantizeBase


# --------------------------------------------------------------------------------------------
# Oracle: pristine 2-D GPTQ (pre-batching), one expert at a time.
# --------------------------------------------------------------------------------------------
def _ref_cholesky_hinv(H: torch.Tensor, damp: torch.Tensor) -> torch.Tensor:
    """Verbatim pristine ``_compute_hinv_cholesky_factor`` for a 2-D SPD Hessian."""
    diag = torch.arange(H.shape[0], device=H.device)
    H[diag, diag] += damp
    H = torch.linalg.cholesky(H)
    H = torch.cholesky_inverse(H)
    return torch.linalg.cholesky(H, upper=True)


def _ref_fasterquant_eager(
    Hinv: torch.Tensor,
    W: torch.Tensor,
    perm: torch.Tensor | None,
    quantizers: list[FakeQuantizeBase],
    actorder: bool,
    group_size: int,
    columns: int,
    blocksize: int,
) -> torch.Tensor:
    """Verbatim pristine ``fasterquant_inner_eager`` (static_groups path), 2-D, loss elided."""
    Q = torch.zeros_like(W)

    for i1 in range(0, columns, blocksize):
        i2 = min(i1 + blocksize, columns)
        count = i2 - i1

        W1 = W[:, i1:i2]
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]

        for i in range(count):
            w = W1[:, i]
            d = Hinv1[i, i]

            idx = i1 + i
            if actorder:
                idx = perm[idx]  # type: ignore[index]
            quantizer = quantizers[idx // group_size]

            q = quantizer.fake_quantize_with_qparams(
                w.unsqueeze(1), scale=quantizer.scale, zero_point=quantizer.zero_point
            ).squeeze(dim=1)

            Q1[:, i] = q
            err1 = (w - q) / d
            W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
            Err1[:, i] = err1

        Q[:, i1:i2] = Q1
        W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])

    return Q


def _ref_gptq_quantize_2d(
    W: torch.Tensor,
    H: torch.Tensor,
    quant_template: FakeQuantizeBase,
    group_size: int,
    blocksize: int,
    percdamp: float,
    actorder: bool,
) -> torch.Tensor:
    """Run the pristine 2-D GPTQ pipeline on a single expert and return its quantized weight."""
    W = W.clone().float()
    H = H.clone()
    columns = W.shape[1]

    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0

    # pristine _setup_quantizers (static per-group)
    quantizers: list[FakeQuantizeBase] = []
    for i in range(0, columns, group_size):
        q = copy.deepcopy(quant_template)
        q.observe(W[:, i : (i + group_size)])
        quantizers.append(q)

    # pristine _apply_activation_order
    perm = invperm = None
    if actorder:
        perm = torch.argsort(torch.diag(H), descending=True)
        W = W[:, perm]
        H = H[perm][:, perm]
        invperm = torch.argsort(perm)

    damp = percdamp * torch.mean(torch.diag(H))
    Hinv = _ref_cholesky_hinv(H, damp)

    Q = _ref_fasterquant_eager(Hinv, W, perm, quantizers, actorder, group_size, columns, blocksize)

    if actorder:
        Q = Q[:, invperm]
    return Q


def _pristine_hessian(x: torch.Tensor) -> torch.Tensor:
    """H for one expert exactly as pristine add_batch_quantized computes it from a single batch.

    x is [tokens, in]; a linear transposes to [in, tokens], counts nsamples=tokens, then
    accumulates (2/nsamples) * inp @ inp.T. With a single batch the running rescale is trivial,
    so this is bit-identical to the batched path's per-expert Hessian slice.
    """
    inp = x.t()  # [in, tokens]
    nsamples = inp.shape[1]
    inp = (2.0 / nsamples) ** 0.5 * inp.float()
    return inp.matmul(inp.t())


# --------------------------------------------------------------------------------------------
# Test
# --------------------------------------------------------------------------------------------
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
@pytest.mark.parametrize("use_cuda_graphs", [False, True])
@pytest.mark.parametrize("actorder", [False, True])
@pytest.mark.parametrize("symmetric", [True, False])
def test_batched_gptq_matches_pristine_per_expert(actorder: bool, symmetric: bool, use_cuda_graphs: bool) -> None:
    torch.manual_seed(0)
    device = torch_device

    E, rows, cols = 4, 48, 64
    group_size, blocksize, n_tokens, percdamp = 32, 16, 256, 0.01

    W_full = torch.randn(E, rows, cols, device=device)
    # Distinct calibration per expert so a cross-expert Hessian leak would change Q structure.
    X = [torch.randn(n_tokens, cols, device=device) for _ in range(E)]

    # --- batched path: one GPTQ.quantize() over all experts ---
    cfg = QLayerConfig(weight=_build_weight_spec(group_size, symmetric))
    layer = QuantBatchedExpertLinear(E, rows, cols, device, cfg).to(device)
    layer.weight.data.copy_(W_full)

    gptq = GPTQ(layer)
    quant_template = copy.deepcopy(gptq.quantizer)  # the per-group->per-channel leaf, shared by the oracle
    # The oracle runs the pristine 2-D path, so its observer must reduce over the single ch_axis;
    # drop the batched keep_dims that _setup_quantizer sets on the shared quantizer.
    quant_template.observer.keep_dims = None

    dummy_out = torch.empty(n_tokens, rows, device=device)
    for e in range(E):
        gptq.add_batch_quantized(X[e], dummy_out, "gate_up_proj", expert_idx=torch.tensor(e))

    assert tuple(gptq.H.shape) == (E, cols, cols)

    gptq.quantize(
        blocksize=blocksize,
        percdamp=percdamp,
        group_size=group_size,
        actorder=actorder,
        static_groups=True,
        use_cuda_graphs=use_cuda_graphs,
        graphs={},
    )
    Q_batched = layer.weight.data
    assert tuple(Q_batched.shape) == (E, rows, cols)
    assert torch.isfinite(Q_batched).all()

    # --- oracle: pristine 2-D GPTQ per expert ---
    for e in range(E):
        H_e = _pristine_hessian(X[e])
        Q_ref = _ref_gptq_quantize_2d(W_full[e], H_e, quant_template, group_size, blocksize, percdamp, actorder)
        # Only the batched-vs-single cuSOLVER/bmm reductions differ in low bits; the two
        # paths otherwise perform identical math on identical (float32) Hessians.
        torch.testing.assert_close(Q_batched[e], Q_ref, rtol=1e-4, atol=1e-4)


def _quantize_gptq(gptq: GPTQ, group_size: int) -> None:
    gptq.quantize(
        blocksize=16,
        percdamp=0.01,
        group_size=group_size,
        actorder=False,
        static_groups=True,
        use_cuda_graphs=False,
        graphs={},
    )


@require_torch_higher_or_equal("2.6")
@skip_if_no_gpu
def test_batched_gptq_cold_expert_is_quantized_not_zeroed() -> None:
    """An expert no calibration token reached keeps (quantized) weights, and the others do not change."""
    torch.manual_seed(0)
    device = torch_device
    E, rows, cols, group_size, n_tokens = 4, 32, 64, 32, 128
    dead_col = 5

    W_full = torch.randn(E, rows, cols, device=device)
    X = [torch.randn(n_tokens, cols, device=device) for _ in range(E)]
    X[1][:, dead_col] = 0  # a partially dead input channel on a warm expert
    dummy_out = torch.empty(n_tokens, rows, device=device)
    cfg = QLayerConfig(weight=_build_weight_spec(group_size, symmetric=False))

    def run(warm: list[int]) -> torch.Tensor:
        layer = QuantBatchedExpertLinear(E, rows, cols, device, cfg).to(device)
        layer.weight.data.copy_(W_full)
        gptq = GPTQ(layer)
        for e in warm:
            gptq.add_batch_quantized(X[e], dummy_out, "gate_up_proj", expert_idx=torch.tensor(e))
        _quantize_gptq(gptq, group_size)
        return layer.weight.data.clone()

    Q_all_warm = run(warm=[0, 1, 2, 3])
    Q_cold = run(warm=[0, 1, 3])  # expert 2 stays cold

    cold_q = Q_cold[2]
    assert torch.isfinite(cold_q).all()
    assert not torch.equal(cold_q, torch.zeros_like(cold_q))
    # Round-to-nearest of a 4-bit group stays within one quantization step of the float weight.
    assert torch.allclose(cold_q, W_full[2], atol=0.5, rtol=0)

    # Experts are solved independently: making expert 2 cold must not move the other experts.
    for e in (0, 1, 3):
        torch.testing.assert_close(Q_cold[e], Q_all_warm[e], rtol=1e-4, atol=1e-4)
    # A dead input channel of a warm expert is still zeroed.
    assert torch.equal(Q_cold[1][:, dead_col], torch.zeros(rows, device=device))


@require_torch_higher_or_equal("2.6")
@skip_if_no_gpu
def test_unfused_gptq_linear_without_calibration_tokens_is_quantized_not_zeroed() -> None:
    """The per-expert ``nn.Linear`` layout (``QUARK_UNFUSED_MOE_ALGO=1``) has the same cold-expert case."""
    torch.manual_seed(0)
    device = torch_device
    rows, cols, group_size = 32, 64, 32

    W = torch.randn(rows, cols, device=device)
    cfg = QLayerConfig(weight=_build_weight_spec(group_size, symmetric=False))
    linear = QuantLinear(cols, rows, device, False, cfg).to(device)
    linear.weight.data.copy_(W)

    gptq = GPTQ(linear)
    assert float(gptq.nsamples) == 0.0
    _quantize_gptq(gptq, group_size)

    q = linear.weight.data
    assert torch.isfinite(q).all()
    assert not torch.equal(q, torch.zeros_like(q))
    assert torch.allclose(q, W, atol=0.5, rtol=0)
