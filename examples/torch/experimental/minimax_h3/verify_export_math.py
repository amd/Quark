#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Check that ``export_minimax_h3_svdquant`` reproduces Quark's SVDQuant math.

Tiny tensors, a couple of seconds::

    python verify_export_math.py

Six checks:

1. ``partition_sizes`` splits the fused layers the way the H3 model builds them.
2. ``qkv_permutation`` matches -- and inverts -- the loader's grouped-to-QKV
   reorder.  Cross-checked against vLLM-Omni's own implementation when it is
   importable, and against a local reference otherwise.
3. ``smooth_factor`` matches ``ActivationSmoother.compute_smooth_factors``.
4. The capture hook in ``calib_hook/sitecustomize.py`` records the same statistic
   as ``ActivationSmoother.activation_max``.
5. On a single-partition layer, ``svdquant_layer`` matches Quark's own
   smoothing + ``_svd_decompose`` + fold-back.
6. On a fused layer, the residual plus the block-diagonal correction reconstructs
   ``W @ x`` exactly and each output partition depends only on its own rank-R
   block -- the property vLLM-Omni's loader relies on when it narrows ``proj_up``
   along the output axis.

Some PyTorch builds ship without CPU LAPACK, in which case ``torch.linalg.svd``
needs a GPU here just as the real export does.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from export_minimax_h3_svdquant import (  # noqa: E402
    partition_sizes,
    qkv_permutation,
    smooth_factor,
    svdquant_layer,
)

ALPHA, RANK = 0.5, 8
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _wrap(linear: torch.nn.Linear) -> torch.nn.Module:
    """Quark's helpers walk ``named_modules()``, so the linear needs a parent."""
    parent = torch.nn.Module()
    parent.add_module("l", linear)
    return parent


def _reference_grouped_qkv_to_qkv(weight: torch.Tensor, num_heads: int, head_dim: int) -> torch.Tensor:
    """vLLM-Omni's grouped-to-[Q; K; V] reorder, for one head per query group."""
    grouped = weight.reshape(num_heads, 3 * head_dim, *weight.shape[1:])
    q, k, v = torch.split(grouped, [head_dim, head_dim, head_dim], dim=1)
    return torch.cat(
        [q.reshape(-1, *weight.shape[1:]), k.reshape(-1, *weight.shape[1:]), v.reshape(-1, *weight.shape[1:])]
    )


def check_partition_sizes() -> None:
    assert partition_sizes("blocks.3.attn.qkv_proj", 21504) == [7168] * 3
    assert partition_sizes("blocks.3.mlp.fc1", 28672) == [14336] * 2
    assert partition_sizes("blocks.3.attn.out_proj", 5376) == [5376]
    assert partition_sizes("condition_proj", 5376) == [5376]
    print("ok  partition sizes")


def check_qkv_permutation() -> None:
    """The permutation must invert what the H3 loader applies."""
    num_heads, head_dim, in_f = 4, 8, 5
    w = torch.randn(num_heads * 3 * head_dim, in_f)

    reorder = _reference_grouped_qkv_to_qkv
    source = "local reference"
    try:
        from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import (
            _reorder_grouped_qkv_to_qkv,
        )
    except ImportError:
        pass
    else:
        source = "vLLM-Omni"

        def reorder(weight: torch.Tensor, heads: int, dim: int) -> torch.Tensor:
            return _reorder_grouped_qkv_to_qkv(weight, num_query_groups=heads, heads_per_group=1, head_dim=dim)

        # The local reference is what the check falls back to, so keep it honest.
        torch.testing.assert_close(
            _reference_grouped_qkv_to_qkv(w, num_heads, head_dim), reorder(w, num_heads, head_dim)
        )

    ref = reorder(w, num_heads, head_dim)
    perm = qkv_permutation(w.shape[0], num_heads, head_dim)
    torch.testing.assert_close(w[perm], ref)
    torch.testing.assert_close(ref[torch.argsort(perm)], w)
    print(f"ok  qkv permutation matches (and inverts) the H3 loader reorder [{source}]")


def check_smooth_factor() -> None:
    from quark.torch.algorithm.svdquant.svdquant import ActivationSmoother

    torch.manual_seed(0)
    linear = torch.nn.Linear(64, 32, bias=False)
    act_max = torch.rand(64) * 3 + 0.1

    smoother = ActivationSmoother(alpha=ALPHA)
    smoother.activation_max["l"] = act_max
    factors = smoother.compute_smooth_factors(_wrap(linear), [])

    ours = smooth_factor(linear.weight.data.float(), act_max, ALPHA)
    torch.testing.assert_close(ours, factors["l"].float())
    print("ok  smooth factors match ActivationSmoother")


def check_activation_hook() -> None:
    """The capture hook must record what ``ActivationSmoother`` records."""
    from quark.torch.algorithm.svdquant.svdquant import ActivationSmoother

    torch.manual_seed(3)
    linear = torch.nn.Linear(16, 8, bias=False)
    model = _wrap(linear)
    smoother = ActivationSmoother(alpha=ALPHA)
    smoother.register_hooks(model)

    ours: torch.Tensor | None = None
    for _ in range(3):
        x = torch.randn(4, 6, 16)
        model.l(x)
        # What calib_hook/sitecustomize.py computes, on any rank.
        cur = x.reshape(-1, x.shape[-1]).abs().amax(dim=0).float()
        ours = cur if ours is None else torch.maximum(ours, cur)
    smoother.remove_hooks()
    torch.testing.assert_close(ours, smoother.activation_max["l"].float())
    print("ok  capture hook matches ActivationSmoother.activation_max")


def check_single_partition() -> None:
    """Against Quark's own sequence, end to end, on one ``nn.Linear``."""
    from quark.torch.algorithm.svdquant.svdquant import (
        ActivationSmoother,
        _svd_decompose,
        apply_smoothing,
    )

    torch.manual_seed(1)
    out_f, in_f = 48, 64
    weight = torch.randn(out_f, in_f, device=DEVICE)
    act_max = torch.rand(in_f, device=DEVICE) * 3 + 0.1

    # Quark's sequence: smooth in place, SVD the smoothed weight, fold 1/s back.
    linear = torch.nn.Linear(in_f, out_f, bias=False).to(DEVICE)
    linear.weight.data = weight.clone()
    model = _wrap(linear)
    smoother = ActivationSmoother(alpha=ALPHA)
    smoother.activation_max["l"] = act_max
    factors = smoother.compute_smooth_factors(model, [])
    apply_smoothing(model, factors, keep_float32=True)
    s = factors["l"].float()

    smoothed = linear.weight.data.float()
    l1, l2, _ = _svd_decompose(smoothed, RANK)
    inv_s = 1.0 / s
    ref_residual = (smoothed - l2 @ l1) * inv_s.unsqueeze(0)
    ref_l1 = l1 * inv_s.unsqueeze(0)

    residual, proj_down, proj_up = svdquant_layer(weight, act_max, [out_f], RANK, ALPHA)
    torch.testing.assert_close(residual, ref_residual)
    torch.testing.assert_close(proj_down, ref_l1)
    torch.testing.assert_close(proj_up, l2)

    # And the factorization is lossless before quantization.
    x = torch.randn(5, in_f, device=DEVICE)
    got = x @ residual.T + (x @ proj_down.T) @ proj_up.T
    torch.testing.assert_close(got, x @ weight.T, rtol=1e-4, atol=1e-4)
    print("ok  single-partition export == Quark smoothing + _svd_decompose + fold-back")


def check_fused() -> None:
    torch.manual_seed(2)
    parts = [16, 16, 16]
    out_f, in_f = sum(parts), 64
    weight = torch.randn(out_f, in_f, device=DEVICE)
    act_max = torch.rand(in_f, device=DEVICE) * 3 + 0.1

    residual, proj_down, proj_up = svdquant_layer(weight, act_max, parts, RANK, ALPHA)
    assert proj_down.shape == (RANK * 3, in_f), proj_down.shape
    assert proj_up.shape == (out_f, RANK * 3), proj_up.shape

    # Block diagonal: partition p must be zero outside its own rank block.
    row = 0
    for p, size in enumerate(parts):
        block = proj_up[row : row + size]
        for q in range(len(parts)):
            cols = block[:, q * RANK : (q + 1) * RANK]
            if q == p:
                assert cols.abs().sum() > 0
            else:
                assert cols.abs().max() == 0, f"partition {p} leaks into rank block {q}"
        row += size

    x = torch.randn(7, in_f, device=DEVICE)
    fused = x @ residual.T + (x @ proj_down.T) @ proj_up.T
    torch.testing.assert_close(fused, x @ weight.T, rtol=1e-4, atol=1e-4)

    # Each partition independently equals its own sub-linear -- which is what the
    # fused-module loader assumes when it narrows proj_up.
    row = 0
    for p, size in enumerate(parts):
        sub_up = proj_up[row : row + size, p * RANK : (p + 1) * RANK]
        sub_down = proj_down[p * RANK : (p + 1) * RANK]
        sub = x @ residual[row : row + size].T + (x @ sub_down.T) @ sub_up.T
        torch.testing.assert_close(sub, x @ weight[row : row + size].T, rtol=1e-4, atol=1e-4)
        row += size
    print("ok  fused layer: block-diagonal proj_up reconstructs every partition")


def main() -> None:
    check_partition_sizes()
    check_qkv_permutation()
    check_smooth_factor()
    check_activation_hook()
    check_single_partition()
    check_fused()
    print("\nall checks passed")


if __name__ == "__main__":
    main()
