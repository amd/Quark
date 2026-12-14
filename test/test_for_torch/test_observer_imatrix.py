#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Copyright (c) 2023-2026 The ggml authors
# SPDX-License-Identifier: MIT
#
"""Tests for the importance-weighted observer; the searches are checked within a relative tolerance against float64
Python ports of llama.cpp's ``make_qx_quants`` / ``make_qkx3_quants`` (``ggml-quants.c:628`` / ``:993`` at ``749f688fc``).

The symmetric port takes Quark's positive-scale convention, not llama.cpp's sign orientation. Both ports were
compared with the compiled C at that commit outside this suite: same search, up to float32 summation near-ties.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch

import quark.torch.kernel
from quark.torch.quantization.config.config import (
    AmdFP4Spec,
    FP4PerGroupSpec,
    FP8E4M3PerTensorSpec,
    OCP_MXFP4Spec,
    OCP_MXFP8E4M3Spec,
    QTensorConfig,
    ScaleQuantSpec,
    Uint4PerGroupSpec,
)
from quark.torch.quantization.config.type import Dtype, QSchemeType, RoundType, ScaleType, ZeroPointType
from quark.torch.quantization.observer import (
    PerBlockMXObserver,
    PerBlockMXWeightedObserver,
    PerGroupMinMaxObserver,
    PerGroupWeightedObserver,
)
from quark.torch.quantization.observer.imatrix_observer import (
    _E4M3_SCALE_RATIOS,
    _E8M0_SCALE_RATIOS,
    _quantize_fp4_e2m1,
)
from quark.torch.quantization.post_calibration import realign_single_sequential_quantizer
from quark.torch.quantization.tensor_quantize import SequentialQuantize, StaticScaledFakeQuantize
from quark.torch.quantization.utils import reshape_to_blocks

GROUP = 32


def _qspec(
    dtype: Dtype,
    symmetric: bool,
    observer_cls: type = PerGroupWeightedObserver,
    zero_point_type: ZeroPointType = ZeroPointType.int32,
    ch_axis: int = 1,
) -> QTensorConfig:
    return QTensorConfig(
        dtype=dtype,
        symmetric=symmetric,
        observer_cls=observer_cls,
        scale_type=ScaleType.float,
        round_method=RoundType.half_even,
        qscheme=QSchemeType.per_group,
        ch_axis=ch_axis,
        is_dynamic=False,
        group_size=GROUP,
        zero_point_type=zero_point_type,
    )


def _minmax_qparams(
    weight: torch.Tensor, dtype: Dtype, symmetric: bool, zero_point_type: ZeroPointType
) -> tuple[torch.Tensor, torch.Tensor]:
    observer = PerGroupMinMaxObserver(_qspec(dtype, symmetric, PerGroupMinMaxObserver, zero_point_type))
    observer(weight)
    return observer._calculate_qparams()


def _relative_error(
    quantizer: StaticScaledFakeQuantize, qparams: tuple[torch.Tensor, ...], weight: torch.Tensor, columns: slice
) -> torch.Tensor:
    """How much of ``weight[:, columns]`` fake-quantizing with ``qparams`` destroys."""
    dequantized = quantizer.fake_quantize_with_qparams(weight, *qparams)
    return (dequantized[:, columns] - weight[:, columns]).norm() / weight[:, columns].norm()


def make_qx_quants(nmax: int, x: list[float], qw: list[float], qmin: int, qmax: int) -> float:
    """``ggml-quants.c:628``, ``rmse_type=1``. llama.cpp parks the largest element on ``-nmax`` (``iscale =
    -nmax/max``), a negative scale in effect; Quark's scale is positive, so codes clamp to ``[qmin, qmax]``."""
    amax = max(abs(v) for v in x)
    scale, best = amax / nmax, -1.0
    for is_ in [0, *[i for i in range(-9, 10) if i != 0]]:
        iscale = (nmax + 0.1 * is_) / amax
        sumlx = suml2 = 0.0
        for xi, wi in zip(x, qw, strict=True):
            li = max(qmin, min(qmax, round(iscale * xi)))
            sumlx += wi * xi * li
            suml2 += wi * li * li
        if suml2 > 0 and sumlx > 0 and sumlx * sumlx > best * suml2:
            scale = sumlx / suml2
            best = scale * sumlx
    return scale


def make_qkx3_quants(
    nmax: int, x: list[float], weights: list[float], rmin: float, rdelta: float, nstep: int
) -> tuple[float, float]:
    """``ggml-quants.c:993``, ``use_mad=false``. Returns ``(scale, the_min)``."""
    n = len(x)
    mn, mx = min(min(x), 0.0), max(x)
    sum_w = sum(weights)
    sum_x = sum(weights[i] * x[i] for i in range(n))
    iscale = nmax / (mx - mn)
    scale = 1 / iscale
    lvals = [max(0, min(nmax, round(iscale * (x[i] - mn)))) for i in range(n)]
    best_mad = sum(weights[i] * (scale * lvals[i] + mn - x[i]) ** 2 for i in range(n))
    for is_ in range(nstep + 1):
        # `mn` is the running minimum -- the C reassigns it on every accepted candidate.
        iscale = (rmin + rdelta * is_ + nmax) / (mx - mn)
        laux = [max(0, min(nmax, round(iscale * (x[i] - mn)))) for i in range(n)]
        sum_l = sum(weights[i] * laux[i] for i in range(n))
        sum_l2 = sum(weights[i] * laux[i] * laux[i] for i in range(n))
        sum_xl = sum(weights[i] * laux[i] * x[i] for i in range(n))
        determinant = sum_w * sum_l2 - sum_l * sum_l
        if determinant > 0:
            this_scale = (sum_w * sum_xl - sum_x * sum_l) / determinant
            this_min = (sum_l2 * sum_x - sum_l * sum_xl) / determinant
            if this_min > 0:
                this_min, this_scale = 0.0, sum_xl / sum_l2
            mad = sum(weights[i] * (this_scale * laux[i] + this_min - x[i]) ** 2 for i in range(n))
            if mad < best_mad and this_scale > 0:
                best_mad, scale, mn = mad, this_scale, this_min
    return scale, -mn


def test_searches_match_llamacpp() -> None:
    """Both searches are fed llama.cpp's weights ``qw * sqrt(sigma2 + x^2)``, so only the search is compared."""
    torch.manual_seed(3)
    weight = torch.randn(32, GROUP * 3).double()
    importance = torch.rand(GROUP * 3).double() + 0.05
    sigma2 = (weight * weight).mean(dim=1, keepdim=True)
    groups, qw = weight.reshape(-1, GROUP), (importance * (sigma2 + weight**2).sqrt()).reshape(-1, GROUP)

    observer = PerGroupWeightedObserver(_qspec(Dtype.int4, symmetric=True))
    x, w, eps = groups.float(), qw.float(), observer.eps.float()
    scale = observer._search_symmetric(x, w, eps)
    asym_scale, offset, _ = PerGroupWeightedObserver(_qspec(Dtype.uint4, symmetric=False))._search_asymmetric(x, w, eps)

    for g, (group, weights) in enumerate(zip(groups.tolist(), qw.tolist(), strict=True)):
        reference = make_qx_quants(8, group, weights, -8, 7)
        assert abs(reference - float(scale[g])) / reference < 1e-5
        ref_scale, ref_min = make_qkx3_quants(15, group, weights, -0.9, 0.05, 36)
        assert abs(ref_scale - float(asym_scale[g])) / ref_scale < 1e-4
        # llama.cpp returns `-the_min`; the search's offset is `the_min` itself.
        assert abs(ref_min + float(offset[g])) / abs(ref_min) < 1e-4


@pytest.mark.parametrize(
    ("dtype", "symmetric", "zero_point_type", "importance"),
    [
        (Dtype.int4, True, ZeroPointType.int32, False),
        (Dtype.fp8_e4m3, True, ZeroPointType.int32, True),
    ],
)
def test_falls_back_to_parent_bit_for_bit(
    dtype: Dtype, symmetric: bool, zero_point_type: ZeroPointType, importance: bool
) -> None:
    """Without an imatrix, or for a dtype the search does not support, the observer is its parent bit for bit."""
    torch.manual_seed(0)
    weight = torch.randn(8, GROUP * 4)
    observer = PerGroupWeightedObserver(_qspec(dtype, symmetric, zero_point_type=zero_point_type))
    observer.importance = torch.rand(GROUP * 4) + 0.05 if importance else None
    observer(weight)

    scale, zero_point = observer._calculate_qparams()
    expected_scale, expected_zero_point = _minmax_qparams(weight, dtype, symmetric, zero_point_type)
    assert torch.equal(scale, expected_scale)
    assert torch.equal(zero_point, expected_zero_point)


@pytest.mark.parametrize(
    ("dtype", "symmetric", "zero_point_type"),
    [
        (Dtype.int4, True, ZeroPointType.int32),
        (Dtype.uint4, False, ZeroPointType.int32),
        # The signed grid: the search's [0, nmax] codes must be moved to [quant_min, quant_max].
        (Dtype.int4, False, ZeroPointType.int32),
        (Dtype.int4, False, ZeroPointType.float32),
        # A float zero point is not an integer, so the codes depend on where the kernel adds it.
        (Dtype.uint4, False, ZeroPointType.float32),
    ],
)
def test_ships_the_better_of_search_and_minmax_as_deployed(
    dtype: Dtype, symmetric: bool, zero_point_type: ZeroPointType
) -> None:
    """Per group, the shipped qparams are the search's or min/max's, whichever has the lower weighted error through
    the fake-quant kernel; the search wins overall."""
    torch.manual_seed(7)
    weight, importance = torch.randn(32, GROUP * 4), torch.rand(GROUP * 4) + 0.05
    quantizer = StaticScaledFakeQuantize(_qspec(dtype, symmetric, zero_point_type=zero_point_type))
    observer = quantizer.observer
    observer.importance = importance
    observer(weight)
    x, w = observer._grouped_weights(weight, importance)

    def error(qparams: tuple[torch.Tensor, ...]) -> torch.Tensor:
        residual = observer.group_view(quantizer.fake_quantize_with_qparams(weight, *qparams).float()) - x
        return (w * residual * residual).sum(dim=1)

    searched = error(tuple(t.reshape(-1, observer.group_count) for t in observer._weighted_qparams(x, w)))
    minmax = error(_minmax_qparams(weight, dtype, symmetric, zero_point_type))
    shipped = error(observer._calculate_qparams())
    assert torch.equal(shipped, torch.minimum(searched, minmax))
    assert shipped.sum() < minmax.sum()


@pytest.mark.parametrize(
    ("dtype", "zero_point_type"),
    [
        (Dtype.uint4, ZeroPointType.int32),
        # A float zero point does not reach the refit: a non-regression guard, not a case of the bug.
        (Dtype.uint4, ZeroPointType.float32),
        (Dtype.int4, ZeroPointType.int32),
        (Dtype.uint2, ZeroPointType.int32),
        (Dtype.int8, ZeroPointType.int32),
    ],
)
def test_a_group_of_zero_importance_keeps_minmax(dtype: Dtype, zero_point_type: ZeroPointType) -> None:
    """A group whose imatrix entry is all zero carries no signal to fit to, so the search leaves it at its
    min/max seed and it must ship that. ``_keep_better`` cannot enforce it: with no importance, both
    weighted errors are zero (QUARK-2095)."""
    symmetric = False
    torch.manual_seed(11)
    weight = torch.randn(8, GROUP * 3) * 0.02
    importance = torch.rand(GROUP * 3) + 0.05
    importance[GROUP : 2 * GROUP] = 0.0  # the middle group is dead on the calibration set

    quantizer = StaticScaledFakeQuantize(_qspec(dtype, symmetric, zero_point_type=zero_point_type))
    quantizer.observer.importance = importance
    quantizer.observer(weight)
    qparams = quantizer.observer._calculate_qparams()
    minmax_qparams = _minmax_qparams(weight, dtype, symmetric, zero_point_type)

    dead = slice(GROUP, 2 * GROUP)
    relative_error = _relative_error(quantizer, qparams, weight, dead)
    baseline = _relative_error(quantizer, minmax_qparams, weight, dead)
    assert relative_error <= baseline, f"the dead group was wiped: {float(relative_error):.4f} > {float(baseline):.4f}"
    if zero_point_type == ZeroPointType.int32:
        # The seed the search leaves the group at *is* min/max's, so the refit must land back on it exactly.
        assert torch.equal(qparams[0][:, 1], minmax_qparams[0][:, 1].to(qparams[0].dtype))
        assert torch.equal(qparams[1][:, 1], minmax_qparams[1][:, 1].to(qparams[1].dtype))


def test_refit_keeps_the_search_scale_where_the_fit_is_unusable() -> None:
    """The refit's two degenerate branches; the end-to-end test above only reaches the first of them
    (QUARK-2095)."""
    observer = PerGroupWeightedObserver(_qspec(Dtype.uint4, symmetric=False))
    x = torch.full((4, GROUP), 0.5)
    w = torch.ones(4, GROUP)
    assignment = torch.full((4, GROUP), 7.0)
    zero_point = torch.zeros(4)
    scale = torch.full((4,), 0.25)

    w[0] = 0.0  # no weighted signal at all: denominator 0
    assignment[1] = 0.0  # `quant_min` is 0 here, so every code sits on the zero point: denominator 0
    x[2] = -0.5  # codes above the zero point but values below it: numerator < 0
    # Row 3 is a solvable fit, so that the assertion below is not vacuous.

    refit = observer._refit_scale(x, w, assignment, zero_point, scale, observer.eps.float())
    assert torch.equal(refit[:3], scale[:3])
    assert refit[3] == pytest.approx(0.5 / 7)


def test_importance_is_per_input_channel_for_any_ch_axis() -> None:
    """With ``ch_axis=0`` a group spans the output channels of one input channel, so its weight is uniform."""
    observer = PerGroupWeightedObserver(_qspec(Dtype.uint4, symmetric=False, ch_axis=0))
    importance = torch.rand(GROUP * 2) + 0.05
    _, w = observer._grouped_weights(torch.randn(GROUP * 2, GROUP * 2), importance)
    assert torch.equal(w, importance.repeat_interleave(2)[:, None].expand(-1, GROUP))


@pytest.mark.parametrize(
    ("spec", "observer_cls"),
    [
        (Uint4PerGroupSpec(ch_axis=-1, group_size=32, is_dynamic=False), PerGroupWeightedObserver),
        (OCP_MXFP4Spec(ch_axis=-1, is_dynamic=False), PerBlockMXWeightedObserver),
    ],
)
def test_exported_observer_name_reloads(spec: Any, observer_cls: type) -> None:
    """`observer_cls` is exported by name; a class missing from `OBSERVER_MAP` reloads as `PlaceholderObserver`."""
    qspec = spec.to_quantization_spec()
    qspec.observer_cls = observer_cls
    assert QTensorConfig.from_dict(qspec.to_dict()).observer_cls is observer_cls


def test_e2m1_rounding_matches_quark_fp4_kernel() -> None:
    """The search rounds as the deployed fp4 fake quantization does, ties to even and saturation included."""
    values = torch.arange(-16.0, 16.0, 1 / 256).reshape(-1, 32)
    ones = torch.ones(values.shape[0])
    expected = quark.torch.kernel.scaled_fake_quantize(
        "fp4", values, ones, torch.zeros_like(ones), -1, 32, -6.0, 6.0, 8, "per_group", None
    )
    assert torch.equal(_quantize_fp4_e2m1(values), expected)


@pytest.mark.parametrize(
    ("spec", "importance"),
    [
        (OCP_MXFP4Spec(ch_axis=-1, is_dynamic=False), False),
        # A dynamic scale is recomputed by the shipped rule at run time.
        (OCP_MXFP4Spec(ch_axis=-1, is_dynamic=True), True),
        (OCP_MXFP8E4M3Spec(ch_axis=-1, is_dynamic=False), True),
    ],
    ids=["no-imatrix", "dynamic", "fp8"],
)
def test_mx_falls_back_to_parent_bit_for_bit(spec: Any, importance: bool) -> None:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(3)
        weight, qspec = torch.randn(16, 128), spec.to_quantization_spec()
        baseline, observer = PerBlockMXObserver(qspec), PerBlockMXWeightedObserver(qspec)
        observer.importance = torch.rand(128) + 0.05 if importance else None
    baseline(weight)
    observer(weight)
    for got, expected in zip(observer._calculate_qparams(), baseline._calculate_qparams(), strict=True):
        assert torch.equal(got, expected)


@pytest.mark.parametrize(
    ("spec", "ratios"),
    [
        (OCP_MXFP4Spec(ch_axis=-1, is_dynamic=False), _E8M0_SCALE_RATIOS),
        # nvfp4: its float32 first-stage scale is realigned to e4m3, so the grid has e4m3's resolution.
        (
            ScaleQuantSpec(
                first_stage=FP4PerGroupSpec(ch_axis=-1, group_size=16, is_dynamic=False),
                second_stage=FP8E4M3PerTensorSpec(is_dynamic=False),
            ),
            _E4M3_SCALE_RATIOS,
        ),
    ],
    ids=["e8m0", "nvfp4"],
)
def test_mx_search_picks_the_best_candidate(spec: Any, ratios: tuple[float, ...]) -> None:
    """Per block, the scale is the candidate ``ratio * rule`` with the lowest weighted error, the rule on a tie. A
    two-stage (nvfp4) candidate is ranked at the value realignment deploys: e4m3 times the global scale, which is
    pinned to the tensor amax that no block may exceed."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(5)
        weight, importance = torch.randn(64, 256), torch.exp(torch.randn(256) * 1.5)
    importance[:32] = 0.0  # every candidate ties
    quantizers = []
    for observer_cls in (PerBlockMXObserver, PerBlockMXWeightedObserver):
        qspecs = spec.to_quantization_spec()
        qspecs = qspecs if isinstance(qspecs, list) else [qspecs]
        qspecs[0].observer_cls = observer_cls
        quantizer = SequentialQuantize(qspecs)
        quantizer[0].observer.importance = importance
        quantizer(weight)
        realign_single_sequential_quantizer(quantizer)
        quantizers.append(quantizer)
    baseline, searched = quantizers
    observer = searched[0].observer

    blocks = reshape_to_blocks(weight, observer.block_size, -1)
    w = reshape_to_blocks(importance.expand(weight.shape), observer.block_size, -1)
    rule, amax, two_stage = baseline[0].scale, observer.amax, len(searched) == 2
    ratios = (1.0, *ratios)
    global_scale = searched[-1].scale  # the deployed one, if two-stage
    deployed = [(amax * r / (global_scale * 6)).to(torch.float8_e4m3fn).float() * global_scale for r in ratios]
    candidates = torch.stack(deployed if two_stage else [rule * r for r in ratios])
    residuals = [_quantize_fp4_e2m1(blocks / c[..., None]) * c[..., None] - blocks for c in candidates]
    errors = torch.stack([(w * r * r).sum(dim=-1) for r in residuals])
    if two_stage:
        errors[torch.stack([amax * ratio > amax.max() for ratio in ratios])] = float("inf")
    scale = searched[0].scale
    assert torch.equal(scale, candidates.gather(0, errors.argmin(dim=0)[None])[0])
    assert not torch.equal(scale, rule)
    if two_stage:  # at another global scale, a weight other than the one observed (or none) keeps the rule
        observer.rank_at(global_scale * 2, weight * 3)
        assert observer.searched_ratio is None and torch.equal(observer.searched_amax(global_scale * 2), amax)


def test_amdfp4_searched_scale_is_on_the_e5m3_grid() -> None:
    """amdfp4's scale is stored as e5m3 and nothing realigns it, so the fake quantization equals the export only if
    the searched scale is a fixed point of Quark's e5m3 rounding."""
    qspec = AmdFP4Spec(ch_axis=-1, group_size=16, is_dynamic=False).to_quantization_spec()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(5)
        weight, importance = torch.randn(64, 256), torch.exp(torch.randn(256) * 1.5)
    baseline, observer = PerBlockMXObserver(qspec), PerBlockMXWeightedObserver(qspec)
    observer.importance = importance
    baseline(weight)
    observer(weight)
    scale = observer._calculate_qparams()[0]
    assert torch.equal(quark.torch.kernel.non_scaled_fake_quantize(scale, "fp8_e5m3", "", -1, 1, ""), scale)
    assert not torch.equal(scale, baseline._calculate_qparams()[0])
