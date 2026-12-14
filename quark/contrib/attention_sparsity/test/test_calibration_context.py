#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import pytest
import torch
import torch.nn.functional as F

from quark.contrib.attention_sparsity.calibration.calibrator import DynamicThresholdCalibrator
from quark.contrib.attention_sparsity.calibration.context import record_softmax_sparsity

ORIGINAL_SOFTMAX = F.softmax


class _AttnModule(torch.nn.Module):
    """Named so record_softmax_sparsity's by-name matching (endswith 'attn') picks it up."""

    def forward(self, scores: torch.Tensor) -> torch.Tensor:
        return F.softmax(scores, dim=-1)


class _RouterModule(torch.nn.Module):
    """Not named like an attention module -- e.g. an MoE router's own gating softmax, which
    must never be intercepted/counted as attention sparsity."""

    def forward(self, scores: torch.Tensor) -> torch.Tensor:
        return F.softmax(scores, dim=-1)


class _TinyModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = _AttnModule()
        self.router = _RouterModule()


def test_record_softmax_sparsity_records_observations_for_4d_input() -> None:
    model = _TinyModel()
    calibrator = DynamicThresholdCalibrator()
    scores = torch.randn(1, 2, 8, 32)

    with record_softmax_sparsity(model, calibrator, threshold_trials=[1e-3, 1e-2, 1e-1]):
        model.self_attn(scores)

    assert len(calibrator._scale_factors) == 3
    assert len(calibrator._sparsities) == 3


def test_record_softmax_sparsity_ignores_non_4d_input() -> None:
    model = _TinyModel()
    calibrator = DynamicThresholdCalibrator()
    scores_2d = torch.randn(4, 16)

    with record_softmax_sparsity(model, calibrator, threshold_trials=[1e-3, 1e-2]):
        model.self_attn(scores_2d)

    assert len(calibrator._scale_factors) == 0


def test_record_softmax_sparsity_ignores_non_attention_modules() -> None:
    """A module not named like an attention module (e.g. an MoE router) must never be
    patched/intercepted, even though it also calls F.softmax on a 4D-shaped tensor."""
    model = _TinyModel()
    calibrator = DynamicThresholdCalibrator()
    scores = torch.randn(1, 2, 8, 32)

    with record_softmax_sparsity(model, calibrator, threshold_trials=[1e-3]):
        model.router(scores)

    assert len(calibrator._scale_factors) == 0


def test_record_softmax_sparsity_output_matches_unpatched_softmax() -> None:
    model = _TinyModel()
    scores = torch.randn(1, 2, 8, 32)
    expected = model.self_attn(scores)

    calibrator = DynamicThresholdCalibrator()
    with record_softmax_sparsity(model, calibrator, threshold_trials=[1e-3]):
        actual = model.self_attn(scores)

    assert torch.equal(actual, expected)


def test_record_softmax_sparsity_patches_only_during_attention_module_forward() -> None:
    """F.softmax is only swapped for the duration of a matched module's own forward call, not
    for the whole `with` block -- unlike the model as a whole, other code running inside the
    `with` block (e.g. a non-attention module, or code between forward calls) must see the
    real torch.nn.functional.softmax."""
    model = _TinyModel()
    calibrator = DynamicThresholdCalibrator()
    observed_patched_inside: list[bool] = []
    original_attn_forward = model.self_attn.forward

    def spying_forward(scores: torch.Tensor) -> torch.Tensor:
        observed_patched_inside.append(F.softmax is not ORIGINAL_SOFTMAX)
        return original_attn_forward(scores)

    model.self_attn.forward = spying_forward

    assert F.softmax is ORIGINAL_SOFTMAX
    with record_softmax_sparsity(model, calibrator, threshold_trials=[1e-3]):
        assert F.softmax is ORIGINAL_SOFTMAX  # not yet patched -- no attention module called yet
        model.self_attn(torch.randn(1, 2, 8, 32))
        assert F.softmax is ORIGINAL_SOFTMAX  # restored immediately after that call returns
    assert F.softmax is ORIGINAL_SOFTMAX

    assert observed_patched_inside == [True]


def test_record_softmax_sparsity_restores_module_forward_on_exit() -> None:
    # Verify behaviorally rather than by object identity: module.forward is a freshly-wrapped
    # bound method on every attribute access, so comparing it with `is` across accesses isn't
    # meaningful even when unpatched. Instead, confirm calling the module after the context
    # exits no longer feeds the calibrator -- i.e. forward is truly un-wrapped, not leaked.
    model = _TinyModel()
    calibrator = DynamicThresholdCalibrator()

    with record_softmax_sparsity(model, calibrator, threshold_trials=[1e-3]):
        model.self_attn(torch.randn(1, 2, 8, 32))
    count_after_exit = len(calibrator._scale_factors)

    model.self_attn(torch.randn(1, 2, 8, 32))  # outside any context now
    assert len(calibrator._scale_factors) == count_after_exit


def test_record_softmax_sparsity_restores_on_exception() -> None:
    model = _TinyModel()
    calibrator = DynamicThresholdCalibrator()

    try:
        with record_softmax_sparsity(model, calibrator, threshold_trials=[1e-3]):
            raise RuntimeError("boom")
    except RuntimeError:
        pass

    assert F.softmax is ORIGINAL_SOFTMAX
    # forward must be un-wrapped even though the context exited via exception, before any
    # attention module was even called (patched[] is populated but sparse_softmax never ran).
    model.self_attn(torch.randn(1, 2, 8, 32))
    assert len(calibrator._scale_factors) == 0


def test_record_softmax_sparsity_averages_across_multiple_calls() -> None:
    """Multiple calls within one context (e.g. one per attention layer of a single forward
    pass, all sharing the same key/value length) must be averaged into a single observation
    per threshold when the context exits, not recorded as independent points -- see the module
    docstring for why."""
    model = _TinyModel()
    calibrator = DynamicThresholdCalibrator()
    with record_softmax_sparsity(model, calibrator, threshold_trials=[1e-3, 1e-2]):
        model.self_attn(torch.randn(1, 2, 8, 32))
        model.self_attn(torch.randn(1, 4, 8, 32))  # same key/value length (32), different shape otherwise

    assert len(calibrator._scale_factors) == 2
    assert len(calibrator._sparsities) == 2


def test_record_softmax_sparsity_rejects_mixed_key_value_lengths() -> None:
    """A model mixing full-attention and sliding-window layers (or any other reason different
    attention calls within one forward pass see different key/value lengths) must raise rather
    than silently averaging across lengths -- see the module docstring for why: the recorded
    scale_factor would otherwise depend on which layer happened to run first."""
    model = _TinyModel()
    calibrator = DynamicThresholdCalibrator()

    with (
        pytest.raises(RuntimeError, match="different key/value lengths"),
        record_softmax_sparsity(model, calibrator, threshold_trials=[1e-3]),
    ):
        model.self_attn(torch.randn(1, 2, 8, 32))
        model.self_attn(torch.randn(1, 2, 8, 16))

    # Nothing from the aborted context should have been recorded into the calibrator.
    assert len(calibrator._scale_factors) == 0


def test_record_softmax_sparsity_does_not_mask_a_real_exception_with_the_mixed_length_error() -> None:
    """If the with-block body itself raises (e.g. a real error partway through a forward pass)
    while mixed key/value lengths also happen to have been observed, the real exception must
    still be what the caller sees -- not this context's own mixed-key/value-length RuntimeError,
    which would otherwise silently replace it in the finally block and hide the actual bug."""
    model = _TinyModel()
    calibrator = DynamicThresholdCalibrator()

    with (
        pytest.raises(ValueError, match="the real error"),
        record_softmax_sparsity(model, calibrator, threshold_trials=[1e-3]),
    ):
        model.self_attn(torch.randn(1, 2, 8, 32))
        model.self_attn(torch.randn(1, 2, 8, 16))
        raise ValueError("the real error")

    assert len(calibrator._scale_factors) == 0


def test_record_softmax_sparsity_averages_sparsity_values_correctly() -> None:
    import quark.contrib.attention_sparsity.calibration.context as context_module

    class _FakeMethod:
        def __init__(self, block_size: int, query_block_size: int) -> None:
            pass

        def calculate_sparsities(self, scores: torch.Tensor, thresholds: list[float]) -> list[float]:
            # Return a distinct, known sparsity per call so the average is checkable.
            call_index = int(scores[0, 0, 0, 0].item())
            return [0.1 * call_index for _ in thresholds]

    original_method_cls = context_module.FlashSkipSoftmax
    context_module.FlashSkipSoftmax = _FakeMethod  # type: ignore[assignment]
    try:
        model = _TinyModel()
        calibrator = DynamicThresholdCalibrator()
        with record_softmax_sparsity(model, calibrator, threshold_trials=[1e-3, 1e-2]):
            model.self_attn(torch.full((1, 2, 8, 32), 1.0))  # sparsity 0.1 for both thresholds
            model.self_attn(torch.full((1, 2, 8, 32), 3.0))  # sparsity 0.3 for both thresholds; same key/value length
    finally:
        context_module.FlashSkipSoftmax = original_method_cls

    assert calibrator._sparsities == pytest.approx([0.2, 0.2])


def test_record_softmax_sparsity_raises_on_softmax_quant_spec() -> None:
    model = _TinyModel()

    class _FakeQuantConfig:
        softmax_quant_spec = object()

    model.quant_config = _FakeQuantConfig()
    calibrator = DynamicThresholdCalibrator()

    with (
        pytest.raises(RuntimeError, match="softmax_quant_spec"),
        record_softmax_sparsity(model, calibrator, threshold_trials=[1e-3]),
    ):
        pass
