#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

from dataclasses import replace
from unittest.mock import MagicMock

import pytest
from test_for_torch.experimental.quant_perf.testing import make_spec, roofline_search_state

from quark.experimental.torch.quant_perf.evaluation.throughput import ThroughputMeasurement
from quark.experimental.torch.quant_perf.pipeline.candidate_validation import run_candidate_retest
from quark.experimental.torch.quant_perf.pipeline.performance_policy import (
    RetestDisposition,
    aba_gain,
    abba_gain,
    decide_confirmed_retest,
    effective_keep_floor,
    resolve_performance_target,
    screen_retest_mode,
)


@pytest.fixture
def target_spec(tmp_path):
    return make_spec(tmp_path, isl=1024, osl=1024, performance_mode="optimize")


@pytest.mark.parametrize(
    "method,speedup,overrides,gain,source",
    [
        ("profile_roofline", 2.0, {}, 1.818181818, "roofline_auto"),
        ("op_roofline", 2.0, {}, 1.818181818, "roofline_auto"),
        ("profile_roofline", 2.0, {"target_gain": 3.0}, 3.0, "user"),
        ("profile_roofline", 2.0, {"performance_mode": "off"}, None, "not_requested"),
        ("profile_roofline", 2.0, {"performance_mode": "measure"}, None, "not_requested"),
        ("profile_roofline", 0.8, {}, 1.0, "roofline_auto"),
        ("profile_roofline", 1.0, {}, 1.0, "roofline_auto"),
        ("profile_roofline", 1.05, {}, 1.0, "roofline_auto"),
    ],
)
def test_target_precedence_and_accepted_decode_prediction(target_spec, method, speedup, overrides, gain, source):
    target = resolve_performance_target(replace(target_spec, **overrides), roofline_search_state(method, speedup))
    assert (target["gain"], target["source"]) == (pytest.approx(gain), source)
    assert target["roofline"]["gain"] == speedup
    assert target["roofline"]["method"] == method
    assert target["roofline"]["scope"] == "decode"


@pytest.mark.parametrize("speedup", [None, True, 0.0, -1.0, float("nan"), float("inf")])
def test_invalid_roofline_uses_legacy_target(target_spec, speedup):
    target = resolve_performance_target(target_spec, roofline_search_state(gain=speedup))
    assert (target["gain"], target["source"]) == (1.2, "legacy_fallback")
    assert target["roofline"] is None


@pytest.mark.parametrize("field,value", [("isl", 8192), ("score_batch", 128), ("num_gpus", 2), ("gpu_type", "mi300x")])
def test_workload_mismatch_cannot_authorize_automatic_target(target_spec, field, value):
    state = roofline_search_state()
    state["mix_precision_search"]["result"]["roofline_context"][field] = value
    target = resolve_performance_target(target_spec, state)
    assert target["source"] == "legacy_fallback"
    assert target["roofline"] is None


def _measurement(tps: float, relative_mad: float = 0.002, stable: bool = True):
    return ThroughputMeasurement(
        samples_tps=(tps - 1.0, tps, tps + 1.0),
        median_tps=tps,
        mad_tps=1.0,
        relative_mad=relative_mad,
        warmup_tps=tps - 2.0,
        stable=stable,
    )


def test_effective_floor_respects_user_floor_and_measured_noise():
    assert effective_keep_floor(
        0.01,
        _measurement(100.0, relative_mad=0.002),
        _measurement(102.0, relative_mad=0.008),
    ) == pytest.approx(0.016)


def test_screen_routes_candidates_by_gain_and_priority():
    cases = (
        (106.0, 5, None, RetestDisposition.CONFIRM_ABA),
        (102.5, 5, 1.08, RetestDisposition.CONFIRM_ABBA),
        (100.4, 2, None, RetestDisposition.CONFIRM_ABBA),
        (100.4, 6, None, RetestDisposition.NEEDS_REVIEW),
    )

    for candidate_tps, trace_rank, micro_speedup, expected in cases:
        result = screen_retest_mode(
            _measurement(100.0),
            _measurement(candidate_tps),
            keep_floor=0.01,
            trace_rank=trace_rank,
            micro_speedup=micro_speedup,
        )
        assert result.disposition is expected


def test_aba_and_abba_use_drift_corrected_geometric_gain():
    assert aba_gain(100.0, 110.0, 102.0) == pytest.approx(110.0 / (100.0 * 102.0) ** 0.5)
    assert abba_gain(100.0, 110.0, 112.0, 102.0) == pytest.approx(((110.0 * 112.0) / (100.0 * 102.0)) ** 0.5)


def test_confirmed_retest_keeps_only_past_effective_floor():
    assert decide_confirmed_retest(1.04, 0.02) is RetestDisposition.KEEP
    assert decide_confirmed_retest(1.01, 0.02) is RetestDisposition.NEEDS_REVIEW
    assert decide_confirmed_retest(0.99, 0.02) is RetestDisposition.DROP_CONFIRMED


def test_strong_stable_gain_uses_aba_to_recheck_anchor_drift():
    anchor_first = _measurement(100.0)
    candidate_first = _measurement(108.0)
    anchor_second = _measurement(101.0)
    deactivate = MagicMock()
    measure_candidate = MagicMock()

    result = run_candidate_retest(
        anchor_first,
        candidate_first,
        keep_floor=0.01,
        trace_rank=5,
        micro_speedup=None,
        deactivate=deactivate,
        measure_anchor=MagicMock(return_value=anchor_second),
        measure_candidate=measure_candidate,
    )

    assert result.mode == "aba"
    assert result.anchor_measurements == (anchor_first, anchor_second)
    assert result.candidate_measurements == (candidate_first,)
    deactivate.assert_called_once()
    measure_candidate.assert_not_called()
