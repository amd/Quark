#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Performance targets and noise-aware throughput validation policies."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from quark.experimental.torch.quant_perf.evaluation.throughput import ThroughputMeasurement

if TYPE_CHECKING:
    from quark.experimental.torch.quant_perf.session.spec import Spec
    from quark.experimental.torch.quant_perf.session.state import SessionState

# Remaining improvement is roofline_gain / measured_gain - 1, rather than
# the shortfall as a fraction of the roofline prediction.
ROOFLINE_REMAINING_GAIN_TOLERANCE = 0.10
LEGACY_TARGET_GAIN = 1.2


def _accepted_roofline(spec: Spec, state: SessionState) -> dict[str, Any] | None:
    result = (state.get("mix_precision_search") or {}).get("result") or {}
    context = result.get("roofline_context") or {}
    expected = {
        "gpu_type": "mi355x" if spec.gpu_type == "mi350x" else spec.gpu_type,
        "num_gpus": spec.tp,
        "score_batch": spec.bench_concurrency,
        "isl": spec.isl,
        "osl": spec.osl,
    }
    candidate = state.get("best_candidate")
    if candidate is None or spec.skip_quantization or any(context.get(key) != value for key, value in expected.items()):
        return None
    row: dict[str, Any] = next((row for row in result.get("all_results") or [] if row.get("config") == candidate), {})
    metrics = row.get("roofline") or {}
    method = metrics.get("source", "op_roofline")
    if method not in {"profile_roofline", "op_roofline"} or context.get("method", method) != method:
        return None
    gain = metrics.get("predicted_speedup" if method == "profile_roofline" else "theoretical_speedup")
    if isinstance(gain, bool) or not isinstance(gain, int | float) or not math.isfinite(gain) or gain <= 0:
        return None
    return {
        "gain": float(gain),
        "method": method,
        "scope": "decode",  # Current predictions omit prefill; throughput measures full generation.
        "candidate": dict(candidate),
        "context": dict(context),
    }


def resolve_performance_target(spec: Spec, state: SessionState) -> dict[str, Any]:
    """Resolve execution policy without changing the requested target.

    Match the exported, accuracy-accepted candidate, including any fallback;
    search rankings and normalized scores are not throughput multipliers.
    """
    roofline = _accepted_roofline(spec, state)
    gain = spec.target_gain
    source = "user" if gain is not None else "not_requested"
    if gain is None and spec.effective_performance_mode == "optimize":
        gain = (
            max(1.0, roofline["gain"] / (1.0 + ROOFLINE_REMAINING_GAIN_TOLERANCE))
            if roofline is not None
            else LEGACY_TARGET_GAIN
        )
        source = "roofline_auto" if roofline is not None else "legacy_fallback"
    return {"gain": gain, "source": source, "roofline": roofline}


class RetestDisposition(StrEnum):
    KEEP = "keep"
    DROP_CONFIRMED = "drop_confirmed"
    CONFIRM_ABA = "confirm_aba"
    CONFIRM_ABBA = "confirm_abba"
    CONFIRM_NEGATIVE = "confirm_negative"
    NEEDS_REVIEW = "needs_review"
    RETRYABLE_FAULT = "retryable_fault"


@dataclass(frozen=True)
class RetestScreen:
    disposition: RetestDisposition
    gain: float
    effective_floor: float
    strong_threshold: float


def effective_keep_floor(
    keep_floor: float,
    *measurements: ThroughputMeasurement,
) -> float:
    noise = max(
        (measurement.relative_mad for measurement in measurements),
        default=0.0,
    )
    return max(float(keep_floor), 2.0 * noise)


def screen_retest_mode(
    anchor: ThroughputMeasurement,
    candidate: ThroughputMeasurement,
    *,
    keep_floor: float,
    trace_rank: int | None,
    micro_speedup: float | None,
) -> RetestScreen:
    floor = effective_keep_floor(keep_floor, anchor, candidate)
    strong = max(0.05, 3.0 * floor)
    gain = candidate.median_tps / anchor.median_tps - 1.0
    if not anchor.stable or not candidate.stable:
        disposition = RetestDisposition.RETRYABLE_FAULT
    elif gain >= strong:
        disposition = RetestDisposition.CONFIRM_ABA
    elif gain > floor:
        disposition = RetestDisposition.CONFIRM_ABBA
    elif abs(gain) <= floor:
        high_priority = (micro_speedup is not None and micro_speedup >= 1.05) or (
            trace_rank is not None and trace_rank <= 3
        )
        disposition = RetestDisposition.CONFIRM_ABBA if high_priority else RetestDisposition.NEEDS_REVIEW
    elif gain <= -strong:
        disposition = RetestDisposition.CONFIRM_NEGATIVE
    else:
        disposition = RetestDisposition.NEEDS_REVIEW
    return RetestScreen(disposition, gain, floor, strong)


def aba_gain(a1_tps: float, b1_tps: float, a2_tps: float) -> float:
    return b1_tps / math.sqrt(a1_tps * a2_tps)


def abba_gain(
    a1_tps: float,
    b1_tps: float,
    b2_tps: float,
    a2_tps: float,
) -> float:
    return math.sqrt((b1_tps * b2_tps) / (a1_tps * a2_tps))


def decide_confirmed_retest(
    gain_multiplier: float,
    effective_floor: float,
) -> RetestDisposition:
    incremental = gain_multiplier - 1.0
    if incremental > effective_floor:
        return RetestDisposition.KEEP
    if incremental <= 0.0:
        return RetestDisposition.DROP_CONFIRMED
    return RetestDisposition.NEEDS_REVIEW
