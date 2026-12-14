#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Frozen fusion acceptance policy, independent of kernel positive-gain retention."""

from __future__ import annotations

import math
from typing import Any

FUSION_POLICY: dict[str, Any] = {
    "version": 4,
    "name": "mechanism_and_measured_non_regression",
    "accuracy_reference": "fixed pre-fusion stack",
    "candidate_quality_tolerance": "predeclared maximum absolute accuracy drop",
    "performance_order": ["A1", "B1", "B2", "A2"],
    "minimum_multiplier": 1.0,
    "require_stable_complete_arms": True,
    "maximum_control_relative_drift": 0.015,
    "require_paired_direction_agreement": True,
    "require_cumulative_non_regression": True,
    "noise_role": "diagnostic; neutral system impact is eligible",
}

# A complete ABBA that is inconclusive (unstable arm, control drift or paired
# direction disagreement) is replaced in-process this many times. Every
# attempt's samples are preserved; only a comparable attempt yields a verdict.
INCONCLUSIVE_ABBA_REPLACEMENTS = 1


class FusionEnvironmentError(RuntimeError):
    """Managed baseline execution or measurement could not run reliably."""


class FusionValidationFailure(RuntimeError):
    """A valid comparison rejected this implementation, not the mechanism."""


class FusionEvidenceError(RuntimeError):
    """Execution or evidence was incomplete; no acceptance verdict is possible."""


class FusionIntegrityError(RuntimeError):
    """Source ownership or immutable evidence changed; automatic repair is unsafe."""


def fusion_performance_decision(arms: list[dict[str, Any]]) -> dict[str, Any]:
    """Require the fixed complete order and stable positive finite measurements."""
    valid = len(arms) == 4 and [arm.get("arm") for arm in arms] == FUSION_POLICY["performance_order"]
    medians = [float(arm.get("measurement", {}).get("median_tps", 0)) for arm in arms]
    valid = valid and all(math.isfinite(value) and value > 0 for value in medians)
    valid = valid and all(arm.get("measurement", {}).get("stable") is True for arm in arms)
    valid = valid and all(len(arm.get("measurement", {}).get("samples_tps", [])) >= 3 for arm in arms)
    valid = valid and all(
        math.isfinite(float(value)) and float(value) > 0
        for arm in arms
        for value in arm.get("measurement", {}).get("samples_tps", [])
    )
    valid = valid and all(
        math.isfinite(float(arm.get("measurement", {}).get("relative_mad", -1)))
        and float(arm.get("measurement", {}).get("relative_mad", -1)) >= 0
        for arm in arms
    )
    multiplier = math.sqrt(medians[1] * medians[2] / (medians[0] * medians[3])) if valid else None
    noise = max((float(arm.get("measurement", {}).get("relative_mad", 0)) for arm in arms), default=0)
    control_drift = (
        max(
            max(medians[0], medians[3]) / min(medians[0], medians[3]) - 1,
            max(medians[1], medians[2]) / min(medians[1], medians[2]) - 1,
        )
        if valid
        else None
    )
    pairs = [medians[1] / medians[0], medians[2] / medians[3]] if valid else []
    direction_agrees = bool(pairs) and (min(pairs) >= 1 or max(pairs) < 1)
    comparable = (
        valid
        and control_drift is not None
        and control_drift <= FUSION_POLICY["maximum_control_relative_drift"]
        and direction_agrees
    )
    passed = comparable and multiplier is not None and multiplier >= 1.0
    interpretation = "not proven"
    if valid and not comparable:
        interpretation = "inconclusive: control drift or paired direction disagreement"
    elif valid and multiplier is not None:
        if multiplier >= 1:
            interpretation = "local win / end-to-end neutral" if multiplier - 1 <= 2 * noise else "measured improvement"
        else:
            interpretation = "inconclusive" if 1 - multiplier <= 2 * noise else "regression"
    return {
        "policy": dict(FUSION_POLICY),
        "passed": passed,
        "complete_stable_abba": valid,
        "comparable": comparable,
        "maximum_observed_control_drift": control_drift,
        "paired_multipliers": pairs,
        "multiplier": multiplier,
        "max_relative_mad": noise,
        "interpretation": interpretation,
        "statistical_limit": "four independent process arms; measured non-regression is not a confidence bound",
    }
