#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

import importlib.util
from pathlib import Path

SCRIPT = (
    Path(__file__).resolve().parents[5]
    / "quark/experimental/torch/quant_perf/skills/fusion/scripts/compare_trace_summaries.py"
)
SPEC = importlib.util.spec_from_file_location("fusion_count_contract", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
COMPARE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(COMPARE)


def summary(**counts: int) -> dict:
    return {
        "gpu_event_count": sum(counts.values()),
        "kernel_summary": [
            {
                "family": name,
                "operation_count": count,
                "sum_us": count * 2,
                "percentage": 1,
            }
            for name, count in counts.items()
        ],
    }


def contract() -> dict:
    return {
        "transitions": [{"family": "layout_copy", "before": 6, "after": 0}],
        "unchanged_others": True,
    }


def test_layout_elimination_needs_no_new_kernel(tmp_path: Path) -> None:
    result = COMPARE.compare(summary(layout_copy=6, gemm=6), summary(gemm=6), count_contract=contract())
    assert result["expectations_passed"] is True
    assert result["count_contract"]["transitions"]["layout_copy"]["passed"] is True
    assert result["kernel_count_delta"] == -6
    path = tmp_path / "comparison.md"
    COMPARE.write_markdown(path, result)
    assert "EXACT `layout_copy`" in path.read_text()


def test_unchanged_others_checks_small_families() -> None:
    result = COMPARE.compare(
        summary(layout_copy=6, gemm=6, tiny=1),
        summary(gemm=6, tiny=2),
        threshold_pct=100,
        count_contract=contract(),
    )
    assert result["expectations_passed"] is False
    assert result["count_contract"]["unchanged_other_families"]["tiny"] is False


def test_exact_count_not_only_direction() -> None:
    result = COMPARE.compare(summary(layout_copy=7, gemm=6), summary(gemm=6), count_contract=contract())
    assert result["expectations_passed"] is False


def test_no_expectations_is_not_a_mechanism_pass() -> None:
    result = COMPARE.compare(summary(gemm=6), summary(gemm=6))
    assert result["expectations_supplied"] is False
    assert result["expectations_passed"] is None
