#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Compare two analyze_trace.py JSON summaries and verify fusion engagement."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument(
        "--threshold-pct",
        type=float,
        default=1.0,
        help="Display threshold only; all_kernel_deltas always retains every family",
    )
    parser.add_argument(
        "--count-contract",
        type=Path,
        help="Exact family counts and optional closure over all other families",
    )
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--output-md", type=Path)
    return parser.parse_args()


def load(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if not isinstance(payload.get("kernel_summary"), list):
        raise TypeError(f"{path}: not an analyze_trace.py summary")
    return payload


def check_count_contract(before: dict[str, Any], after: dict[str, Any], contract: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(contract, dict) or set(contract) != {
        "transitions",
        "unchanged_others",
    }:
        raise ValueError("count contract requires only transitions and unchanged_others")
    if type(contract["unchanged_others"]) is not bool:
        raise ValueError("unchanged_others must be boolean")
    transitions = contract["transitions"]
    if not isinstance(transitions, list) or not transitions:
        raise ValueError("transitions must be a nonempty list")

    counts = []
    for summary in (before, after):
        rows: dict[str, int] = {}
        for row in summary["kernel_summary"]:
            name, count = row["family"], row["operation_count"]
            if not isinstance(name, str) or not name or name in rows:
                raise ValueError("summary families must be nonempty and unique")
            if type(count) is not int or count < 0:
                raise ValueError("summary counts must be nonnegative integers")
            rows[name] = count
        total = summary.get("gpu_event_count")
        if type(total) is not int or total < 0:
            raise ValueError("gpu_event_count must be a nonnegative integer")
        if sum(rows.values()) != total:
            raise ValueError("summary family counts do not sum to gpu_event_count")
        counts.append(rows)
    old, new = counts
    checks: dict[str, Any] = {}
    for transition in transitions:
        if not isinstance(transition, dict) or set(transition) != {
            "family",
            "before",
            "after",
        }:
            raise ValueError("each transition requires only family, before and after")
        name = transition["family"]
        if not isinstance(name, str) or not name or name in checks:
            raise ValueError("contract families must be nonempty and unique")
        if any(type(transition[key]) is not int or transition[key] < 0 for key in ("before", "after")):
            raise ValueError("expected counts must be nonnegative integers")
        checks[name] = {
            "before": old.get(name, 0),
            "after": new.get(name, 0),
            "expected_before": transition["before"],
            "expected_after": transition["after"],
            "passed": (old.get(name, 0), new.get(name, 0)) == (transition["before"], transition["after"]),
        }
    others = (
        {name: old.get(name, 0) == new.get(name, 0) for name in sorted((set(old) | set(new)) - set(checks))}
        if contract["unchanged_others"]
        else {}
    )
    return {
        "transitions": checks,
        "unchanged_other_families": others,
        "passed": all(check["passed"] for check in checks.values()) and all(others.values()),
    }


def compare(
    before: dict[str, Any],
    after: dict[str, Any],
    *,
    threshold_pct: float = 1.0,
    count_contract: dict[str, Any] | None = None,
) -> dict[str, Any]:
    before_rows = {row["family"]: row for row in before["kernel_summary"]}
    after_rows = {row["family"]: row for row in after["kernel_summary"]}
    before_total = float(before.get("aggregate_kernel_time_us", 0.0))
    after_total = float(after.get("aggregate_kernel_time_us", 0.0))
    rows = []
    for name in sorted(set(before_rows) | set(after_rows)):
        old = before_rows.get(name, {})
        new = after_rows.get(name, {})
        old_count = int(old.get("operation_count", 0))
        new_count = int(new.get("operation_count", 0))
        old_sum = float(old.get("sum_us", 0.0))
        new_sum = float(new.get("sum_us", 0.0))
        old_pct = float(old.get("percentage", 0.0))
        new_pct = float(new.get("percentage", 0.0))
        rows.append(
            {
                "family": name,
                "before_count": old_count,
                "after_count": new_count,
                "count_delta": new_count - old_count,
                "before_sum_us": old_sum,
                "after_sum_us": new_sum,
                "time_delta_us": new_sum - old_sum,
                "before_percentage": old_pct,
                "after_percentage": new_pct,
                "status": "GONE"
                if old_count and not new_count
                else "NEW"
                if new_count and not old_count
                else "CHANGED",
            }
        )
    rows.sort(key=lambda row: abs(row["time_delta_us"]), reverse=True)
    display_rows = [
        row
        for row in rows
        if max(row["before_percentage"], row["after_percentage"]) >= threshold_pct
        or row["before_count"] != row["after_count"]
    ]

    exact = check_count_contract(before, after, count_contract) if count_contract is not None else None
    return {
        "before_trace": before.get("trace"),
        "after_trace": after.get("trace"),
        "before_profile_mode": before.get("profile_mode"),
        "after_profile_mode": after.get("profile_mode"),
        "before_kernel_count": int(before.get("gpu_event_count", 0)),
        "after_kernel_count": int(after.get("gpu_event_count", 0)),
        "kernel_count_delta": int(after.get("gpu_event_count", 0)) - int(before.get("gpu_event_count", 0)),
        "before_aggregate_kernel_time_us": before_total,
        "after_aggregate_kernel_time_us": after_total,
        "aggregate_kernel_time_delta_us": after_total - before_total,
        "aggregate_kernel_time_delta_pct": (
            100.0 * (after_total - before_total) / before_total if before_total else None
        ),
        "count_contract": exact,
        "expectations_supplied": exact is not None,
        "expectations_passed": exact["passed"] if exact is not None else None,
        # Preserve the historical display field for callers. Never discard
        # same-count small families from machine-readable time accounting.
        "kernel_deltas": display_rows,
        "all_kernel_deltas": rows,
        "display_filter": {
            "threshold_pct": threshold_pct,
            "total_families": len(rows),
            "displayed_families": len(display_rows),
            "omitted_families": len(rows) - len(display_rows),
        },
        "caveat": "Aggregate kernel time is not wall time when streams overlap; pair this with identical end-to-end benchmarks.",
    }


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    delta_pct = payload["aggregate_kernel_time_delta_pct"]
    lines = [
        "# Before/After Kernel Trace Comparison",
        "",
        f"- BEFORE: `{payload['before_trace']}`",
        f"- AFTER: `{payload['after_trace']}`",
        (
            f"- GPU kernel events/nodes: `{payload['before_kernel_count']}` → `{payload['after_kernel_count']}` "
            f"(`{payload['kernel_count_delta']:+d}`)"
        ),
        (
            f"- Aggregate kernel time: `{payload['before_aggregate_kernel_time_us']:.3f} us` → "
            f"`{payload['after_aggregate_kernel_time_us']:.3f} us` "
            f"(`{'n/a' if delta_pct is None else f'{delta_pct:+.2f}%'}`)"
        ),
        f"- Explicit kernel-count checks passed: `{payload['expectations_passed']}`",
        "",
        "## Expected kernel transitions",
        "",
    ]
    if not payload["expectations_supplied"]:
        lines.append("- No explicit expectations supplied.")
    if payload["count_contract"] is not None:
        for name, check in payload["count_contract"]["transitions"].items():
            lines.append(
                f"- EXACT `{name}`: `{check['before']} -> {check['after']}` "
                f"(expected `{check['expected_before']} -> {check['expected_after']}`): `{check['passed']}`"
            )
        for name, passed in payload["count_contract"]["unchanged_other_families"].items():
            if not passed:
                lines.append(f"- UNEXPECTED COUNT CHANGE `{name}`")
    lines.extend(
        [
            "",
            "## Kernel movers",
            "",
            (
                f"Displayed families: {len(payload['kernel_deltas'])}/"
                f"{len(payload.get('all_kernel_deltas', payload['kernel_deltas']))}. "
                "The JSON `all_kernel_deltas` retains every family; "
                "use `--threshold-pct 0` to display all."
            ),
            "",
            "| Kernel family | Status | Count before | Count after | Sum before us | Sum after us | Delta us |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in payload["kernel_deltas"]:
        lines.append(
            f"| `{row['family']}` | {row['status']} | {row['before_count']} | {row['after_count']} | "
            f"{row['before_sum_us']:.3f} | {row['after_sum_us']:.3f} | {row['time_delta_us']:+.3f} |"
        )
    lines.extend(["", "> " + payload["caveat"], ""])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def main() -> None:
    args = parse_args()
    try:
        payload = compare(
            load(args.before),
            load(args.after),
            threshold_pct=args.threshold_pct,
            count_contract=json.loads(args.count_contract.read_text()) if args.count_contract else None,
        )
    except (OSError, TypeError, ValueError, KeyError) as exc:
        raise SystemExit(f"comparison error: {exc}") from exc
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    if args.output_md:
        write_markdown(args.output_md, payload)
    if not args.output_json and not args.output_md:
        print(json.dumps(payload, indent=2, sort_keys=True))
    if args.count_contract and not payload["expectations_passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
