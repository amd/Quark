#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Compact accuracy diagnostics shared by managed and independent reports."""

import json
from pathlib import Path
from typing import Any


def accuracy_diagnostics(session_dir: Path) -> list[dict[str, Any]]:
    rows = []
    for path in sorted((session_dir / "evaluation").glob("*/attempt-*/profile.json")):
        try:
            profile = json.loads(path.read_text())
        except (OSError, ValueError):
            profile = {}
        artifact = path.with_name("context_diagnostics.json")
        try:
            data = json.loads(artifact.read_text())
        except (OSError, ValueError):
            data = {}
        checked = bool(profile.get("think_end_token"))
        try:
            baseline = json.loads(path.with_name("baseline_diagnosis.json").read_text())
        except (OSError, ValueError):
            baseline = {}
        rows.append(
            {
                "attempt": str(path.parent.relative_to(session_dir / "evaluation")),
                "artifact": str(artifact),
                "status": "complete" if data.get("completed") else "incomplete" if data else "unavailable",
                "requested_budget": data.get("requested_max_gen_toks", profile.get("requested_max_gen_toks")),
                "resolved_budget": profile.get("max_gen_toks"),
                "budget_source": (profile.get("length_sources") or {}).get("max_gen_toks", "unknown"),
                "num_requests": data.get("num_requests"),
                "length_stops": data.get("length_stops"),
                "marker_checked": checked,
                "missing_markers": len(data.get("invalid_reasoning", [])) if data and checked else None,
                "baseline_diagnosis": baseline,
            }
        )
    return rows


def render_accuracy_diagnostics(rows: list[dict[str, Any]]) -> list[str]:
    lines = []
    for values in rows:
        row = {key: "unavailable" if value is None else value for key, value in values.items()}
        missing = row["missing_markers"] if row["marker_checked"] else "not checked"
        lines.append(
            f"- Diagnostics [{row['attempt']}]({row['artifact']}): {row['status']}; "
            f"output budget {row['requested_budget']} → {row['resolved_budget']} ({row['budget_source']}); "
            f"requests {row['num_requests']}; length stops {row['length_stops']}; missing markers {missing}."
        )
        baseline = values.get("baseline_diagnosis") or {}
        if baseline and baseline.get("status") != "healthy":
            lines.append(
                f"  Baseline diagnosis: `{baseline.get('status')}`; established faults: `{baseline.get('faults') or 'none'}`."
            )
            reference = baseline.get("reference") or {}
            if reference:
                lines.append(
                    f"  Public reference: {reference.get('score')}, `{reference.get('setting')}` "
                    f"([{reference.get('source')}]({reference.get('source')})); context only, not an acceptance threshold."
                )
    if rows:
        lines.append(
            "- A length stop alone does not imply an incorrect answer; incomplete counts cover observed outputs only."
        )
    return lines or ["- Accuracy diagnostics: unavailable."]
