#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Audit recorded fusion gates and artifact hashes, not scientific validity."""

from __future__ import annotations

import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

STAGES = ("baseline", "unit", "quality", "mechanism", "performance")
STAGE_ORDERS = {
    "standalone": STAGES,
    "managed": ("baseline", "unit", "mechanism", "quality", "performance"),
}
SCHEMA = Path(__file__).resolve().parents[1] / "references/contracts/run-state.schema.json"


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON number: {value}")


def load_json(path: Path) -> Any:
    return json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=_unique_keys,
        parse_constant=_reject_constant,
    )


def artifact_refs(state: dict[str, Any]) -> list[dict[str, str]]:
    return [state["contract"]] + [ref for stage in state["stages"].values() for ref in stage["artifacts"]]


def check_artifact(root: Path, ref: dict[str, str]) -> str | None:
    relative = Path(ref["path"])
    resolved = (root / relative).resolve()
    if relative.is_absolute() or ".." in relative.parts or root not in resolved.parents:
        return f"artifact escapes run root: {relative}"
    if not resolved.is_file():
        return f"missing artifact: {relative}"
    digest = hashlib.sha256()
    with resolved.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != ref["sha256"].lower():
        return f"artifact SHA256 mismatch: {relative}"
    return None


def paired_accuracy_passes(gate: dict[str, Any]) -> bool:
    total = gate["total"]
    baseline = gate["baseline_correct"]
    candidate = gate["candidate_correct"]
    if baseline > total or candidate > total:
        raise ValueError("paired accuracy correct count exceeds total")
    floor = Fraction(str(gate["minimum_pct"]))
    limit = Fraction(str(gate["max_drop_pp"]))
    return (
        baseline * 100 >= floor * total
        and candidate * 100 >= floor * total
        and (baseline - candidate) * 100 <= limit * total
    )


def audit(
    state: dict[str, Any],
    root: Path,
    *,
    require_stage: str | None = None,
    final: bool = False,
) -> dict[str, Any]:
    root = root.resolve()
    errors = [
        f"schema {'.'.join(map(str, error.absolute_path))}: {error.message}"
        for error in Draft202012Validator(load_json(SCHEMA)).iter_errors(state)
    ]
    recorded_target_gates_passed = False
    if not errors:
        for ref in artifact_refs(state):
            try:
                error = check_artifact(root, ref)
            except OSError as exc:
                error = f"cannot read artifact {ref['path']}: {exc}"
            if error:
                errors.append(error)

        stages = state["stages"]
        ordered_stages = STAGE_ORDERS[state.get("validation_mode", "standalone")]
        for index, name in enumerate(ordered_stages):
            stage = stages[name]
            if stage["status"] != "not_run":
                for prerequisite in ordered_stages[:index]:
                    if stages[prerequisite]["status"] != "pass":
                        errors.append(f"{name} executed without passing {prerequisite}")
            if final and stage["status"] == "running":
                errors.append(f"final report has running stage: {name}")

        quality = stages["quality"]
        if quality["status"] != "not_run" and "acceptance_mode" not in quality:
            errors.append("executed quality needs real/not_applicable acceptance_mode")
        if "paired_accuracy" in quality:
            try:
                expected = "pass" if paired_accuracy_passes(quality["paired_accuracy"]) else "fail"
                if quality["status"] != expected:
                    errors.append(f"paired accuracy computes {expected}, not {quality['status']}")
            except ValueError as exc:
                errors.append(str(exc))

        performance = stages["performance"]
        if performance["status"] != "not_run" and "scope" not in performance:
            errors.append("executed performance needs target/diagnostic scope")
        recorded_target_gates_passed = (
            all(stages[name]["status"] == "pass" for name in STAGES) and performance.get("scope") == "target"
        )
        if state["verdict"] == "validated" and not recorded_target_gates_passed:
            errors.append("validated requires all gates pass and target performance")
        if state["verdict"] == "local_only" and stages["unit"]["status"] != "pass":
            errors.append("local_only requires passing unit evidence")
        if require_stage is not None:
            if require_stage not in STAGES:
                errors.append(f"unknown required stage: {require_stage}")
            elif stages[require_stage]["status"] != "pass":
                errors.append(f"required stage is not pass: {require_stage}")

    return {
        "integrity_passed": not errors,
        "recorded_target_gates_passed": recorded_target_gates_passed and not errors,
        "required_stage": require_stage,
        "errors": errors,
        "caveat": "This checks recorded gates and file integrity, not raw accuracy, trace comparability or a causal serving speedup.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("state", type=Path)
    parser.add_argument("--require-stage", choices=STAGES)
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args()
    try:
        state = load_json(args.state)
        result = audit(state, args.state.parent, require_stage=args.require_stage, final=args.final)
        if args.output_json:
            protected = {args.state.resolve()}
            if not list(Draft202012Validator(load_json(SCHEMA)).iter_errors(state)):
                protected.update((args.state.parent / ref["path"]).resolve() for ref in artifact_refs(state))
            if args.output_json.resolve() in protected:
                raise ValueError("audit output must not overwrite state or evidence")
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError) as exc:
        parser.exit(2, f"audit error: {exc}\n")
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["integrity_passed"] else 2)


if __name__ == "__main__":
    main()
