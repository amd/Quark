#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

import pytest

SKILL = Path(__file__).resolve().parents[5] / "quark/experimental/torch/quant_perf/skills/fusion"
SCRIPT = SKILL / "scripts/audit_run_state.py"
SPEC = importlib.util.spec_from_file_location("fusion_run_state_audit", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)


def artifact(root: Path, name: str) -> dict:
    payload = f"test fixture: {name}\n".encode()
    (root / name).write_bytes(payload)
    return {"path": name, "sha256": hashlib.sha256(payload).hexdigest()}


def state_through(root: Path, last: str | None = None) -> dict:
    stages = {}
    last_index = AUDIT.STAGES.index(last) if last else -1
    for index, name in enumerate(AUDIT.STAGES):
        passed = index <= last_index
        stages[name] = {
            "status": "pass" if passed else "not_run",
            "reason": "Recorded fixture result" if passed else "Prerequisite pending",
            "artifacts": [artifact(root, f"{name}.log")] if passed else [],
        }
    if last_index >= 2:
        stages["quality"]["acceptance_mode"] = "real"
    if last_index >= 4:
        stages["performance"]["scope"] = "target"
    return {
        "schema_version": 1,
        "experiment_id": "test-attempt-1",
        "contract": artifact(root, "experiment.json"),
        "stages": stages,
        "verdict": "not_proven",
    }


def test_diagnostic_benchmark_cannot_validate_target(tmp_path: Path) -> None:
    state = state_through(tmp_path, "performance")
    state["stages"]["performance"]["scope"] = "diagnostic"
    state["verdict"] = "validated"
    assert "validated requires all gates pass and target performance" in AUDIT.audit(state, tmp_path)["errors"]


def test_all_recorded_target_gates_pass(tmp_path: Path) -> None:
    state = state_through(tmp_path, "performance")
    state["verdict"] = "validated"
    result = AUDIT.audit(state, tmp_path, final=True, require_stage="performance")
    assert result["integrity_passed"] is True
    assert result["recorded_target_gates_passed"] is True
    assert "not raw accuracy" in result["caveat"]


@pytest.mark.parametrize("failed_stage", ["mechanism", "quality"])
def test_managed_rejection_preserves_integrity(tmp_path: Path, failed_stage: str) -> None:
    state = state_through(tmp_path, "unit")
    state.update(validation_mode="managed", verdict="rejected")
    for name in AUDIT.STAGE_ORDERS["managed"][2:]:
        state["stages"][name] = {
            "status": "fail" if name == failed_stage else "pass",
            "reason": "Recorded managed gate result",
            "artifacts": [artifact(tmp_path, f"{name}.log")],
        }
        if name == "quality":
            state["stages"][name]["acceptance_mode"] = "real"
        if name == failed_stage:
            break
    result = AUDIT.audit(state, tmp_path, final=True)
    assert result["integrity_passed"] is True
    assert result["recorded_target_gates_passed"] is False
    assert AUDIT.audit(state, tmp_path, require_stage=failed_stage)["integrity_passed"] is False


def test_managed_quality_requires_passing_mechanism(tmp_path: Path) -> None:
    state = state_through(tmp_path, "quality")
    state["validation_mode"] = "managed"
    assert "quality executed without passing mechanism" in AUDIT.audit(state, tmp_path)["errors"]


def test_standalone_mechanism_requires_passing_quality(tmp_path: Path) -> None:
    state = state_through(tmp_path, "mechanism")
    state["stages"]["quality"].update(status="not_run", artifacts=[])
    assert "mechanism executed without passing quality" in AUDIT.audit(state, tmp_path)["errors"]


@pytest.mark.parametrize("mutation", ["missing", "changed"])
def test_artifact_integrity(tmp_path: Path, mutation: str) -> None:
    state = state_through(tmp_path, "baseline")
    if mutation == "missing":
        state["contract"]["path"] = "missing.json"
    else:
        (tmp_path / "baseline.log").write_text("changed evidence")
    assert AUDIT.audit(state, tmp_path)["integrity_passed"] is False
