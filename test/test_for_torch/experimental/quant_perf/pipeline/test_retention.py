#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from quark.experimental.torch.quant_perf.pipeline import retention
from quark.experimental.torch.quant_perf.session.spec import PerfResult, StageError


def test_restore_repo_revision_fails_closed_when_rebuild_fails(monkeypatch):
    reset = MagicMock()
    monkeypatch.setattr(retention, "reset_hard_to", reset)
    monkeypatch.setattr(
        retention,
        "rebuild_framework",
        MagicMock(return_value=(False, "compiler failed")),
    )

    with pytest.raises(StageError, match="rollback rebuild failed: compiler failed"):
        retention._restore_repo_revision(
            "/repo",
            "base-sha",
            requires_rebuild=True,
        )

    reset.assert_called_once_with("/repo", "base-sha")


def test_neutral_fusion_survives_kernel_keep_floor_and_uses_final_measured_gain():
    entry = {
        "active": True,
        "optimization_kind": "kernel_fusion",
        "patch": "F",
        "gain_before": 1.1,
        "accuracy_gap_after": 0.002,
    }
    ckpt = SimpleNamespace(
        state={
            "retention_stack": [entry],
            "final_fusion_gate": {
                "comparable": True,
                "passed": True,
                "patches": ["F"],
                "multiplier": 1.0,
            },
        },
        save=MagicMock(),
    )
    perf = PerfResult(["F"], 1.1)
    # A historical aggregate gain is not the fusion non-regression baseline.
    result = retention.CandidateRetentionService().reconcile_final_stack(
        perf,
        ckpt,
        quant_gain=1.0,
        quant_gap=0.0,
        measure_final_stack=lambda: (100.0, 109.0, 1.09, 0.02),
    )
    assert result == (1.09, 0.002)
    assert perf.gain == 1.09 and perf.patches == ["F"] and entry["active"]
    assert ckpt.state["final_retention"]["status"] == "accepted"


def test_final_fusion_regression_reverts_only_suffix_and_syncs_campaign(monkeypatch, tmp_path):
    kernel = {"active": True, "patch": "A", "gain_before": 1.0, "accuracy_gap_after": 0.001}
    first = {
        "active": True,
        "optimization_kind": "kernel_fusion",
        "patch": "F1",
        "candidate": "candidate-001",
        "gain_before": 1.1,
        "accuracy_gap_after": 0.002,
    }
    last = {**first, "patch": "F2", "candidate": "candidate-002", "gain_before": 1.101, "accuracy_gap_after": 0.003}
    campaign = {
        "status": "retained",
        "artifacts_dir": str(tmp_path),
        "shared_baseline": {},
        "candidates": [
            {"candidate": "candidate-001", "status": "retained"},
            {"candidate": "candidate-002", "status": "retained"},
        ],
    }
    (tmp_path / "campaign.json").write_text("{}")
    ckpt = SimpleNamespace(
        state={
            "retention_stack": [kernel, first, last],
            "fusion_patches": [dict(first), dict(last)],
            "retain_trials": [dict(first), dict(last)],
            "kernel_fusion": campaign,
        },
        save=MagicMock(),
        record_phase_event=MagicMock(),
    )
    perf = PerfResult(["A", "F1", "F2"], 1.2)
    rollback = MagicMock()
    monkeypatch.setattr(retention.CandidateRetentionService, "_rollback_retention_entry", rollback)
    measurements = iter([(1.09, False, ["F1", "F2"]), (1.102, True, ["F1"])])

    def measure():
        gain, passed, patches = next(measurements)
        ckpt.state["final_fusion_gate"] = {
            "comparable": True,
            "passed": passed,
            "patches": patches,
            "multiplier": gain / 1.1,
        }
        return 100.0, 100.0 * gain, gain, 0.02

    assert retention.CandidateRetentionService().reconcile_final_stack(
        perf,
        ckpt,
        quant_gain=1.0,
        quant_gap=0.0,
        measure_final_stack=measure,
    ) == (1.102, 0.002)
    rollback.assert_called_once_with(last, perf)
    assert kernel["active"] and first["active"] and not last["active"]
    assert campaign["retained"] == ["candidate-001"] and "shared_baseline" not in campaign
    assert campaign["candidates"][1]["status"] == "reverted"
    assert not ckpt.state["fusion_patches"][1]["active"] and not ckpt.state["retain_trials"][1]["active"]


def test_inconclusive_final_fusion_does_not_rollback_accepted_source(monkeypatch):
    entry = {"active": True, "optimization_kind": "kernel_fusion", "patch": "F", "gain_before": 1.1}
    ckpt = SimpleNamespace(state={"retention_stack": [entry]}, save=MagicMock())
    rollback = MagicMock()
    monkeypatch.setattr(retention.CandidateRetentionService, "_rollback_retention_entry", rollback)
    with pytest.raises(StageError, match="comparable source-bound ABBA"):
        retention.CandidateRetentionService().reconcile_final_stack(
            PerfResult(["F"], 1.1),
            ckpt,
            quant_gain=1.0,
            quant_gap=0.0,
            measure_final_stack=lambda: (100.0, 109.0, 1.09, 0.02),
        )
    rollback.assert_not_called()
    assert entry["active"]


def test_final_fusion_execution_fault_is_a_reportable_pipeline_failure(monkeypatch):
    from quark.experimental.torch.quant_perf.pipeline.fusion_policy import FusionEnvironmentError
    from quark.experimental.torch.quant_perf.pipeline.fusion_validation import FusionVerificationService

    monkeypatch.setattr(
        FusionVerificationService,
        "measure_final_stack",
        MagicMock(side_effect=FusionEnvironmentError("drifting controls")),
    )
    with pytest.raises(StageError, match="final fusion stack verification failed: drifting controls"):
        retention.CandidateRetentionService().measure_final_fusion_stack(MagicMock(), MagicMock(), "model")
