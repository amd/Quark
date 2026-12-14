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

from ..testing import init_git_repo, make_spec, run_git


@pytest.mark.parametrize(
    ("role", "source_kind", "requires_rebuild", "build_entry", "reason"),
    [
        ("kernel", "explicit_git", True, None, "build_project_missing"),
        ("framework", "editable_git", True, None, "build_project_missing"),
        ("kernel", "installed_overlay", True, "setup.py", "source_repo_required"),
        ("kernel", "explicit_git", True, "directories", "build_project_missing"),
        ("kernel", "explicit_git", True, "setup.py", "accuracy_regression"),
        ("kernel", "explicit_git", True, "pyproject.toml", "accuracy_regression"),
        ("kernel", "explicit_git", False, None, "accuracy_regression"),
        ("kernel", "explicit_git", True, None, "repo_missing"),
    ],
)
def test_kernel_retention_preflight_and_rollback(
    tmp_path, monkeypatch, role, source_kind, requires_rebuild, build_entry, reason
):
    from quark.experimental.torch.quant_perf.evaluation.throughput import ThroughputMeasurement

    source_path = "kernel.cpp" if requires_rebuild else "kernel.py"
    files = {source_path: "baseline\n"}
    if build_entry and build_entry != "directories":
        files[build_entry] = ""
    repo = init_git_repo(tmp_path / "source", files)
    if build_entry == "directories":
        for name in ("setup.py", "pyproject.toml"):
            (repo / name).mkdir()
    source = repo / source_path
    source.write_text("candidate\n")
    patch = tmp_path / "candidate.diff"
    patch.write_text(run_git(repo, "diff") + "\n")
    run_git(repo, "checkout", "--", source_path)
    spec = make_spec(tmp_path, **{f"{role}_repo": str(repo)})
    setattr(spec.runtime, f"{role}_worktree", str(repo))
    setattr(spec.runtime, f"{role}_source_kind", source_kind)
    perf = PerfResult(patches=[str(patch)], patch_srcs=[str(source)], patch_repos=[str(repo)], gain=1.2)
    if reason == "repo_missing":
        perf.patch_repos = [""]
        monkeypatch.chdir(tmp_path)
    ckpt = SimpleNamespace(
        state={
            "baseline_gsm8k": 0.8,
            "geak_patches": [
                {
                    "best_patch": str(patch),
                    "status": "candidate",
                    "patch_changed_files": [source_path],
                    "patch_requires_rebuild": requires_rebuild,
                }
            ],
        },
        save=MagicMock(),
        record_phase_event=MagicMock(),
    )
    service = retention.CandidateRetentionService()
    rebuilt_sources = []

    def rebuild(target):
        assert target == str(repo)
        rebuilt_sources.append(source.read_text())
        return True, "rebuilt"

    def accuracy(*args):
        assert source.read_text() == "candidate\n"
        return "passed", 0.5, ""

    apply_patch = MagicMock(wraps=retention.apply_prepared_kernel_patch)
    measure = MagicMock(return_value=ThroughputMeasurement.from_dict({"median_tps": 100.0}))
    evaluate = MagicMock(side_effect=accuracy)
    monkeypatch.setattr(retention, "apply_prepared_kernel_patch", apply_patch)
    monkeypatch.setattr(retention, "rebuild_framework", rebuild)
    monkeypatch.setattr(service, "_measure_quantized_checkpoint", measure)
    monkeypatch.setattr(service, "_evaluate_quantized_checkpoint_accuracy", evaluate)
    result = service._validate_kernel_patch_candidates(
        perf,
        spec,
        quant_ckpt_dir="checkpoint",
        gate=SimpleNamespace(_source_cache=0.8),
        ckpt=ckpt,
        initial_gain=1.2,
        initial_gap=0.01,
    )

    assert result == ([], [], 1.2, 0.01) and perf.patch_repos == []
    assert source.read_text() == "baseline\n" and run_git(repo, "status", "--porcelain") == ""
    trial = ckpt.state["retain_trials"][-1]
    expected_reason = (
        "build_project_missing: editable rebuild requires setup.py or pyproject.toml"
        if reason == "build_project_missing"
        else reason
    )
    assert trial["reason"] == expected_reason and not trial["active"]
    expected_decision = {"repo_missing": "SKIP", "accuracy_regression": "DROP_CONFIRMED"}.get(reason, "DROP")
    assert trial["decision"] == expected_decision
    assert ckpt.state["geak_patches"][0]["status"] == "rejected"
    validated = reason == "accuracy_regression"
    assert apply_patch.call_count == evaluate.call_count == int(validated)
    assert measure.call_count == int(validated or reason == "repo_missing")
    assert rebuilt_sources == (["candidate\n", "baseline\n"] if validated and requires_rebuild else [])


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
