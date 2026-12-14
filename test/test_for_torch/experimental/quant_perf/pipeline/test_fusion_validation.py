#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from quark.experimental.torch.quant_perf.pipeline import fusion_validation
from quark.experimental.torch.quant_perf.pipeline.fusion_policy import FusionIntegrityError, FusionValidationFailure
from quark.experimental.torch.quant_perf.pipeline.retention import CandidateRetentionService
from quark.experimental.torch.quant_perf.session.spec import PerfResult


@pytest.fixture
def frozen_fusion(tmp_path, monkeypatch):
    for name in ("fusion-plan.json", "expected-counts.json", "unit.json"):
        (tmp_path / name).write_text("{}")
    (tmp_path / "handoff.json").write_text(json.dumps({"verifier": "fixture.py"}))
    (tmp_path / "fixture.py").write_text("# locally checked fixture\n")
    heads = {"/framework": "accepted-A-B", "/kernel": "kernel-A-B"}
    diffs = {"/kernel": b""}
    monkeypatch.setattr(
        fusion_validation,
        "_git",
        lambda repo, *args: diffs[str(repo)] if args[0] == "diff" else heads[str(repo)].encode(),
    )
    context = SimpleNamespace(
        root=tmp_path,
        repo="/framework",
        spec=SimpleNamespace(active_kernel_repo="/kernel", fusion_max_absolute_accuracy_drop=0.005),
        summary={"candidate_id": "shared-quantization"},
        revision=2,
        base="accepted-A-B",
        patch=b"frozen production implementation",
        paths=["vllm/projection.py"],
        current="candidate",
        assert_source=MagicMock(),
        protect=MagicMock(),
        current_recovery_binding=lambda: "model-runtime-workload",
    )
    return context, fusion_validation.FusionCandidate.freeze(context), heads, diffs


@pytest.mark.parametrize(
    "drift", ["patch", "fixture", "contract", "framework_head", "kernel_head", "dependency", "runtime", "tolerance"]
)
def test_frozen_candidate_rejects_source_evidence_or_policy_drift(frozen_fusion, drift):
    context, candidate, heads, diffs = frozen_fusion
    candidate.assert_binding(context)
    if drift == "patch":
        context.patch += b"unverified edit"
    elif drift in {"fixture", "contract"}:
        path = context.root / ("fixture.py" if drift == "fixture" else "expected-counts.json")
        path.write_text("unverified content")
    elif drift.endswith("head"):
        heads["/framework" if drift == "framework_head" else "/kernel"] = "different-stack"
    elif drift == "dependency":
        diffs["/kernel"] = b"unverified dependency edit"
    elif drift == "runtime":
        context.current_recovery_binding = lambda: "different-workload"
    else:
        context.spec.fusion_max_absolute_accuracy_drop = 0.01
    with pytest.raises(FusionIntegrityError):
        candidate.assert_binding(context)


class PerformanceReached(Exception):
    pass


def _verify_context(tmp_path, monkeypatch, score, mechanism_passed=True):
    (tmp_path / "quality").mkdir()
    (tmp_path / "expected-counts.json").write_text("{}")
    monkeypatch.setattr(fusion_validation, "write_progress", MagicMock())
    author = MagicMock(side_effect=AssertionError("verify must not author source"))
    return SimpleNamespace(
        root=tmp_path,
        spec=SimpleNamespace(
            session_dir=str(tmp_path),
            fusion_max_absolute_accuracy_drop=0.005,
            fusion_aa_max_absolute_difference=0.01,
            accuracy_gap=0.03,
            baseline_floor=0.5,
            gsm8k_num_samples=1319,
        ),
        a0=0.95,
        a1=0.94,
        ckpt=SimpleNamespace(state={"baseline_gsm8k": 0.95}),
        summary={},
        stage=MagicMock(),
        quality=MagicMock(return_value=(score, tmp_path / "score.json")),
        record=MagicMock(),
        profile=MagicMock(),
        compare_profiles=MagicMock(return_value={"expectations_passed": mechanism_passed, "count_contract": {}}),
        activate=MagicMock(side_effect=PerformanceReached),
        agent=author,
    )


@pytest.mark.parametrize("score,passes", [(0.946, True), (0.945, True), (0.944, False), (float("nan"), False)])
def test_shared_verify_uses_fusion_accuracy_drop_independently_of_aa(tmp_path, monkeypatch, score, passes):
    context = _verify_context(tmp_path, monkeypatch, score)
    candidate = SimpleNamespace(candidate_id="fusion", assert_binding=MagicMock())
    exception = PerformanceReached if passes else FusionValidationFailure
    with pytest.raises(exception):
        CandidateRetentionService().validate_and_retain_fusion_candidate(
            context,
            candidate,
            tmp_path,
            PerfResult([], 1.0),
            1.0,
            0.0,
        )
    paired = json.loads((tmp_path / "quality/paired.json").read_text())
    assert paired["passed"] is passes
    assert paired["maximum_absolute_drop"] == 0.005
    context.agent.assert_not_called()
    context.profile.assert_called_once_with("after")
    if not passes:
        context.activate.assert_not_called()


def test_dormant_mechanism_stops_before_full_quality(tmp_path, monkeypatch):
    context = _verify_context(tmp_path, monkeypatch, 0.95, mechanism_passed=False)
    candidate = SimpleNamespace(candidate_id="fusion", assert_binding=MagicMock())
    with pytest.raises(FusionValidationFailure, match="kernel-count contract"):
        CandidateRetentionService().validate_and_retain_fusion_candidate(
            context, candidate, tmp_path, PerfResult([], 1.0), 1.0, 0.0
        )
    context.quality.assert_not_called()
    context.activate.assert_not_called()
    assert not (tmp_path / "quality/paired.json").exists()


def _arms(a1, b1, b2, a2, stable=True, source=None):
    arms = []
    for arm, value in zip(("A1", "B1", "B2", "A2"), (a1, b1, b2, a2), strict=True):
        record = {
            "arm": arm,
            "measurement": {"median_tps": value, "samples_tps": [value] * 3, "relative_mad": 0.0, "stable": stable},
        }
        if source is not None:
            record.update(source(arm))
        arms.append(record)
    return arms


@pytest.mark.parametrize("second_comparable", [True, False])
def test_inconclusive_abba_gets_one_complete_replacement(tmp_path, monkeypatch, second_comparable):
    context = _verify_context(tmp_path, monkeypatch, 0.95)
    context.activate = MagicMock()
    service = CandidateRetentionService()
    disagreeing = fusion_validation.fusion_performance_decision(_arms(100, 101, 99, 100))
    agreeing = fusion_validation.fusion_performance_decision(_arms(100, 101, 102, 100))
    attempts = [
        {**disagreeing, "arms": [], "directory": "performance"},
        {**(agreeing if second_comparable else disagreeing), "arms": [], "directory": "replacement-1"},
    ]
    directories = []

    def measure(self, context, directory):
        directories.append(directory.relative_to(tmp_path).as_posix())
        return attempts[len(directories) - 1]

    monkeypatch.setattr(fusion_validation.FusionVerificationService, "measure_candidate_abba", measure)
    monkeypatch.setattr(
        fusion_validation.FusionVerificationService,
        "measure_cumulative_stack",
        MagicMock(side_effect=PerformanceReached),
    )
    candidate = SimpleNamespace(candidate_id="fusion", assert_binding=MagicMock())
    expected = PerformanceReached if second_comparable else fusion_validation.FusionEnvironmentError
    with pytest.raises(expected):
        service.validate_and_retain_fusion_candidate(context, candidate, tmp_path, PerfResult([], 1.0), 1.0, 0.0)
    assert directories == ["performance", "performance/replacement-1"]
    managed = json.loads((tmp_path / "performance-managed.json").read_text())
    assert managed["comparable"] is second_comparable
    assert [attempt["directory"] for attempt in managed["replaced_attempts"]] == ["performance"]


@pytest.mark.parametrize("change", [None, "stack_bytes", "inconclusive", "prefix"])
def test_final_stack_reuses_only_an_exact_comparable_cumulative_receipt(tmp_path, change):
    repo = tmp_path / "framework"
    final_files, prefix_files = {"vllm/model.py": b"fused"}, {"vllm/model.py": b"baseline"}

    def source(arm):
        content = prefix_files if arm.startswith("A") else final_files
        if change == "stack_bytes" and arm.startswith("B"):
            content = {"vllm/model.py": b"older candidate"}
        return {
            "source_sha256": {
                str(repo / name): fusion_validation.hashlib.sha256(data).hexdigest() for name, data in content.items()
            }
        }

    arms = (
        _arms(100, 101, 99, 100, source=source)
        if change == "inconclusive"
        else _arms(100, 102, 102, 100, source=source)
    )
    cumulative = {**fusion_validation.fusion_performance_decision(arms), "arms": arms, "baseline_commit": "B0"}
    candidate = tmp_path / "candidate-03"
    candidate.mkdir()
    (candidate / "promotion-context.json").write_text(json.dumps({"decision": {}, "cumulative": cumulative}))
    entries = [
        {"patch": str(tmp_path / "candidate-01/candidate.diff"), "repo_after_sha": "fusion-1"},
        {"patch": str(candidate / "candidate.diff"), "repo_after_sha": "fusion-3"},
    ]
    prefix = "other-prefix" if change == "prefix" else "B0"
    reused = fusion_validation.FusionVerificationService.reusable_stack_receipt(
        entries, repo, prefix, "fusion-3", final_files, prefix_files
    )
    if change is None:
        assert reused == {"arms": arms, "receipt": str(candidate / "promotion-context.json")}
    else:
        assert reused is None
