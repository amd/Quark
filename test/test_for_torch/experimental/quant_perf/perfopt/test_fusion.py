#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Core fusion policy, source protection and workload regression tests."""

import gzip
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_for_torch.experimental.quant_perf.testing import init_git_repo, run_git

from quark.experimental.torch.quant_perf.perfopt import fusion
from quark.experimental.torch.quant_perf.perfopt.fusion_validation import canonical_count_contract
from quark.experimental.torch.quant_perf.pipeline.fusion_policy import fusion_performance_decision
from quark.experimental.torch.quant_perf.runtime import fusion_binding
from quark.experimental.torch.quant_perf.workspace.git import save_selected_changes


@pytest.fixture
def repo(tmp_path):
    return init_git_repo(tmp_path / "framework", {"selected.py": "before\n", "unrelated.py": "before\n"})


@pytest.fixture
def stage(repo, tmp_path, monkeypatch):
    monkeypatch.setattr(
        fusion_binding,
        "RUNTIME_PROBE",
        "import json,sys; print(json.dumps(dict(python=sys.version,executable=sys.executable,packages={},roots=[])))",
    )
    monkeypatch.setattr(fusion, "configure_gpu_visibility", lambda *args: None)
    spec = SimpleNamespace(
        active_framework_repo=str(repo),
        active_kernel_repo="",
        framework="vllm",
        session_dir=str(tmp_path / "session"),
        eval_profile=None,
        runtime_env={},
        tp=1,
        gpu_id=0,
        vllm_engine_options={},
        inference_vllm_args=[],
    )
    return fusion.FusionStage(spec, SimpleNamespace(state={}), str(tmp_path / "model"))


def test_selected_save_preserves_unrelated_staged_bytes(repo):
    (repo / "selected.py").write_text("candidate\n")
    (repo / "unrelated.py").write_text("user staged change\n")
    run_git(repo, "add", "unrelated.py")
    saved = save_selected_changes(str(repo), ["selected.py"], "retained", automation_identity=True)
    assert saved.success and saved.committed and saved.index_synchronized
    assert run_git(repo, "diff", "HEAD^", "HEAD", "--name-only") == "selected.py"
    assert run_git(repo, "diff", "--cached", "--name-only") == "unrelated.py"
    assert run_git(repo, "show", ":unrelated.py") == "user staged change"


def test_failed_save_preserves_source_and_head(repo):
    (repo / "selected.py").write_text("candidate\n")
    hook = repo / ".git/hooks/pre-commit"
    hook.write_text("#!/bin/sh\nexit 1\n")
    hook.chmod(0o755)
    before = run_git(repo, "rev-parse", "HEAD")
    saved = save_selected_changes(str(repo), ["selected.py"], "retained", automation_identity=True)
    assert not saved.success and not saved.committed
    assert run_git(repo, "rev-parse", "HEAD") == before
    assert (repo / "selected.py").read_text() == "candidate\n"


@pytest.mark.parametrize("change", ["dirty", "committed", "new_head", "untracked"])
def test_dependency_drift_requires_baseline_requalification(stage, tmp_path, change):
    dependency = init_git_repo(tmp_path / "kernels", {"dispatch.py": "# baseline\n"})
    stage.spec.active_kernel_repo = str(dependency)
    stage.recovery_binding = stage.current_recovery_binding()
    stage.check_integrity()
    if change in {"dirty", "committed"}:
        (dependency / "dispatch.py").write_text("# changed\n")
    if change == "committed":
        run_git(dependency, "add", ".")
        run_git(dependency, "commit", "-m", "changed dependency")
    elif change == "new_head":
        run_git(dependency, "commit", "--allow-empty", "-m", "new dependency HEAD")
    elif change == "untracked":
        (dependency / "new_dispatch.py").write_text("# new execution path\n")
    with pytest.raises(fusion.FusionIntegrityError, match="requalification"):
        stage.check_integrity()


@pytest.mark.parametrize("separate_repository", [False, True])
def test_nested_dependency_binding_allows_authorized_framework_edits(repo, separate_repository):
    dependency = repo / "kernels"
    if separate_repository:
        init_git_repo(dependency, {"dispatch.py": "# baseline\n"})
    else:
        dependency.mkdir()
        (dependency / "dispatch.py").write_text("# baseline\n")
    binding = fusion_binding._dependency_sources({dependency}, {repo})
    (repo / "selected.py").write_text("# authorized framework candidate\n")
    assert fusion_binding._dependency_sources({dependency}, {repo}) == binding
    (dependency / "dispatch.py").write_text("# changed dependency\n")
    assert fusion_binding._dependency_sources({dependency}, {repo}) != binding


def test_pinned_evidence_rejects_modified_bytes(stage, tmp_path):
    evidence = tmp_path / "trace.json"
    evidence.write_text("original trace")
    stage.protected[str(evidence)] = hashlib.sha256(evidence.read_bytes()).hexdigest()
    stage.check_integrity()
    evidence.write_text("changed trace")
    with pytest.raises(fusion.FusionIntegrityError, match="parent-pinned evidence changed"):
        stage.check_integrity()


SKILL_DIR = fusion.FUSION_SKILL_DIR


def test_fusion_instructions_are_packaged_and_overridable(tmp_path, monkeypatch):
    monkeypatch.delenv(fusion.FUSION_SKILL_DIR_ENV, raising=False)
    assert fusion.discover_fusion_skill(SimpleNamespace(fusion_skill_dir="")) == SKILL_DIR
    for name in ("SKILL.md", "references/managed-handoff.md", "scripts/audit_run_state.py"):
        assert (SKILL_DIR / name).is_file()
    override = tmp_path / "override"
    override.mkdir()
    (override / "SKILL.md").write_text("override")
    monkeypatch.setenv(fusion.FUSION_SKILL_DIR_ENV, str(override))
    assert fusion.discover_fusion_skill(SimpleNamespace(fusion_skill_dir="")) == override.resolve()
    with pytest.raises(fusion.StageError, match="fusion skill directory is missing"):
        fusion.discover_fusion_skill(SimpleNamespace(fusion_skill_dir=str(tmp_path / "missing")))


def _write_profile(directory: Path, replay_kernels: list[str], eager_kernels: list[str]) -> None:
    """Two graph replays of ``replay_kernels`` plus eager kernels outside the replays."""
    events, timestamp = [], 0
    for correlation in (101, 202):
        events.append(
            {
                "cat": "cuda_runtime",
                "name": "hipGraphLaunch",
                "ph": "X",
                "ts": timestamp,
                "dur": 1,
                "args": {"correlation": correlation},
            }
        )
        for name in replay_kernels:
            timestamp += 10
            events.append(
                {
                    "cat": "kernel",
                    "name": name,
                    "ph": "X",
                    "ts": timestamp,
                    "dur": 5,
                    "args": {"correlation": correlation, "stream": 7},
                }
            )
    for index, name in enumerate(eager_kernels):
        timestamp += 10
        events.append(
            {
                "cat": "kernel",
                "name": name,
                "ph": "X",
                "ts": timestamp,
                "dur": 2,
                "args": {"correlation": 900 + index, "stream": 7},
            }
        )
    directory.mkdir(parents=True)
    with gzip.open(directory / "rank0.pt.trace.json.gz", "wt") as stream:
        json.dump({"traceEvents": events}, stream)
    (directory / "window.json").write_text(
        json.dumps({"ranks": {"0": {"path": "rank0.pt.trace.json.gz", "graph_launches": 2}}})
    )


@pytest.mark.parametrize(
    "after_replay,after_eager,passed",
    [
        # Matching graph window; one fewer eager copy outside the replays is capture noise.
        (["fused.kd", "gemm.kd"], ["copy.kd"], True),
        # A family first launched outside the window after the change stays a failure.
        (["fused.kd", "gemm.kd"], ["copy.kd", "copy.kd", "eager_fallback.kd"], False),
        # The window itself still must match the frozen counts exactly.
        (["norm.kd", "fused.kd", "gemm.kd"], ["copy.kd", "copy.kd"], False),
    ],
)
def test_count_contract_applies_to_graph_replay_kernels(stage, after_replay, after_eager, passed):
    stage.spec.runtime_python = ""
    stage.root.mkdir(parents=True)
    _write_profile(stage.root / "before", ["norm.kd", "quant.kd", "gemm.kd"], ["copy.kd", "copy.kd"])
    _write_profile(stage.root / "after", after_replay, after_eager)
    (stage.root / "expected-counts.json").write_text(
        json.dumps(
            {
                "transitions": [
                    {"family": "norm.kd", "before": 2, "after": 0},
                    {"family": "quant.kd", "before": 2, "after": 0},
                    {"family": "fused.kd", "before": 0, "after": 2},
                ],
                "unchanged_others": True,
            }
        )
    )
    comparison = stage.compare_profiles(SKILL_DIR)
    assert comparison["expectations_passed"] is passed
    window = comparison["outside_graph_window"]
    assert window["before"]["graph_kernel_events"] == 6
    assert window["before"]["outside_kernel_families"] == {"copy.kd": 2}
    assert window["new_families_after"] == (["eager_fallback.kd"] if "eager_fallback.kd" in after_eager else [])


def test_changed_function_lines_exclude_import_time_changes(repo):
    base = run_git(repo, "rev-parse", "HEAD")
    (repo / "selected.py").write_text(
        "import os\n"  # 1: import time
        "before = 1\n"  # 2: import time
        "def fused(x):\n"  # 3: def line runs at import
        "    y = x + 1\n"  # 4
        "    return y\n"  # 5
        "class Holder:\n"  # 6
        "    value = 2\n"  # 7: class body runs at import
        "    def method(self):\n"  # 8
        "        return self.value\n"  # 9
    )
    patch = fusion._git(repo, "diff", "--no-ext-diff", "--binary", base, "--")
    assert fusion._changed_function_lines(repo, patch, ["selected.py"]) == {"selected.py": [4, 5, 9]}


def test_engagement_families_follow_every_rank_contract():
    contract = {
        "ranks": {
            "0": {
                "transitions": [
                    {"family": "quant", "before": 2, "after": 0},
                    {"family": "fused", "before": 0, "after": 2},
                ]
            },
            "1": {
                "transitions": [
                    {"family": "norm", "before": 2, "after": 0},
                    {"family": "gemm", "before": 2, "after": 2},
                ]
            },
        }
    }
    assert fusion._engagement_families(contract) == {"increased": ["fused"], "decreased": ["norm", "quant"]}


@pytest.mark.parametrize("outcome", ["complete", "rejected", "exhausted"])
def test_incomplete_review_is_redelivered_before_a_repair_is_spent(monkeypatch, tmp_path, outcome):
    calls = []

    def review_once(spec, root, repo, phase, paths, instruction):
        calls.append((phase, instruction))
        if outcome == "rejected":
            raise fusion.ReviewRejected(phase, ["real defect"])
        if outcome == "exhausted" or len(calls) == 1:
            raise fusion.ReviewIncomplete("production_entry review must cite the actual baseline runtime log")

    monkeypatch.setattr(fusion, "_review_once", review_once)
    spec = SimpleNamespace(fusion_max_delivery_retries=2)
    if outcome == "complete":
        fusion._review(spec, tmp_path, tmp_path, "plan-review", [], "Review.")
        assert [phase for phase, _ in calls] == ["plan-review", "plan-review-redelivery-1"]
        assert "baseline runtime log" in calls[1][1]
    elif outcome == "rejected":
        with pytest.raises(fusion.ReviewRejected):
            fusion._review(spec, tmp_path, tmp_path, "plan-review", [], "Review.")
        assert len(calls) == 1
    else:
        with pytest.raises(fusion.ReviewIncomplete):
            fusion._review(spec, tmp_path, tmp_path, "plan-review", [], "Review.")
        assert len(calls) == 3


@pytest.mark.parametrize("measured_failure", [False, True])
def test_b0_nondeterminism_reopens_the_frozen_plan_only_before_a_candidate_verdict(
    stage, monkeypatch, measured_failure
):
    stage.ckpt = SimpleNamespace(state={}, save=lambda: None)
    stage.spec.fusion_max_repair_rounds = 5
    stage.root.mkdir(parents=True)
    stage.state = {"stages": {"baseline": {"status": "pass", "reason": "", "artifacts": []}}}
    plan = [stage.root / name for name in ("fusion-plan.json", "handoff.json")]
    for path in plan:
        path.write_text("{}")
    stage.protect(plan)
    stage.plan_reviewed, stage.harness_files = True, {"fixture.py": "qualified"}
    if measured_failure:
        stage.summary["revision_history"] = [{"revision": 0, "validation_outcome": "valid_fail"}]
    observed = []

    def run_revision(skill, perf, gain, gap):
        if not observed:
            stage.summary.update(
                status="awaiting_repair",
                repair_owner="plan",
                validation_outcome="invalid_execution",
                failure_kind="evidence",
            )
        else:
            stage.summary["status"] = "retained"
        observed.append((stage.plan_reviewed, dict(stage.harness_files), set(stage.protected)))
        return gain, gap

    monkeypatch.setattr(stage, "_run_revision", run_revision)
    monkeypatch.setattr(stage, "archive_revision", lambda: stage.root / "revisions/revision-0001")
    stage.run(Path("skill"), SimpleNamespace(), 1.0, 0.0)
    reopened = not measured_failure
    assert observed[1][0] is (not reopened)
    assert (observed[1][1] == {}) is reopened
    assert bool({str(path) for path in plan} & observed[1][2]) is (not reopened)


def test_verifier_request_preserves_cli_and_workload_defaults(stage, tmp_path):
    stage.spec.inference_vllm_args = ["--dtype=float16", '--compilation-config={"mode":0}']
    stage.spec.vllm_engine_options = {"dtype": "float16", "compilation_config": "serialized native config"}
    stage.workload = {
        "engine_args": {
            **stage.spec.vllm_engine_options,
            "max_model_len": 2304,
            "kv_cache_dtype": "fp8",
            "worker_extension_cls": "profile-only extension",
        }
    }
    request = stage.verifier_request({"verifier": "verify.py", "cases": []}, tmp_path)
    assert request["engine_request"] == {
        "args": stage.spec.inference_vllm_args,
        "defaults": {"max_model_len": 2304, "kv_cache_dtype": "fp8"},
        "overrides": {},
    }


@pytest.mark.parametrize(
    "multiplier,fault,passed",
    [(1.0, None, True), (0.9995, None, False), (1.1, "unstable", False), (1.1, "drift", False)],
)
def test_fusion_performance_requires_stable_nonregressing_abba(multiplier, fault, passed):
    records = []
    for arm in ("A1", "B1", "B2", "A2"):
        value = 100 * (multiplier if arm.startswith("B") else 1)
        if fault == "drift" and arm == "A2":
            value *= 1.03
        records.append(
            {
                "arm": arm,
                "measurement": {
                    "median_tps": value,
                    "samples_tps": [value] * 3,
                    "relative_mad": 0,
                    "stable": not (fault == "unstable" and arm == "B1"),
                },
            }
        )
    assert fusion_performance_decision(records)["passed"] is passed


def test_count_contract_strips_annotations_and_requires_a_reduction():
    transition = {"family": "quant", "before": 2, "after": 1, "delta": -1}
    contract = {"transitions": [transition], "unchanged_others": True, "window": "decode"}
    assert canonical_count_contract(contract) == {
        "transitions": [{"family": "quant", "before": 2, "after": 1}],
        "unchanged_others": True,
    }
    transition.update(after=2, delta=0)
    with pytest.raises(RuntimeError, match="exact target reduction"):
        canonical_count_contract(contract)


def test_runtime_skill_snapshot_keeps_helpers_and_excludes_maintenance(tmp_path):
    skill, destination = tmp_path / "skill", tmp_path / "snapshot"
    kept = ["SKILL.md", "scripts/analyze.py", "references/contracts/state.json", "helpers/agents/worker.py"]
    excluded = [
        "tests/test_trace.py",
        "evals/evals.json",
        "agents/openai.yaml",
        "skill-card.md",
        "scripts/__pycache__/old.pyc",
    ]
    for name in kept + excluded:
        source = skill / name
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text(name)
    fusion._copy_runtime_skill(skill, destination)
    assert sorted(str(path.relative_to(destination)) for path in destination.rglob("*") if path.is_file()) == sorted(
        kept
    )
    assert all((destination / name).read_text() == name for name in kept)
