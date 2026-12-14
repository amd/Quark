#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Formal fusion verification and retention of immutable, locally checked candidates.

Source authoring and fixture repairs stay in PerfOpt. This module only executes
frozen candidates, measures real quality/mechanism/performance, and saves the
exact verified bytes. No authoring agent is available during verification.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from quark.experimental.torch.quant_perf.pipeline.fusion_policy import (
    FUSION_POLICY,
    INCONCLUSIVE_ABBA_REPLACEMENTS,
    FusionEnvironmentError,
    FusionEvidenceError,
    FusionIntegrityError,
    FusionValidationFailure,
    fusion_performance_decision,
)
from quark.experimental.torch.quant_perf.session.persistence import write_json_atomic
from quark.experimental.torch.quant_perf.session.progress import write_progress
from quark.experimental.torch.quant_perf.session.spec import PerfResult


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _git(repo: Path, *arguments: str) -> bytes:
    from quark.experimental.torch.quant_perf.perfopt.fusion import _git as source_git

    return source_git(repo, *arguments)


def _run_command(*arguments: Any, **options: Any) -> Any:
    from quark.experimental.torch.quant_perf.perfopt.fusion import _run_command as command

    return command(*arguments, **options)


@dataclass(frozen=True)
class FusionCandidate:
    """Bind a ready candidate to its exact accepted source stack and local evidence."""

    candidate_id: str
    revision: int
    baseline_commit: str
    patch_sha256: str
    changed_files: tuple[str, ...]
    evidence_hashes: tuple[tuple[str, str], ...]
    repository_heads: tuple[tuple[str, str], ...]
    dependency_diffs: tuple[tuple[str, str], ...]
    runtime_binding: str
    maximum_absolute_accuracy_drop: float
    policy_version: int = 4
    optimization_kind: str = "kernel_fusion"

    @classmethod
    def freeze(cls, context: Any) -> FusionCandidate:
        context.assert_source(True)
        evidence = []
        for name in ("fusion-plan.json", "handoff.json", "expected-counts.json", "unit.json"):
            path = context.root / name
            evidence.append((name, hashlib.sha256(path.read_bytes()).hexdigest()))
        handoff = _read(context.root / "handoff.json")
        fixture = context.root / handoff["verifier"]
        evidence.append((handoff["verifier"], hashlib.sha256(fixture.read_bytes()).hexdigest()))
        repositories = {str(context.repo), context.spec.active_kernel_repo} - {"", None}
        candidate = cls(
            candidate_id=context.summary["candidate_id"],
            revision=context.revision,
            baseline_commit=context.base,
            patch_sha256=hashlib.sha256(context.patch).hexdigest(),
            changed_files=tuple(context.paths),
            evidence_hashes=tuple(evidence),
            repository_heads=tuple(
                sorted((repo, _git(Path(repo), "rev-parse", "HEAD").decode().strip()) for repo in repositories)
            ),
            dependency_diffs=tuple(
                sorted(
                    (repo, hashlib.sha256(_git(Path(repo), "diff", "--binary", "HEAD", "--")).hexdigest())
                    for repo in repositories
                    if repo != str(context.repo)
                )
            ),
            runtime_binding=context.current_recovery_binding(),
            maximum_absolute_accuracy_drop=float(getattr(context.spec, "fusion_max_absolute_accuracy_drop", 0.005)),
        )
        write_json_atomic(context.root / "verification-candidate.json", asdict(candidate))
        context.protect([context.root / "verification-candidate.json"])
        return candidate

    def assert_binding(self, context: Any) -> None:
        context.assert_source(context.current == "candidate")
        if (
            self.candidate_id != context.summary["candidate_id"]
            or self.revision != context.revision
            or self.changed_files != tuple(context.paths)
        ):
            raise FusionIntegrityError("frozen fusion candidate identity changed")
        if self.runtime_binding != context.current_recovery_binding():
            raise FusionIntegrityError("frozen fusion checkpoint, runtime or workload changed")
        if self.baseline_commit != context.base or self.patch_sha256 != hashlib.sha256(context.patch).hexdigest():
            raise FusionIntegrityError("frozen fusion candidate source binding changed")
        if self.maximum_absolute_accuracy_drop != float(
            getattr(context.spec, "fusion_max_absolute_accuracy_drop", 0.005)
        ):
            raise FusionIntegrityError("frozen fusion acceptance tolerance changed")
        for repo, head in self.repository_heads:
            if _git(Path(repo), "rev-parse", "HEAD").decode().strip() != head:
                raise FusionIntegrityError("accepted optimization stack changed before fusion verification")
        for repo, digest in self.dependency_diffs:
            if hashlib.sha256(_git(Path(repo), "diff", "--binary", "HEAD", "--")).hexdigest() != digest:
                raise FusionIntegrityError("accepted dependency source changed before fusion verification")
        for name, digest in self.evidence_hashes:
            if hashlib.sha256((context.root / name).read_bytes()).hexdigest() != digest:
                raise FusionIntegrityError("frozen fusion verification evidence changed: " + name)


class FusionVerificationService:
    """Execute formal gates and retain only the exact locally checked candidate."""

    def measure_final_stack(self, spec: Any, ckpt: Any, model: str) -> tuple[float, float, float, float]:
        """Recheck the complete fusion suffix against its fixed, freshly measured prefix.

        Overall gain uses measured final throughput and the session's original
        throughput reference. Fusion retention uses a fresh prefix/stack ABBA,
        rather than comparing to a historical gain from a different time.
        """
        from quark.experimental.torch.quant_perf.runtime.backends import validation_runtime_env_for_spec
        from quark.experimental.torch.quant_perf.runtime.inference import get_backend

        entries = [
            entry
            for entry in ckpt.state.get("retention_stack", [])
            if entry.get("active") and entry.get("optimization_kind") == "kernel_fusion"
        ]
        repo = Path(entries[0]["repo"])
        prefix = entries[0]["repo_before_sha"]
        head = _git(repo, "rev-parse", "HEAD").decode().strip()
        if head != entries[-1]["repo_after_sha"]:
            raise FusionIntegrityError("final fusion HEAD differs from the last verified commit")
        paths = sorted({name for entry in entries for name in entry["changed_files"]})
        if any(Path(entry["repo"]) != repo for entry in entries):
            raise FusionIntegrityError("final fusion suffix spans multiple framework repositories")
        if _git(repo, "diff", "--binary", "HEAD", "--") or _git(repo, "diff", "--cached", "--binary", "--"):
            raise FusionIntegrityError("final fusion worktree is not the saved, verified source")
        if not set(_git(repo, "diff", "--name-only", prefix, head, "--").decode().splitlines()).issubset(paths):
            raise FusionIntegrityError("final fusion source stack differs from the accepted suffix")
        baseline_tps = float(ckpt.state.get("baseline_tps") or 0.0)
        if not math.isfinite(baseline_tps) or baseline_tps <= 0:
            raise FusionEvidenceError("final fusion verification needs the original session throughput reference")
        final_files = {name: (repo / name).read_bytes() for name in paths}
        prefix_files = {name: _git(repo, "show", prefix + ":" + name) for name in paths}
        expected_diff = b""
        arms: list[dict[str, Any]] = []
        attempts: list[dict[str, Any]] = []
        directory = (
            Path(spec.session_dir)
            / "verify"
            / f"fusion-final-{len(ckpt.state.get('performance_measurements', [])) + 1}"
        )
        directory = directory.with_name(directory.name + "-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ"))
        directory.mkdir(parents=True)
        ckpt.state.pop("final_fusion_gate", None)
        reused = self.reusable_stack_receipt(entries, repo, prefix, head, final_files, prefix_files)

        def assert_source() -> None:
            if (
                _git(repo, "rev-parse", "HEAD").decode().strip() != head
                or _git(repo, "diff", "--binary", "HEAD", "--") != expected_diff
                or _git(repo, "diff", "--cached", "--binary", "--")
            ):
                raise FusionIntegrityError("final fusion ABBA encountered unknown source drift")

        try:
            for replacement in range(INCONCLUSIVE_ABBA_REPLACEMENTS + 1):
                if reused is not None:
                    arms = reused["arms"]
                    break
                arms = []
                attempt_directory = directory / f"replacement-{replacement}" if replacement else directory
                for arm in FUSION_POLICY["performance_order"]:
                    assert_source()
                    candidate = arm.startswith("B")
                    for name, content in (final_files if candidate else prefix_files).items():
                        (repo / name).write_bytes(content)
                    expected_diff = b"" if candidate else _git(repo, "diff", "--binary", head, prefix, "--")
                    assert_source()
                    sources = {
                        str(repo / name): hashlib.sha256((repo / name).read_bytes()).hexdigest()
                        for name in ["vllm/__init__.py", *paths]
                    }
                    write_progress(
                        spec.session_dir,
                        stage="perfopt",
                        stage_detail="verify final fusion stack: "
                        + (f"replacement {replacement} " if replacement else "")
                        + arm,
                    )
                    (attempt_directory / arm).mkdir(parents=True)
                    measurement = get_backend(spec.framework).measure(
                        spec,
                        model,
                        artifacts_dir=str(attempt_directory / arm),
                        source_expected=sources,
                        runtime_env=validation_runtime_env_for_spec(spec),
                    )
                    assert_source()
                    record = {"arm": arm, "measurement": measurement.to_dict(), "source_sha256": sources}
                    write_json_atomic(attempt_directory / arm / "measurement.json", record)
                    arms.append(record)
                    if not measurement.stable:
                        break
                attempt = fusion_performance_decision(arms)
                if attempt["comparable"] or replacement == INCONCLUSIVE_ABBA_REPLACEMENTS:
                    break
                attempts.append({**attempt, "arms": arms, "directory": str(attempt_directory)})
        finally:
            # Unknown source changes are preserved for diagnosis.
            assert_source()
            for name, content in final_files.items():
                (repo / name).write_bytes(content)
            expected_diff = b""
            assert_source()
            decision = {
                **fusion_performance_decision(arms),
                "arms": arms,
                "prefix_commit": prefix,
                "final_commit": head,
                "patches": [entry["patch"] for entry in entries],
                "replaced_attempts": attempts,
                "reused_receipt": reused["receipt"] if reused is not None else None,
            }
            write_json_atomic(directory / "decision.json", decision)
        ckpt.state["final_fusion_gate"] = decision
        ckpt.save()
        if not decision["comparable"]:
            raise FusionEnvironmentError(
                "final fusion stack ABBA is inconclusive after its bounded replacement; retained source is preserved"
            )
        final_tps = math.sqrt(arms[1]["measurement"]["median_tps"] * arms[2]["measurement"]["median_tps"])
        gain = final_tps / baseline_tps
        ckpt.state.setdefault("performance_measurements", []).append(
            {
                "ts": datetime.now(UTC).isoformat(),
                "role": "final_abba",
                "mode": "reused_stack_abba" if reused is not None else "fusion_prefix_abba",
                "baseline_tps": baseline_tps,
                "final_tps": final_tps,
                "gain": gain,
                "fusion_multiplier": decision["multiplier"],
                "aggregate_gain_is_product": False,
                "artifacts_dir": str(directory),
                "isl": spec.isl,
                "osl": spec.osl,
                "concurrency": spec.bench_concurrency,
            }
        )
        ckpt.save()
        return baseline_tps, final_tps, gain, 0.0

    @staticmethod
    def reusable_stack_receipt(
        entries: list[dict[str, Any]],
        repo: Path,
        prefix: str,
        head: str,
        final_files: dict[str, bytes],
        prefix_files: dict[str, bytes],
    ) -> dict[str, Any] | None:
        """Return the last retained candidate's ABBA when it already measured exactly prefix -> head.

        The cumulative gate (or, with a single retained fusion, that candidate's
        own ABBA) is a fresh-process comparison of these exact bytes against this
        prefix in the same session. Repeating it adds sampling, not evidence.
        """
        last = entries[-1]
        promotion_path = Path(last["patch"]).parent / "promotion-context.json"
        if last.get("repo_after_sha") != head or not promotion_path.is_file():
            return None
        promotion = _read(promotion_path)
        cumulative, incremental = promotion.get("cumulative"), promotion.get("decision")

        def digests(files: dict[str, bytes]) -> dict[str, str]:
            return {name: hashlib.sha256(content).hexdigest() for name, content in files.items()}

        if cumulative and cumulative.get("baseline_commit") == prefix:
            receipt = cumulative
            expected = {"A": digests(prefix_files), "B": digests(final_files)}

            def measured_exact_bytes(arm: dict[str, Any]) -> bool:
                recorded = {
                    Path(path).relative_to(repo).as_posix(): digest
                    for path, digest in arm.get("source_sha256", {}).items()
                    if Path(path).is_relative_to(repo)
                }
                return all(recorded.get(name) == digest for name, digest in expected[arm["arm"][0]].items())

        elif len(entries) == 1 and incremental and last.get("repo_before_sha") == prefix:
            receipt = incremental
            stack_diff = hashlib.sha256(_git(repo, "diff", "--no-ext-diff", "--binary", prefix, head, "--")).hexdigest()
            expected_diff = {"A": hashlib.sha256(b"").hexdigest(), "B": stack_diff}

            def measured_exact_bytes(arm: dict[str, Any]) -> bool:
                return arm.get("source_diff_sha256") == expected_diff[arm["arm"][0]]

        else:
            return None
        arms = list(receipt.get("arms") or [])
        if (
            receipt.get("comparable") is not True
            or receipt.get("passed") is not True
            or fusion_performance_decision(arms)["comparable"] is not True
            or not all(measured_exact_bytes(arm) for arm in arms)
        ):
            return None
        return {"arms": arms, "receipt": str(promotion_path)}

    def qualify_reference(self, context: Any) -> tuple[Any, ...]:
        """Qualify reusable full A/A and source-bound discovery traces before authoring."""
        if context.trace is not None and context.state["stages"]["baseline"]["status"] == "pass":
            assert (
                context.a0 is not None
                and context.a1 is not None
                and context.a0_path is not None
                and context.a1_path is not None
            )
            a0, a1, a0_path, a1_path = context.a0, context.a1, context.a0_path, context.a1_path
            trace = context.trace
        elif context.shared is None:
            context.record("baseline", "fresh full A/A qualification")
            context.stage("baseline", "running", "full accuracy A/A and baseline profile")
            a0, a0_path = context.quality("A0")
            a1, a1_path = context.quality("A1")
            context.a0, context.a1, context.a0_path, context.a1_path = a0, a1, a0_path, a1_path
            if (
                min(a0, a1) < context.spec.baseline_floor
                or abs(a0 - a1) > context.spec.fusion_aa_max_absolute_difference
            ):
                raise RuntimeError("baseline quality floor or declared A/A tolerance failed")
            trace = context.profile("before")
        else:
            context.record("baseline", "campaign A/A and current stack profile")
            context.stage("baseline", "running", "reuse campaign A/A; bind current stack profile")
            a0, a1 = float(context.shared["a0"]), float(context.shared["a1"])
            a0_path, a1_path = Path(context.shared["a0_path"]), Path(context.shared["a1_path"])
            context.a0, context.a1, context.a0_path, context.a1_path = a0, a1, a0_path, a1_path
            trace = context.adopt_before(Path(context.shared["before_dir"]))
        context.trace = trace
        runtime_evidence = [
            context.root / "before/stdout.log",
            context.root / "before/managed-source-and-workload.json",
        ]
        for path in runtime_evidence:
            if not path.is_file() or path.is_symlink():
                raise FusionEvidenceError("baseline runtime evidence is missing or not a regular file: " + str(path))
        context.check_integrity()
        context.protect(
            [
                trace,
                a0_path,
                a1_path,
                context.root / "before/trace-analysis.json",
                context.root / "before/window.json",
                *runtime_evidence,
                *context.profile_files("before"),
            ]
        )
        context.stage(
            "baseline",
            "pass",
            "qualified full A/A and representative decode profile"
            if context.shared is None
            else "campaign A/A and the current stack's matched decode profile",
            [context.root / "before/window.json"]
            if context.shared
            else [a0_path, a1_path, context.root / "before/window.json"],
        )
        return a0, a1, a0_path, a1_path, trace

    def measure_candidate_abba(self, context: Any, directory: Path) -> dict[str, Any]:
        """Run one complete fresh-process A1/B1/B2/A2 comparison of B0 and the candidate."""
        arms: list[dict[str, Any]] = []
        for arm in FUSION_POLICY["performance_order"]:
            context.activate(arm.startswith("B"))
            context.record("performance", arm if directory.name == "performance" else f"{directory.name} {arm}")
            arm_directory = directory / arm
            measurement = context.native(
                lambda arm_directory=arm_directory: context.backend().measure(
                    context.spec,
                    context.model,
                    artifacts_dir=str(arm_directory),
                    source_expected=context.expected_sources(),
                )
            )
            context.validate_native_workload(arm_directory)
            context.assert_source(arm.startswith("B"))
            record = {
                "arm": arm,
                "measurement": measurement.to_dict(),
                "source_diff_sha256": hashlib.sha256(context.patch if arm.startswith("B") else b"").hexdigest(),
            }
            write_json_atomic(arm_directory / "measurement.json", record)
            arms.append(record)
            if not measurement.stable:
                # An unstable arm cannot form a comparable ABBA; stop this attempt.
                break
        return {**fusion_performance_decision(arms), "arms": arms, "directory": str(directory)}

    def measure_cumulative_stack(
        self, context: Any, replacement: int = 0, replaced_attempts: list[dict[str, Any]] | None = None
    ) -> dict[str, Any] | None:
        """Compare the complete candidate stack against the fixed pre-fusion prefix."""
        active = [entry for entry in context.ckpt.state.get("fusion_patches", []) if entry.get("active")]
        if context.campaign is None or not active:
            return None
        context.activate(True)
        paths = list(dict.fromkeys([*context.paths, *(path for entry in active for path in entry["changed_files"])]))
        baseline = context.campaign.summary["baseline_commit"]
        candidate_files = {name: (context.repo / name).read_bytes() for name in paths}
        baseline_files = {name: _git(context.repo, "show", baseline + ":" + name) for name in paths}
        expected_diff = context.patch
        arms: list[dict[str, Any]] = []
        result: dict[str, Any] = {}

        def check_source() -> None:
            context.check_integrity()
            if _git(context.repo, "rev-parse", "HEAD").decode().strip() != context.base:
                raise FusionIntegrityError("cumulative ABBA HEAD changed")
            if _git(context.repo, "diff", "--no-ext-diff", "--binary", "HEAD", "--") != expected_diff:
                raise FusionIntegrityError("cumulative ABBA source drift preserved")
            if _git(context.repo, "diff", "--cached", "--binary", "--"):
                raise FusionIntegrityError("cumulative ABBA staged source drift preserved")

        try:
            for arm in FUSION_POLICY["performance_order"]:
                check_source()
                candidate = arm.startswith("B")
                for name, content in (candidate_files if candidate else baseline_files).items():
                    (context.repo / name).write_bytes(content)
                context.current = "candidate" if candidate else "campaign_baseline"
                expected_diff = (
                    context.patch
                    if candidate
                    else _git(context.repo, "diff", "--no-ext-diff", "--binary", context.base, baseline, "--")
                )
                check_source()
                context.record("performance", "cumulative stack " + arm)
                directory = context.root / "stack-performance"
                if replacement:
                    directory = directory / f"replacement-{replacement}"
                directory = directory / arm
                expected = {
                    str(context.repo / name): hashlib.sha256((context.repo / name).read_bytes()).hexdigest()
                    for name in ["vllm/__init__.py", *paths]
                }
                measurement = context.native(
                    lambda directory=directory, expected=expected: context.backend().measure(
                        context.spec, context.model, artifacts_dir=str(directory), source_expected=expected
                    )
                )
                context.validate_native_workload(directory)
                check_source()
                arms.append({"arm": arm, "source_sha256": expected, "measurement": measurement.to_dict()})
                if not measurement.stable:
                    break
            result = fusion_performance_decision(arms)
        finally:
            # Restore only our known bytes; unknown changes remain for diagnosis.
            check_source()
            for name, content in candidate_files.items():
                (context.repo / name).write_bytes(content)
            context.current = "candidate"
            context.assert_source(True)
            result.update(
                arms=arms,
                baseline_commit=baseline,
                candidate_diff_sha256=hashlib.sha256(context.patch).hexdigest(),
                role="required cumulative non-regression gate",
                replaced_attempts=list(replaced_attempts or []),
            )
            write_json_atomic(context.root / "stack-performance.json", result)
        return result

    def validate_and_retain(
        self,
        context: Any,
        candidate: FusionCandidate,
        skill_root: Path,
        perf: PerfResult,
        initial_gain: float,
        initial_gap: float,
    ) -> tuple[float, float]:
        candidate.assert_binding(context)
        write_progress(
            context.spec.session_dir,
            stage="perfopt",
            stage_detail="verify fusion candidate",
            verification={
                "status": "running",
                "optimization_kind": "kernel_fusion",
                "candidate_id": candidate.candidate_id,
            },
        )
        a0, a1 = context.a0, context.a1
        counts = _read(context.root / "expected-counts.json")
        reference = context.ckpt.state.get("baseline_gsm8k")
        if reference is None or not math.isfinite(float(reference)) or float(reference) <= 0:
            raise RuntimeError("fusion requires the frozen session accuracy reference")
        # The matched profile is cheaper than full quality and proves that the
        # production path engaged; a dormant candidate stops before evaluation.
        context.stage("mechanism", "running", "matched before/after target counts")
        context.record("mechanism", "matched decode graph profiles")
        context.profile("after")
        comparison = context.compare_profiles(skill_root)
        context.summary["mechanism"] = {
            "passed": comparison.get("expectations_passed") is True,
            "expected_counts": counts,
            "comparison": str(context.root / "trace-comparison.json"),
            "count_contract": comparison.get("count_contract"),
        }
        if not context.summary["mechanism"]["passed"]:
            contract_result = comparison.get("count_contract") or {}
            transitions = contract_result.get("transitions") or {}
            declared_transitions_passed = bool(transitions) and all(
                check.get("passed") is True for check in transitions.values()
            )
            unexpected_families = [
                name
                for name, passed in (contract_result.get("unchanged_other_families") or {}).items()
                if passed is not True
            ]
            reason = "frozen kernel-count contract failed"
            if declared_transitions_passed and unexpected_families:
                reason = (
                    "declared kernel transitions passed, but frozen unchanged_others check failed for "
                    f"{len(unexpected_families)} families"
                )
            ranked = comparison.get("ranks") or {"0": comparison}
            new_outside = sorted(
                {
                    family
                    for row in ranked.values()
                    for family in (row.get("outside_graph_window") or {}).get("new_families_after", [])
                }
            )
            if new_outside:
                reason += "; kernel families newly launched outside the graph window: " + ", ".join(new_outside)
            raise FusionValidationFailure(reason + "; see trace-comparison.json")
        context.stage(
            "mechanism",
            "pass",
            "declared kernel-count contract passed with matched graph windows",
            [context.root / "trace-comparison.json"],
        )
        candidate.assert_binding(context)
        context.stage("quality", "running", "full paired candidate quality")
        b, b_path = context.quality("B")
        gap = (a0 - b) / max(a0, 1e-9)
        # Freeze candidate accuracy tolerance separately from A/A repeatability.
        tolerance = float(getattr(context.spec, "fusion_max_absolute_accuracy_drop", 0.005))
        final_gap = (float(reference) - b) / float(reference)
        quality_passed = (
            (a0 - b <= tolerance or math.isclose(a0 - b, tolerance, rel_tol=0, abs_tol=1e-12))
            and final_gap <= context.spec.accuracy_gap
            and b >= context.spec.baseline_floor
        )
        quality = context.root / "quality/paired.json"
        write_json_atomic(
            quality,
            {
                "baseline": a0,
                "baseline_repeat": a1,
                "candidate": b,
                "absolute_drop": a0 - b,
                "maximum_absolute_drop": tolerance,
                "relative_gap": gap,
                "passed": quality_passed,
                "session_reference": reference,
                "session_relative_gap": final_gap,
                "session_maximum_relative_gap": context.spec.accuracy_gap,
                "samples": context.spec.gsm8k_num_samples,
            },
        )
        context.summary["accuracy"] = _read(quality)
        if not quality_passed:
            raise FusionValidationFailure(
                "candidate full quality exceeded the fusion accuracy tolerance or session accuracy gate"
            )
        context.stage(
            "quality",
            "pass",
            "full paired accuracy drop is within the declared fusion tolerance",
            [quality, b_path],
            acceptance_mode="real",
        )
        candidate.assert_binding(context)
        context.stage("performance", "running", "fixed fresh-process ABBA, no profile")
        replaced: list[dict[str, Any]] = []
        for replacement in range(INCONCLUSIVE_ABBA_REPLACEMENTS + 1):
            directory = context.root / "performance"
            if replacement:
                directory = directory / f"replacement-{replacement}"
            decision = self.measure_candidate_abba(context, directory)
            if decision["comparable"] or replacement == INCONCLUSIVE_ABBA_REPLACEMENTS:
                break
            replaced.append(decision)
        decision = {**decision, "replaced_attempts": replaced}
        write_json_atomic(context.root / "performance-managed.json", decision)
        context.summary["performance"] = decision
        if not decision["comparable"]:
            raise FusionEnvironmentError(
                "formal ABBA is inconclusive after its bounded replacement: unstable arms, controls drift or "
                "paired directions disagree"
            )
        if not decision["passed"]:
            raise FusionValidationFailure("fusion E2E measured below baseline")
        cumulative = None
        replaced_cumulative: list[dict[str, Any]] = []
        for replacement in range(INCONCLUSIVE_ABBA_REPLACEMENTS + 1):
            cumulative = self.measure_cumulative_stack(context, replacement, replaced_cumulative)
            if cumulative is None or cumulative["comparable"] or replacement == INCONCLUSIVE_ABBA_REPLACEMENTS:
                break
            replaced_cumulative.append(cumulative)
        performance_artifacts = [context.root / "performance-managed.json"]
        if cumulative is not None:
            context.summary["stack_performance"] = cumulative
            performance_artifacts.append(context.root / "stack-performance.json")
            if not cumulative["comparable"]:
                raise FusionEnvironmentError(
                    "cumulative fusion ABBA is inconclusive after its bounded replacement; preserve this attempt"
                )
            if not cumulative["passed"]:
                raise FusionValidationFailure("combined fusion stack E2E measured below campaign baseline")
        context.stage(
            "performance",
            "pass",
            decision["interpretation"],
            performance_artifacts,
            scope="target",
        )
        _run_command(
            context.root,
            "pre-retention-artifact-audit",
            [
                context.spec.runtime_python or sys.executable,
                str(skill_root / "scripts/audit_run_state.py"),
                str(context.root / "run-state.json"),
                "--final",
                "--output-json",
                str(context.root / "pre-retention-artifact-audit.json"),
            ],
        )
        context.activate(True)
        write_json_atomic(
            context.root / "promotion-context.json",
            {
                "decision": decision,
                "cumulative": cumulative,
                "reference": reference,
                "score": b,
                "score_path": str(b_path),
                "quality_path": str(quality),
                "final_gap": final_gap,
            },
        )
        context.protect([context.root / "promotion-context.json"])
        candidate.assert_binding(context)
        context.record("saving", "all validation passed; preserve exact candidate source")
        saved = context.save_source(
            str(context.repo),
            context.paths,
            f"Quark Quant-Perf: retained small-kernel {context.name}",
            automation_identity=True,
            diagnostic_path=context.root / "save-result.json",
        )
        context.saved = saved
        write_json_atomic(context.root / "save-result.json", saved.to_dict())
        if not saved.success:
            context.record("save_failed", saved.failure_step, validation_passed=True)
            raise RuntimeError("validated fusion could not be saved; see save-result.json")
        committed_patch = _git(context.repo, "diff", "--no-ext-diff", "--binary", context.base, saved.head_after, "--")
        if committed_patch != context.patch:
            raise RuntimeError("saved commit differs from validated candidate bytes")
        context.current = "saved"
        context.save_attempt()
        context.assert_saved_source()
        return self.promote_saved_candidate(context, perf, initial_gain, initial_gap)

    def promote_saved_candidate(
        self,
        context: Any,
        perf: PerfResult,
        initial_gain: float,
        initial_gap: float,
    ) -> tuple[float, float]:
        """Complete an interrupted validated save without resampling acceptance gates."""
        context.assert_saved_source()
        promotion = _read(context.root / "promotion-context.json")
        decision, cumulative = promotion["decision"], promotion["cumulative"]
        reference, b = promotion["reference"], promotion["score"]
        b_path, quality = Path(promotion["score_path"]), Path(promotion["quality_path"])
        final_gap = promotion["final_gap"]
        saved = context.saved
        assert saved is not None
        skill_root = context.root / "evidence/skill"
        existing = next(
            (
                entry
                for entry in context.ckpt.state.get("fusion_patches", [])
                if entry.get("candidate") == context.name and entry.get("repo_after_sha") == saved.head_after
            ),
            None,
        )
        if existing is not None:
            if existing["patch"] not in perf.patches:
                perf.patches.append(existing["patch"])
                perf.patch_srcs.append(existing["source"])
                perf.patch_repos.append(existing["repo"])
            context.record(
                "retained",
                decision["interpretation"],
                multiplier=decision["multiplier"],
                final_stack=_read(context.root / "final-stack.json"),
            )
            return existing["gain_after"], existing["accuracy_gap_after"]
        audit_name = "promotion-artifact-audit"
        if (context.root / "commands" / audit_name).exists():
            count = len(list((context.root / "commands").glob("promotion-artifact-audit*")))
            audit_name += f"-resume-{count}"
        final_gain = initial_gain * float(decision["multiplier"])
        if cumulative is not None:
            active = [entry for entry in context.ckpt.state["fusion_patches"] if entry.get("active")]
            final_gain = active[0]["gain_before"] * float(cumulative["multiplier"])
            assert context.campaign is not None
            context.campaign.summary["stack_performance"] = cumulative
        final = {
            "baseline_commit": context.base,
            "final_commit": saved.head_after,
            "validated_diff_sha256": hashlib.sha256(context.patch).hexdigest(),
            "mechanism": str(context.root / "trace-comparison.json"),
            "performance": str(context.root / "performance-managed.json"),
            "same_validated_source_bytes": True,
            "no_later_source_optimization": True,
        }
        write_json_atomic(context.root / "final-stack.json", final)
        context.check_integrity()
        context.state["verdict"] = "validated"
        write_json_atomic(context.root / "run-state.json", context.state)
        _run_command(
            context.root,
            audit_name,
            [
                context.spec.runtime_python or sys.executable,
                str(skill_root / "scripts/audit_run_state.py"),
                str(context.root / "run-state.json"),
                "--final",
                "--output-json",
                str(context.root / "promotion-artifact-audit.json"),
            ],
        )
        context.assert_saved_source()
        patch = str(context.root / "candidate.diff")
        perf.patches.append(patch)
        perf.patch_srcs.append(context.paths[0])
        perf.patch_repos.append(str(context.repo))
        trials = context.ckpt.state.setdefault("retain_trials", [])
        entry = {
            "kind": "patch",
            "optimization_kind": "kernel_fusion",
            "active": True,
            "candidate": context.name,
            "source": context.paths[0],
            "requires_rebuild": False,
            "accuracy_gap_before": initial_gap,
            "accuracy_gap_after": final_gap,
            "retain_trial_attempt": len(trials) + 1,
            "patch": patch,
            "repo": str(context.repo),
            "repo_before_sha": context.base,
            "repo_after_sha": saved.head_after,
            "changed_files": context.paths,
            "policy": dict(FUSION_POLICY),
            "gain_before": initial_gain,
            "gain_after": final_gain,
            "accuracy_gap": final_gap,
            "decision": "KEEP",
        }
        context.ckpt.state.setdefault("retention_stack", []).append(entry)
        trials.append({**entry, "attempt": len(trials) + 1, "gain": final_gain, "mode": "fusion_abba"})
        context.ckpt.state.setdefault("fusion_patches", []).append(entry)
        accuracy_attempts = context.ckpt.state.setdefault("accuracy_attempts", [])
        accuracy_attempts.append(
            {
                "attempt": len(accuracy_attempts) + 1,
                "ts": datetime.now(UTC).isoformat(),
                "baseline": reference,
                "quantized": b,
                "gap": final_gap,
                "passed": True,
                "candidate": {"optimization_kind": "kernel_fusion", "candidate": context.name},
                "profile_id": context.spec.eval_profile.profile_id if context.spec.eval_profile else None,
                "profile_hash": context.spec.eval_profile.profile_hash if context.spec.eval_profile else None,
                "artifacts": {"paired": str(quality), "managed_score": str(b_path)},
            }
        )
        context.ckpt.state["best_accuracy_gap"] = final_gap
        final_measurement = cumulative or decision
        measured_arms = final_measurement["arms"]
        context.ckpt.state.setdefault("performance_measurements", []).append(
            {
                "ts": datetime.now(UTC).isoformat(),
                "role": "final_fusion_abba",
                "gain": final_gain,
                "fusion_multiplier": final_measurement["multiplier"],
                "incremental_multiplier": decision["multiplier"],
                "attribution": "campaign starting B0 -> combined fusion stack"
                if cumulative is not None
                else "current retained stack -> stack plus fusion",
                "aggregate_gain_is_product": (active[0]["gain_before"] if cumulative is not None else initial_gain)
                != 1.0,
                "cumulative_fusion_multiplier": cumulative["multiplier"] if cumulative is not None else None,
                "baseline_tps": math.sqrt(
                    measured_arms[0]["measurement"]["median_tps"] * measured_arms[3]["measurement"]["median_tps"]
                ),
                "quantized_tps": math.sqrt(
                    measured_arms[1]["measurement"]["median_tps"] * measured_arms[2]["measurement"]["median_tps"]
                ),
                "isl": context.spec.isl,
                "osl": context.spec.osl,
                "concurrency": context.spec.bench_concurrency,
                "policy": dict(FUSION_POLICY),
            }
        )
        context.state["verdict"] = "validated"
        context.summary["validation_outcome"] = "valid_pass"
        context.record("retained", decision["interpretation"], multiplier=decision["multiplier"], final_stack=final)
        return final_gain, final_gap
