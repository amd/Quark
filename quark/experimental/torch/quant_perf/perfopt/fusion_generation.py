#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Generate a locally validated fusion candidate for the shared retention service."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from quark.experimental.torch.quant_perf.perfopt.fusion_knowledge import prepare_fusion_knowledge
from quark.experimental.torch.quant_perf.perfopt.fusion_validation import (
    baseline_verifier_failed,
    canonical_count_contract,
    validate_case_matrix,
    validate_no_candidate,
    validate_plan_observables,
    validate_unit_evidence,
)
from quark.experimental.torch.quant_perf.pipeline.fusion_policy import (
    FusionEnvironmentError,
    FusionEvidenceError,
    FusionIntegrityError,
    FusionValidationFailure,
)
from quark.experimental.torch.quant_perf.pipeline.fusion_validation import FusionCandidate
from quark.experimental.torch.quant_perf.runtime import fusion_verifier
from quark.experimental.torch.quant_perf.session.persistence import write_json_atomic

if TYPE_CHECKING:
    from quark.experimental.torch.quant_perf.perfopt.fusion import FusionStage


def generate_fusion_candidate(context: FusionStage, trace: Path) -> FusionCandidate | None:
    """Plan, implement and locally validate one revision against its qualified baseline.

    :param context: Candidate state with parent-owned sessions and source bindings.
    :param trace: Qualified baseline trace for this candidate.
    :return: Frozen candidate, or None after independent no-candidate review.
    :raises RuntimeError: On authoring, review or local validation failure; the
        campaign owns repair budgeting and restoration.
    """
    # Runtime operations share the stage's source/process boundaries. Import lazily
    # because FusionStage delegates candidate generation to this module.
    from quark.experimental.torch.quant_perf.perfopt import fusion

    runtime_evidence = [context.root / "before/stdout.log", context.root / "before/managed-source-and-workload.json"]
    context.record("planning", "one small-kernel fusion")
    hint = (
        "Examine redundant input quantization, compatible sibling projections and other repeated small "
        "kernels in this model's actual trace. Prove source/dispatch ABI and guards before selection. "
        "Consult the campaign record before choosing an untried mechanism."
    )
    if not context.plan_reviewed:
        if context.previous_failure:
            hint += (
                " Repair the existing plan in the same admitted mechanism. Read "
                + str(Path(context.previous_failure["artifacts_dir"]) / "decision.json")
                + " for the exact failed preflight/review and preserve candidate_id."
            )
        fusion._agent(
            context.spec,
            context.root,
            context.repo,
            "plan",
            f"Analyze {trace}, before/trace-analysis.json and every before/rank-*/trace-analysis.json. "
            "Write only plan, ledger and handoff; do not edit source or verifier yet. Read every routed reference/schema. "
            "If no justified candidate remains, write a no_candidate handoff with a reason and a valid ledger; "
            "no fusion-plan or verifier is required in that case. "
            "If experiment.analysis_context is set, analyze its unfinished mechanisms; "
            "read those pinned prior proposals and failed-execution "
            "diagnostics first; actual native failures take precedence over historical planner paraphrases. "
            "For failed profiles, inspect count_contract.transitions and unchanged_other_families separately: "
            "a historical contract FAIL does not prove that target reductions failed or the mechanism is "
            "source-inapplicable. Recheck source-to-kernel assignments and prospective transitions against "
            "current B0 and this trace. Archived diagnostics may retain stale absolute paths; locate the "
            "original relative artifacts under analysis_context.origin and verify their recorded hashes "
            "instead of reading a newer live after/ directory. Rewrite all run bindings and reuse no approval or gate. "
            + hint
            + prepare_fusion_knowledge(context, "plan"),
        )
        context.assert_source(False)
    skill_root = context.root / "evidence/skill"
    ledger = fusion._validate_schema(
        context.root / "optimization-ledger.json",
        skill_root / "references/contracts/optimization-ledger.schema.json",
    )
    handoff = fusion._validate_schema(
        context.root / "handoff.json", skill_root / "references/contracts/handoff.schema.json"
    )
    if handoff.get("status") == "no_candidate":
        validate_no_candidate(ledger, context.campaign.attempts if context.campaign else [])
        evidence_files = handoff.get("source_evidence_files", [])
        tracked = set(fusion._git(context.repo, "ls-files", "-z").decode().split("\0"))
        if (
            not handoff.get("reason")
            or not evidence_files
            or any(
                path not in tracked or Path(path).suffix != ".py" or (context.repo / path).is_symlink()
                for path in evidence_files
            )
        ):
            raise FusionEvidenceError("no_candidate requires a reason and tracked source evidence")
        context.record("planning_review", "independent review of the no-candidate conclusion")
        fusion._review(
            context.spec,
            context.root,
            context.repo,
            "no-candidate-review",
            [
                context.root / "handoff.json",
                context.root / "optimization-ledger.json",
                context.root / "before/trace-analysis.json",
                *context.profile_files("before"),
                *[context.repo / path for path in evidence_files],
            ],
            "Review whether all plausible mechanisms are exhausted. For every review check, cite evidence "
            "that the mechanism is structurally inapplicable or already received a valid measured verdict "
            "in this campaign. Lack of implementation is not proof of inapplicability. Reject a conclusion "
            "based only on predicted small gain, shape asymmetry, complexity, tile efficiency or occupancy. "
            "Check the full trace of every TP rank for viable omitted opportunities; "
            "an empty ledger alone is not evidence.",
        )
        context.assert_source(False)
        context.record("no_candidate", handoff.get("reason", "no justified fusion"))
        return None
    if handoff.get("status") != "candidate":
        raise RuntimeError("handoff.status must be candidate or no_candidate")
    plan = fusion._validate_schema(
        context.root / "fusion-plan.json", skill_root / "references/contracts/fusion-plan.schema.json"
    )
    candidate_id = handoff.get("candidate_id", context.name if context.campaign is None else None)
    if not isinstance(candidate_id, str) or not candidate_id.strip():
        raise RuntimeError("handoff must identify the stable fusion mechanism with candidate_id")
    if context.summary.get("candidate_admitted") and candidate_id != context.summary.get("candidate_id"):
        raise RuntimeError("repair cannot rename an admitted fusion mechanism")
    context.summary["candidate_id"] = candidate_id
    if context.campaign is not None and not context.summary.get("candidate_admitted"):
        context.campaign.admit_candidate(candidate_id)
    context.summary["candidate_admitted"] = True
    context.paths = list(handoff.get("changed_files") or [])
    tracked = set(fusion._git(context.repo, "ls-files", "-z").decode().split("\0"))
    if not context.paths or any(
        path not in tracked
        or not path.startswith("vllm/")
        or Path(path).suffix != ".py"
        or (context.repo / path).is_symlink()
        for path in context.paths
    ):
        raise RuntimeError("fusion source allowlist is not explicit tracked vLLM Python files")
    validate_case_matrix(handoff)
    fusion._verifier_path(context.root, handoff["verifier"])
    before_workers = fusion._read(context.root / "before/managed-source-and-workload.json")["worker_observations"]
    for worker in before_workers:
        loaded = {row["path"] for row in worker["loaded_python"]}
        if not all(str(context.repo / path) in loaded for path in context.paths):
            raise RuntimeError("baseline worker did not load the proposed production source")
    counts = canonical_count_contract(plan["validation"]["expected_kernel_transition"], context.spec.tp)
    write_json_atomic(context.root / "expected-counts.json", counts)
    evidence_files = list(handoff.get("source_evidence_files") or [])
    if not evidence_files or any(
        path not in tracked or Path(path).suffix != ".py" or (context.repo / path).is_symlink()
        for path in evidence_files
    ):
        raise RuntimeError("plan lacks explicit tracked source evidence for quantizer/consumer ABI")
    plan_paths = [
        context.root / "fusion-plan.json",
        context.root / "handoff.json",
        context.root / "optimization-ledger.json",
        context.root / "before/trace-analysis.json",
        context.root / "before/kernel-summary.csv",
        context.root / "expected-counts.json",
        *runtime_evidence,
        *context.profile_files("before"),
        *[context.repo / path for path in dict.fromkeys([*context.paths, *evidence_files])],
    ]
    context.record("plan_review", "independent review against the current source stack")
    if not context.plan_reviewed:
        fusion._review(
            context.spec,
            context.root,
            context.repo,
            "plan-review",
            plan_paths,
            "Review the plan against exact B0; no source edits yet.",
        )
    validate_plan_observables(plan, handoff)
    context.plan_reviewed = True
    pinned = {str(path): fusion._sha(path) for path in plan_paths[:3]}
    context.protect(plan_paths[:3] + [context.root / "expected-counts.json"])
    context.prepare_harness(handoff, plan_paths)
    context.record("implementation", "optimize production dispatch with the qualified frozen harness")
    context.implementation_started = True
    repair_guidance = (
        f"Preserved failure history is under {context.root / 'revisions'}. " + fusion.FAILED_IMPLEMENTATION_GUIDANCE
    )
    instruction = (
        "Implement the approved production change using the qualified frozen fixture. Do not edit fixtures, "
        "plan, handoff or policy. The parent supplies independent review and local native feedback in this "
        "same author conversation; fixture defects go to the separate fixture engineer. No direct GPU access.\n"
        f"Read the bound parent driver at {Path(fusion_verifier.__file__).resolve()}.\n"
        + repair_guidance
        + "Read harness/binding.json and the qualified fixture to understand the actual production call "
        "sequence and frozen observations. Focus on the approved source files and optimization mechanism. "
        "Preserve quantization/consumer ABI, every output and state update, actual compile/graph compatibility "
        "and every declared dispatch guard/fallback. Report a fixture defect explicitly for its engineer; "
        "do not fix it by editing the measuring instrument. Return the completed source change for parent "
        "review and local numerical/timing execution."
    )
    if context.previous_failure:
        if context.patch:
            context.activate(True)
        instruction = (
            "Repair the EXISTING production implementation in this same logical attempt and author conversation. Read "
            + str(Path(context.previous_failure["artifacts_dir"]) / "decision.json")
            + " and its actual native receipts and logs. Do not replan or alter cases, tolerances, "
            "workload or count expectations. Preserve real failed comparisons. A valid failed gate "
            "requires changed production implementation bytes before retesting. The separate fixture engineer "
            "owns harness repairs. Do not retry identical code to obtain a better sample.\n" + instruction
        )
    continuation = {
        "revision": context.revision,
        "baseline_commit": context.base,
        "current_source": context.current,
        "patch_sha256": hashlib.sha256(context.patch).hexdigest(),
        "approved_files": context.paths,
        "frozen_fixtures": context.harness_files,
        "previous_failure": context.previous_failure,
        "history": context.summary.get("revision_history", []),
    }
    write_json_atomic(context.root / "repair-context.json", continuation)
    instruction += "\nParent continuation context (current files take precedence over recalled state):\n" + json.dumps(
        continuation
    )
    instruction += prepare_fusion_knowledge(context, "implement")
    try:
        fusion._agent(
            context.spec, context.root, context.repo, "implement", instruction, on_delivery=context.capture_author_patch
        )
    finally:
        context.capture_author_patch()
    if {str(path): fusion._sha(path) for path in plan_paths[:3]} != pinned:
        raise RuntimeError("implementation changed a frozen planning artifact")
    # This JSON is a parent-generated projection of the frozen plan.
    # Formatting repairs may change bytes, never count expectations.
    count_contract = context.root / "expected-counts.json"
    observed_counts = fusion._read(count_contract)
    try:
        normalized_counts = canonical_count_contract(observed_counts, context.spec.tp)
    except RuntimeError as error:
        raise FusionIntegrityError("implementation invalidated the frozen kernel-count contract") from error
    if observed_counts != counts or normalized_counts != counts:
        raise FusionIntegrityError("implementation changed the frozen kernel-count contract")
    context.protect([count_contract])
    if set(fusion._git(context.repo, "diff", "--name-only", "HEAD").decode().splitlines()) != set(context.paths):
        raise RuntimeError("implementation source diff does not match approved files")
    context.patch = fusion._git(context.repo, "diff", "--no-ext-diff", "--binary", "HEAD", "--")
    if not context.patch:
        raise RuntimeError("fusion candidate contains no source change")
    (context.root / "candidate.diff").write_bytes(context.patch)
    context.measured_sources = {name: fusion._sha(context.repo / name) for name in context.paths}
    context.current = "candidate"
    # A later author/transport fault must not erase an earlier
    # valid failure of these same production bytes.
    for revision in context.summary.get("revision_history", []):
        if revision.get("validation_outcome") != "valid_fail":
            continue
        directory = Path(revision["directory"])
        if (directory / "candidate.diff").read_bytes() == context.patch:
            context.summary.update(repair_unchanged=True, last_valid_failure=str(directory))
            raise FusionValidationFailure(
                "repair did not change the implementation responsible for a preserved valid failure"
            )
    if context.previous_failure:
        same_source = hashlib.sha256(context.patch).hexdigest() == context.previous_failure["patch_sha256"]
        previous_evidence = context.previous_failure.get(
            "repair_evidence_hashes", context.previous_failure.get("fixture_hashes", {})
        )
        same_evidence = all(
            (context.root / path).is_file() and fusion._sha(context.root / path) == digest
            for path, digest in previous_evidence.items()
        )
        review_delivery = (
            context.previous_failure.get("failure_phase") == "implementation_review"
            and context.previous_failure.get("error_type") != "ReviewRejected"
        )
        invalid_environment = (
            context.previous_failure.get("failure_kind") == "environment"
            and context.previous_failure.get("validation_outcome") == "invalid_execution"
        )
        # Completing author delivery is itself a repair. No native
        # verdict exists at this boundary; the unchanged candidate
        # must still pass independent review and every managed gate.
        author_delivery = (
            context.previous_failure.get("failure_phase") == "implementation"
            and context.previous_failure.get("validation_outcome") == "invalid_execution"
        )
        if (
            not review_delivery
            and not invalid_environment
            and not author_delivery
            and same_source
            and (context.previous_failure.get("validation_outcome") == "valid_fail" or same_evidence)
        ):
            context.summary["repair_unchanged"] = True
            raise FusionEvidenceError("repair did not change the implementation/evidence responsible for the failure")
    context.assert_source(True)
    verifier = fusion._verifier_path(context.root, handoff["verifier"])
    if not verifier.is_file():
        raise RuntimeError("missing run-local numerical verifier")
    verifier_files = fusion._fixture_files(context.root, retained_paths=context.harness_files)
    if verifier not in verifier_files:
        raise RuntimeError("numerical verifier must be outside parent artifact directories")
    try:
        context.record("implementation_review", f"independent source/verifier review, revision {context.revision}")
        fusion._review(
            context.spec,
            context.root,
            context.repo,
            "implementation-review",
            [
                *plan_paths,
                *verifier_files,
                Path(fusion_verifier.__file__).resolve(),
                *[
                    context.root / "evidence/baseline-source" / path
                    for path in dict.fromkeys([*context.paths, *evidence_files])
                ],
            ],
            "Review actual candidate and verifier against B0 and frozen plan. Reject missing/unexecuted "
            "cases, candidate baselines or graph replay that varies inputs without cache/state. Verify "
            "the observed production compile/graph path.\n" + fusion.IMPLEMENTATION_GUIDANCE,
        )
    except fusion.ReviewRejected as rejection:
        rejections = [
            *context.summary.get("implementation_rejections", []),
            {"attempt": context.revision, "blocking_findings": rejection.blocking_findings},
        ]
        context.summary["implementation_rejections"] = rejections
        # A reviewer can identify a fixture defect. Only its engineer
        # may repair the frozen instrument, in the next revision.
        raise
    context.protect(verifier_files)
    unit = context.root / "unit.json"
    driver = Path(fusion_verifier.__file__).resolve()
    request = context.root / "verifier-request.json"
    environment = fusion._verifier_environment(context.spec)
    write_json_atomic(request, context.verifier_request(handoff, context.root))
    context.protect([driver, request])
    context.record("verifier_preflight", "check source imports and allocated GPU before numerical validation")
    for arm, source in (("baseline", context.root / "evidence/baseline-source"), ("candidate", context.repo)):
        script = (
            "import json, sys\nfrom pathlib import Path\n"
            "sys.path.insert(0, sys.argv[1])\nimport torch, vllm\n"
            "assert Path(vllm.__file__).resolve().is_relative_to(Path(sys.argv[1]).resolve()), "
            "'vLLM import does not match the bound source arm'\n"
            "assert torch.cuda.is_available(), 'allocated GPU is unavailable'\n"
            "assert torch.cuda.device_count() == int(sys.argv[2]), 'expected the frozen TP allocation'\n"
            "print(json.dumps({'source_root': sys.argv[1], 'vllm_file': vllm.__file__, "
            "'devices': [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}))\n"
        )
        try:
            fusion._run_command(
                context.root,
                "verifier-preflight-" + arm,
                [context.spec.runtime_python or sys.executable, "-c", script, str(source), str(context.spec.tp)],
                cwd=source,
                env=environment,
            )
        except Exception as error:
            raise FusionEnvironmentError(f"{arm} verifier bootstrap failed before numerical validation") from error
    context.stage("unit", "running", "parent executes the reviewed fixture in independent runtime contexts")
    context.record("unit", "numerical, fallback, state and production graph checks")
    try:
        fusion._run_command(
            context.root,
            "unit",
            [
                context.spec.runtime_python or sys.executable,
                str(driver),
                "--request",
                str(request),
            ],
            cwd=context.repo,
            env=environment,
        )
    except Exception as error:
        failed = fusion._read_native_result(unit)
        if baseline_verifier_failed(context.root, handoff, failed, context.root / "evidence/baseline-source"):
            raise FusionEnvironmentError(
                "baseline verifier process failed; no valid baseline comparison, see commands/unit"
            ) from error
        if failed.get("driver_version") == 1 and failed.get("validation_outcome") == "valid_fail":
            raise FusionValidationFailure("native candidate comparison failed; see unit.json") from error
        if failed.get("failure_phase") in {"bootstrap", "worker_launch", "receipt_validation"}:
            raise FusionEnvironmentError("native verifier infrastructure failed; see unit.json") from error
        if failed.get("failure_phase") == "production_coverage":
            # No frozen case called the changed production functions, so the
            # instrument cannot have validated them. Only its engineer repairs it.
            context.summary.update(repair_owner="fixture", fixture_defect=failed.get("error"))
            raise FusionEvidenceError(
                "native fixture never executed the candidate production change: " + str(failed.get("error"))
            ) from error
        # An execution error or unequal inputs does not identify the
        # faulty owner. Require a source-backed diagnosis before
        # allowing the separate engineer to change a frozen fixture.
        try:
            fusion._review(
                context.spec,
                context.root,
                context.repo,
                "fixture-diagnosis",
                [
                    *plan_paths,
                    *verifier_files,
                    unit,
                    driver,
                    *[context.root / "evidence/baseline-source" / path for path in context.paths],
                    *[
                        path
                        for path in (context.root / "verifier-artifacts").rglob("*")
                        if path.is_file() and path.name in {"native.json", "process.json", "stderr.log"}
                    ],
                ],
                "Diagnose the preserved invalid native execution in unit.json against the current "
                "production source and qualified fixture. Return fixture_findings only for a concrete "
                "fixture source defect explaining this failure. Input mismatch or a crash alone does "
                "not prove a fixture defect. Do not relax any frozen cases or comparisons.\n"
                + fusion.IMPLEMENTATION_GUIDANCE,
            )
        except fusion.ReviewRejected as diagnosis:
            if diagnosis.fixture_findings:
                context.summary.update(repair_owner="fixture", fixture_findings=diagnosis.fixture_findings)
        raise FusionEvidenceError("native fixture could not complete: " + str(failed.get("error", error))) from error
    try:
        result = fusion._read_native_result(unit)
        if baseline_verifier_failed(context.root, handoff, result, context.root / "evidence/baseline-source"):
            raise FusionEnvironmentError("baseline verifier receipt reports failed execution; see commands/unit")
        validate_unit_evidence(
            context.root,
            handoff,
            result,
            {"baseline": context.root / "evidence/baseline-source", "candidate": context.repo},
            context.paths,
            context.spec.tp,
            environment,
        )
    except Exception as error:
        # This boundary validates parent-owned process commands,
        # serialization and receipts after the native comparison.
        # Authors cannot repair it by changing production or fixtures.
        raise FusionEnvironmentError("invalid native evidence: " + str(error)) from error
    context.assert_source(True)
    context.stage(
        "unit",
        "pass",
        "complete declared native cases and local full-segment measurements",
        [unit, context.root / "commands/unit/receipt.json"],
    )
    return FusionCandidate.freeze(context)
