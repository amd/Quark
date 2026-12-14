#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .candidates import Candidate, Candidates, validate_assignment
from .data import PromptDataset, TokenDataset, validate_token_datasets
from .decision_space import DecisionSpace
from .errors import (
    ArtifactCompatibilityError,
    CandidateEvaluationError,
    CandidateQuantizationError,
    EvaluatorUnavailableError,
    NoCandidatePassedError,
    PlanSelectionError,
    SchemaValidationError,
)
from .evaluators.base import EVALUATOR_PROTOCOL, CandidateEvaluator
from .mixed_precision_plan import (
    CandidateEvaluation,
    CandidateEvaluationStatus,
    MixedPrecisionPlan,
    MixedPrecisionPlanPayload,
)
from .mixed_precision_strategy import MixedPrecisionStrategy, QualityMetricName
from .qconfig_builder import build_qconfig, qconfig_semantic_hash
from .quality_metrics import QUALITY_METRICS, MetricInputs, MetricResult
from .selection_policies import SELECTION_POLICIES


def _validate_candidate_semantics(decision_space: DecisionSpace, candidates: Candidates) -> None:
    units_by_id = {unit.unit_id: unit for unit in decision_space.payload.decision_units}
    unknown_diversity_units = sorted(set(candidates.payload.diversity_unit_ids) - set(units_by_id))
    if unknown_diversity_units:
        raise ArtifactCompatibilityError(f"Candidates reference unknown diversity units: {unknown_diversity_units}.")

    skeleton_assignments: list[tuple[str, ...]] = []
    for candidate in candidates.payload.candidates:
        try:
            validate_assignment(decision_space, candidate)
        except SchemaValidationError as exc:
            raise ArtifactCompatibilityError("Candidate assignment does not match Decision Space.") from exc
        module_assignment = {entry.module_name: entry.scheme for entry in candidate.assignment}
        skeleton_assignments.append(
            tuple(
                module_assignment[units_by_id[unit_id].members[0]] for unit_id in candidates.payload.diversity_unit_ids
            )
        )
    for index, skeleton_assignment in enumerate(skeleton_assignments):
        for previous in skeleton_assignments[:index]:
            differences = sum(current != prior for current, prior in zip(skeleton_assignment, previous, strict=True))
            if differences < candidates.payload.min_diversity_differences:
                raise ArtifactCompatibilityError("Candidates violate their recorded high-impact diversity constraint.")


def validate_plan_selection_inputs(
    decision_space: DecisionSpace,
    candidates: Candidates,
    strategy: MixedPrecisionStrategy,
    calibration_tokens: TokenDataset,
    eval_tokens: TokenDataset,
    prompts: Mapping[str, PromptDataset] | None = None,
) -> None:
    decision_space.validate_integrity()
    candidates.validate_integrity()
    if candidates.payload.decision_space_id != decision_space.artifact_id:
        raise ArtifactCompatibilityError("Candidates do not belong to this Decision Space.")
    if candidates.artifact.model_fingerprint != decision_space.model_fingerprint:
        raise ArtifactCompatibilityError("Candidates model does not match Decision Space.")
    decision_space.validate_compatibility(strategy)
    candidates.artifact.validate_compatibility(
        model_fingerprint=decision_space.model_fingerprint,
        inputs={"search": strategy.search, "seed": strategy.seed},
        upstream={
            "decision_space": decision_space.artifact_id,
            "sensitivity_profile": candidates.payload.sensitivity_profile_id,
        },
    )
    _validate_candidate_semantics(decision_space, candidates)
    current_budget_limit = strategy.search.budget.value * candidates.payload.budget_param_count
    if any(candidate.total_bits > current_budget_limit + 1e-6 for candidate in candidates.payload.candidates):
        raise ArtifactCompatibilityError("Candidates exceed the current Strategy budget.")

    validate_token_datasets(calibration_tokens, eval_tokens, strategy)
    validate_prompt_datasets(strategy, prompts or {}, eval_tokens.tokenizer_fingerprint)


def validate_prompt_datasets(
    strategy: MixedPrecisionStrategy,
    prompts: Mapping[str, PromptDataset],
    tokenizer_fingerprint: str | None = None,
) -> None:
    """Require exactly one matching PromptDataset for every Strategy metric that uses prompts."""
    expected: set[str] = set()
    for config in strategy.plan_selection.quality_metrics:
        metric = QUALITY_METRICS[config.name](config)
        if not metric.uses_prompts:
            continue
        expected.add(config.name.value)
        if config.name.value not in prompts:
            raise PlanSelectionError(f"Quality metric {config.name.value!r} needs its prompt manifest.")
        metric.validate_prompts(prompts[config.name.value], tokenizer_fingerprint=tokenizer_fingerprint)
    unexpected = sorted(set(prompts) - expected)
    if unexpected:
        raise PlanSelectionError(f"Prompt manifests for metrics outside the Strategy: {unexpected}.")


def materialize_prompt_datasets(
    strategy: MixedPrecisionStrategy,
    tokenizer: Any,
    tokenizer_id: str,
    cached: Mapping[str, PromptDataset] | None = None,
) -> dict[str, PromptDataset]:
    """Return the prompt manifest of every Strategy metric that uses prompts, keyed by metric name.

    Manifests in ``cached`` are reused as they are (``validate_prompt_datasets`` checks them); the others are
    materialized.
    """
    prompts: dict[str, PromptDataset] = {}
    for config in strategy.plan_selection.quality_metrics:
        metric = QUALITY_METRICS[config.name](config)
        if not metric.uses_prompts:
            continue
        name = config.name.value
        prompts[name] = (cached or {}).get(name) or metric.materialize_prompts(tokenizer, tokenizer_id)
    return prompts


def _failed(candidate: Candidate, status: CandidateEvaluationStatus, exc: Exception) -> CandidateEvaluation:
    return CandidateEvaluation(
        candidate_id=candidate.candidate_id,
        status=status,
        metrics=None,
        degradations=None,
        qconfig_hash=None,
        runtime_audit=None,
        error=str(exc),
    )


def _check_counts(results: list[MetricResult], expected: list[MetricResult], label: str) -> None:
    for result, reference in zip(results, expected, strict=True):
        if result.count != reference.count:
            raise PlanSelectionError(
                f"Evaluator {label} scored {result.count} {result.metric} items, expected {reference.count}."
            )


def select_best_plan_with_evaluator(
    evaluator: CandidateEvaluator,
    decision_space: DecisionSpace,
    candidates: Candidates,
    strategy: MixedPrecisionStrategy,
    calibration_tokens: TokenDataset,
    eval_tokens: TokenDataset,
    *,
    prompts: Mapping[str, PromptDataset] | None = None,
) -> MixedPrecisionPlan:
    """Evaluate candidates through a backend-neutral runtime and select the winner.

    Every quality metric of the Strategy measures the baseline and then each candidate; a candidate is
    eligible when it passes every gate, and the Strategy's selection policy picks among the eligible ones.
    """
    descriptor = evaluator.descriptor
    gates = strategy.plan_selection.quality_metrics
    prompts = dict(prompts or {})
    evaluations: list[CandidateEvaluation] = []
    try:
        validate_plan_selection_inputs(decision_space, candidates, strategy, calibration_tokens, eval_tokens, prompts)
        if descriptor.backend != strategy.plan_selection.evaluator.backend.value:
            raise PlanSelectionError("Evaluator descriptor does not match Strategy.")
        if descriptor.protocol != EVALUATOR_PROTOCOL:
            raise PlanSelectionError(
                f"Evaluator protocol {descriptor.protocol!r} is not {EVALUATOR_PROTOCOL!r}; update the evaluator."
            )
        metrics = [QUALITY_METRICS[config.name](config) for config in gates]
        for metric in metrics:
            missing = metric.requires - evaluator.capabilities
            if missing:
                raise EvaluatorUnavailableError(
                    f"Quality metric {metric.name.value!r} needs {sorted(capability.value for capability in missing)}, which the evaluator lacks."
                )
        inputs = MetricInputs(eval_tokens=eval_tokens, prompts=prompts)
        try:
            with evaluator.baseline() as runtime:
                baseline = [metric.measure_baseline(runtime, inputs) for metric in metrics]
        except (CandidateEvaluationError, CandidateQuantizationError) as exc:
            raise PlanSelectionError(f"Baseline evaluation failed: {exc}") from exc
        except PlanSelectionError:
            raise
        except Exception as exc:
            raise PlanSelectionError(f"Baseline evaluation failed: {exc}") from exc
        expected_ppl_tokens = sum(len(sequence) - 1 for sequence in eval_tokens.sequences)
        for config, result in zip(gates, baseline, strict=True):
            if config.name is QualityMetricName.PPL and result.count != expected_ppl_tokens:
                raise PlanSelectionError(
                    f"Evaluator baseline scored {result.count} tokens, expected {expected_ppl_tokens}."
                )

        for candidate in candidates.payload.candidates:
            try:
                qconfig = build_qconfig(
                    decision_space,
                    candidate,
                    sync_moe_expert_input_amax=strategy.calibration.sync_moe_expert_input_amax,
                )
                with evaluator.candidate(decision_space, candidate, qconfig, calibration_tokens) as applied:
                    expected_qconfig_hash = qconfig_semantic_hash(qconfig)
                    if applied.qconfig_hash != expected_qconfig_hash:
                        raise PlanSelectionError("Evaluator QConfig hash differs from the canonical candidate recipe.")
                    audit = applied.runtime_audit
                    if (
                        audit.backend != descriptor.backend
                        or audit.assignment_hash != candidate.candidate_id
                        or audit.calibration_token_hash != calibration_tokens.token_hash
                        or audit.calibrated_sequences != len(calibration_tokens.sequences)
                        or audit.calibrated_tokens != sum(len(sequence) for sequence in calibration_tokens.sequences)
                    ):
                        raise PlanSelectionError("Evaluator runtime audit does not match the candidate inputs.")
                    results = [metric.measure(applied.runtime, inputs) for metric in metrics]
                _check_counts(results, baseline, "candidate")
                evaluations.append(
                    CandidateEvaluation(
                        candidate_id=candidate.candidate_id,
                        status=CandidateEvaluationStatus.SUCCEEDED,
                        metrics=tuple(results),
                        degradations={
                            metric.name.value: metric.degradation(reference, result)
                            for metric, reference, result in zip(metrics, baseline, results, strict=True)
                        },
                        qconfig_hash=applied.qconfig_hash,
                        runtime_audit=audit,
                        error=None,
                    )
                )
            except CandidateEvaluationError as exc:
                evaluations.append(_failed(candidate, CandidateEvaluationStatus.EVAL_ERROR, exc))
            except CandidateQuantizationError as exc:
                evaluations.append(_failed(candidate, CandidateEvaluationStatus.QUANTIZE_ERROR, exc))
            except PlanSelectionError:
                raise
            except Exception as exc:
                raise PlanSelectionError(
                    f"Unexpected evaluator failure for candidate {candidate.candidate_id}: {exc}"
                ) from exc
    finally:
        evaluator.close()

    candidate_by_id = {candidate.candidate_id: candidate for candidate in candidates.payload.candidates}
    eligible = [
        (candidate_by_id[evaluation.candidate_id], evaluation) for evaluation in evaluations if evaluation.passes(gates)
    ]
    if not eligible:
        gate_summary = ", ".join(f"{gate.name.value}<={gate.max_degradation}" for gate in gates)
        summary = "; ".join(
            f"{evaluation.candidate_id}:{evaluation.status.value}"
            + (f" {evaluation.degradations}" if evaluation.degradations is not None else "")
            for evaluation in evaluations
        )
        raise NoCandidatePassedError(f"No candidate passed {gate_summary}; {summary}.")

    policy = SELECTION_POLICIES[strategy.plan_selection.selection_policy]()
    selected_candidate = policy.select(eligible, gates)
    payload = MixedPrecisionPlanPayload(
        candidates_id=candidates.artifact_id,
        quality_metrics=gates,
        baseline=tuple(baseline),
        evaluations=tuple(evaluations),
        selected_candidate=selected_candidate,
        selection_policy=strategy.plan_selection.selection_policy,
        evaluator=descriptor,
        calibration_token_hash=calibration_tokens.token_hash,
        eval_token_hash=eval_tokens.token_hash,
        prompt_hashes={name: dataset.prompt_hash for name, dataset in sorted(prompts.items())},
        model_state_fingerprint=candidates.payload.model_state_fingerprint,
        model_behavior_fingerprint=candidates.payload.model_behavior_fingerprint,
    )
    return MixedPrecisionPlan.create(
        payload,
        decision_space=decision_space,
        candidates=candidates,
        strategy=strategy,
    )


__all__ = [
    "materialize_prompt_datasets",
    "select_best_plan_with_evaluator",
    "validate_prompt_datasets",
]
