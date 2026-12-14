#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from ._artifact import Artifact
from ._serialization import StrictSchema
from .candidates import Candidate, Candidates
from .decision_space import DecisionSpace
from .errors import SchemaValidationError
from .evaluators.base import EvaluatorDescriptor, RuntimeQConfigAudit
from .mixed_precision_strategy import (
    MixedPrecisionStrategy,
    QualityMetricConfig,
    QualityMetricName,
    SelectionPolicyName,
)
from .quality_metrics.base import MetricResult


class CandidateEvaluationStatus(StrEnum):
    SUCCEEDED = "succeeded"
    QUANTIZE_ERROR = "quantize_error"
    EVAL_ERROR = "eval_error"


@dataclass(frozen=True, slots=True)
class CandidateEvaluation(StrictSchema):
    candidate_id: str
    status: CandidateEvaluationStatus
    # In the order of the Plan's quality_metrics.
    metrics: tuple[MetricResult, ...] | None
    # Metric name -> degradation against the baseline.
    degradations: dict[str, float] | None
    qconfig_hash: str | None
    runtime_audit: RuntimeQConfigAudit | None
    error: str | None

    def __post_init__(self) -> None:
        if not self.candidate_id.startswith("sha256:"):
            raise SchemaValidationError("Candidate evaluation id must be a SHA-256 value.")
        if self.status is CandidateEvaluationStatus.SUCCEEDED:
            if (
                not self.metrics
                or self.degradations is None
                or any(not math.isfinite(value) for value in self.degradations.values())
                or self.qconfig_hash is None
                or self.runtime_audit is None
                or self.error is not None
            ):
                raise SchemaValidationError("Successful candidate evaluation is incomplete.")
            if not self.qconfig_hash.startswith("sha256:"):
                raise SchemaValidationError("Successful candidate evaluation must record a QConfig hash.")
        elif (
            self.metrics is not None
            or self.degradations is not None
            or self.qconfig_hash is not None
            or self.runtime_audit is not None
            or not self.error
        ):
            raise SchemaValidationError("Failed candidate evaluation must contain only an error.")

    def passes(self, quality_metrics: tuple[QualityMetricConfig, ...]) -> bool:
        """Whether this evaluation succeeded and passes every gate."""
        return (
            self.status is CandidateEvaluationStatus.SUCCEEDED
            and self.degradations is not None
            and all(self.degradations[gate.name.value] <= gate.max_degradation for gate in quality_metrics)
        )


@dataclass(frozen=True, slots=True)
class MixedPrecisionPlanPayload(StrictSchema):
    candidates_id: str
    # The quality gates the Plan was selected with, in Strategy order.
    quality_metrics: tuple[QualityMetricConfig, ...]
    # Baseline measurements, in the order of quality_metrics.
    baseline: tuple[MetricResult, ...]
    evaluations: tuple[CandidateEvaluation, ...]
    selected_candidate: Candidate
    selection_policy: SelectionPolicyName
    evaluator: EvaluatorDescriptor
    calibration_token_hash: str
    # Hash of the Wikitext-2 eval token manifest (``ppl``, ``kl``).
    eval_token_hash: str
    # Metric name -> hash of its PromptDataset, for metrics that use prompts.
    prompt_hashes: dict[str, str]
    model_state_fingerprint: str
    model_behavior_fingerprint: str

    def __post_init__(self) -> None:
        # Imported here because quality_metrics imports this package's strategy module at load.
        from .quality_metrics import QUALITY_METRICS

        if not self.candidates_id.startswith("sha256:"):
            raise SchemaValidationError("Plan candidates_id must be a SHA-256 value.")
        if not self.quality_metrics:
            raise SchemaValidationError("Plan must record at least one quality metric.")
        names = [metric.name.value for metric in self.quality_metrics]
        if len(set(names)) != len(names):
            raise SchemaValidationError("Plan quality metrics must not repeat a metric.")
        metric_classes = [QUALITY_METRICS[metric.name] for metric in self.quality_metrics]
        if [(result.metric, result.version) for result in self.baseline] != [
            (cls.name.value, cls.version) for cls in metric_classes
        ]:
            raise SchemaValidationError("Plan baseline does not match its quality metrics.")
        expected_prompts = {cls.name.value for cls in metric_classes if cls.uses_prompts}
        if set(self.prompt_hashes) != expected_prompts or any(
            not value.startswith("sha256:") for value in self.prompt_hashes.values()
        ):
            raise SchemaValidationError("Plan prompt hashes do not match its quality metrics.")
        if (
            not self.calibration_token_hash.startswith("sha256:")
            or not self.eval_token_hash.startswith("sha256:")
            or not self.model_state_fingerprint.startswith("sha256:")
            or not self.model_behavior_fingerprint.startswith("sha256:")
        ):
            raise SchemaValidationError("Plan token hashes must be SHA-256 values.")
        ids = [evaluation.candidate_id for evaluation in self.evaluations]
        if len(ids) != len(set(ids)):
            raise SchemaValidationError("Plan contains duplicate candidate evaluations.")
        if any(
            evaluation.runtime_audit is not None and evaluation.runtime_audit.backend != self.evaluator.backend
            for evaluation in self.evaluations
        ):
            raise SchemaValidationError("Plan evaluation audit backend differs from its evaluator.")
        for evaluation in self.evaluations:
            if evaluation.status is not CandidateEvaluationStatus.SUCCEEDED:
                continue
            assert evaluation.metrics is not None
            assert evaluation.degradations is not None
            assert evaluation.runtime_audit is not None
            if [(result.metric, result.version, result.count) for result in evaluation.metrics] != [
                (result.metric, result.version, result.count) for result in self.baseline
            ] or set(evaluation.degradations) != set(names):
                raise SchemaValidationError("Plan evaluation metrics differ from its baseline.")
            for cls, baseline, result in zip(metric_classes, self.baseline, evaluation.metrics, strict=True):
                if not math.isclose(
                    evaluation.degradations[cls.name.value],
                    cls.degradation(baseline, result),
                    rel_tol=1e-12,
                    abs_tol=1e-15,
                ):
                    raise SchemaValidationError(
                        f"Plan evaluation {cls.name.value} degradation differs from its baseline."
                    )
            if (
                evaluation.runtime_audit.assignment_hash != evaluation.candidate_id
                or evaluation.runtime_audit.calibration_token_hash != self.calibration_token_hash
            ):
                raise SchemaValidationError("Plan evaluation runtime audit differs from its recorded inputs.")
        selected = next(
            (
                evaluation
                for evaluation in self.evaluations
                if evaluation.candidate_id == self.selected_candidate.candidate_id
            ),
            None,
        )
        if selected is None or selected.status is not CandidateEvaluationStatus.SUCCEEDED:
            raise SchemaValidationError("Selected candidate must have a successful evaluation.")
        if not selected.passes(self.quality_metrics):
            raise SchemaValidationError("Selected candidate does not pass every Plan quality gate.")

    def gate(self, metric: QualityMetricName) -> QualityMetricConfig | None:
        return next((config for config in self.quality_metrics if config.name is metric), None)


@dataclass(frozen=True, slots=True)
class MixedPrecisionPlan:
    artifact: Artifact
    payload: MixedPrecisionPlanPayload

    def __post_init__(self) -> None:
        self.validate_integrity()

    def validate_integrity(self) -> None:
        self.artifact.validate_integrity()
        if self.artifact.artifact_type != "mixed_precision_plan" or self.artifact.payload != self.payload.to_dict():
            raise SchemaValidationError("Mixed Precision Plan payload does not match its Artifact envelope.")

    @property
    def artifact_id(self) -> str:
        return self.artifact.artifact_id

    @classmethod
    def create(
        cls,
        payload: MixedPrecisionPlanPayload,
        *,
        decision_space: DecisionSpace,
        candidates: Candidates,
        strategy: MixedPrecisionStrategy,
    ) -> MixedPrecisionPlan:
        artifact = Artifact.create(
            "mixed_precision_plan",
            payload.to_dict(),
            model_fingerprint=decision_space.model_fingerprint,
            inputs={
                "plan_selection": strategy.plan_selection,
                "sync_moe_expert_input_amax": strategy.calibration.sync_moe_expert_input_amax,
                "evaluator": payload.evaluator,
                "calibration_token_hash": payload.calibration_token_hash,
                "eval_token_hash": payload.eval_token_hash,
                "prompt_hashes": payload.prompt_hashes,
            },
            upstream={
                "decision_space": decision_space.artifact_id,
                "candidates": candidates.artifact_id,
            },
        )
        return cls(artifact=artifact, payload=payload)

    @classmethod
    def load(cls, path: str | Path) -> MixedPrecisionPlan:
        artifact = Artifact.load(path, expected_type="mixed_precision_plan")
        return cls(artifact=artifact, payload=MixedPrecisionPlanPayload.from_dict(artifact.payload))

    def save(self, path: str | Path) -> None:
        self.validate_integrity()
        self.artifact.save(path)


__all__ = [
    "CandidateEvaluation",
    "CandidateEvaluationStatus",
    "MixedPrecisionPlan",
    "MixedPrecisionPlanPayload",
]
