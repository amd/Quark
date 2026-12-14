#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

"""Experimental mixed-precision planning for Quark Torch models."""

from .api import MixedPrecisionPlanner
from .candidates import Candidates
from .data import (
    PromptDataset,
    TokenDataset,
    materialize_calibration_tokens,
    materialize_eval_tokens,
    validate_token_datasets,
)
from .decision_space import DecisionSpace
from .errors import (
    ArtifactCompatibilityError,
    CandidateEvaluationError,
    CandidateQuantizationError,
    EvaluatorStateError,
    EvaluatorUnavailableError,
    InfeasibleBudgetError,
    MixedPrecisionError,
    ModelSourceError,
    NoCandidatePassedError,
    PlanSelectionError,
    SchemaValidationError,
    SearchError,
    SolverUnavailableError,
)
from .evaluators.base import CandidateEvaluator, EvaluatorDescriptor, RuntimeQConfigAudit
from .evaluators.factory import EvaluationRuntimeContext
from .mixed_precision_plan import MixedPrecisionPlan
from .mixed_precision_strategy import MixedPrecisionStrategy
from .model_source import ResolvedModelSource, resolve_model_source, validate_writable_paths
from .plan_selection import materialize_prompt_datasets
from .quality_metrics import QUALITY_METRICS, MetricResult, QualityMetricImpl
from .sensitivity_profile import SensitivityProfile

__all__ = [
    "QUALITY_METRICS",
    "ArtifactCompatibilityError",
    "Candidates",
    "CandidateEvaluationError",
    "CandidateEvaluator",
    "CandidateQuantizationError",
    "DecisionSpace",
    "EvaluationRuntimeContext",
    "EvaluatorDescriptor",
    "EvaluatorStateError",
    "EvaluatorUnavailableError",
    "InfeasibleBudgetError",
    "MetricResult",
    "MixedPrecisionError",
    "MixedPrecisionStrategy",
    "MixedPrecisionPlan",
    "MixedPrecisionPlanner",
    "ModelSourceError",
    "NoCandidatePassedError",
    "PlanSelectionError",
    "PromptDataset",
    "QualityMetricImpl",
    "ResolvedModelSource",
    "RuntimeQConfigAudit",
    "SchemaValidationError",
    "SearchError",
    "SensitivityProfile",
    "SolverUnavailableError",
    "TokenDataset",
    "materialize_calibration_tokens",
    "materialize_eval_tokens",
    "materialize_prompt_datasets",
    "resolve_model_source",
    "validate_token_datasets",
    "validate_writable_paths",
]
