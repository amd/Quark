#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Protocol

import torch
from torch import nn

from quark.torch.quantization.config.config import QConfig

from .._serialization import StrictSchema, sha256_json
from ..candidates import Candidate
from ..data import TokenDataset
from ..decision_space import DecisionSpace
from ..errors import SchemaValidationError

ModelFactory = Callable[[], nn.Module]


@dataclass(frozen=True, slots=True)
class EvaluatorDescriptor(StrictSchema):
    """Stable identity for the runtime used to compare candidate quality."""

    backend: str
    protocol: str
    implementation_version: int
    runtime_version: str
    options: dict[str, Any]

    def __post_init__(self) -> None:
        if not self.backend or not self.protocol or not self.runtime_version:
            raise SchemaValidationError("Evaluator descriptor strings must not be empty.")
        if self.implementation_version <= 0:
            raise SchemaValidationError("Evaluator implementation_version must be positive.")
        sha256_json(self.options)

    @property
    def descriptor_hash(self) -> str:
        return sha256_json(self)


@dataclass(frozen=True, slots=True)
class RuntimeQConfigAudit(StrictSchema):
    """Backend-neutral evidence that a candidate was applied to a runtime."""

    backend: str
    assignment_hash: str
    runtime_qconfig_hash: str
    resolved_quantized: tuple[str, ...]
    resolved_native: tuple[str, ...]
    calibration_token_hash: str
    calibrated_sequences: int
    calibrated_tokens: int

    def __post_init__(self) -> None:
        if not self.backend:
            raise SchemaValidationError("Runtime audit backend must not be empty.")
        for value in (self.assignment_hash, self.runtime_qconfig_hash, self.calibration_token_hash):
            if not value.startswith("sha256:"):
                raise SchemaValidationError("Runtime audit hashes must be SHA-256 values.")
        if len(set(self.resolved_quantized)) != len(self.resolved_quantized):
            raise SchemaValidationError("Runtime audit contains duplicate quantized targets.")
        if len(set(self.resolved_native)) != len(self.resolved_native):
            raise SchemaValidationError("Runtime audit contains duplicate native targets.")
        if set(self.resolved_quantized) & set(self.resolved_native):
            raise SchemaValidationError("Runtime target cannot be both quantized and native.")
        if self.calibrated_sequences < 0 or self.calibrated_tokens < 0:
            raise SchemaValidationError("Runtime calibration counts must be non-negative.")

    @property
    def audit_hash(self) -> str:
        return sha256_json(self)


class EvaluatorCapability(StrEnum):
    """A primitive an evaluator runtime offers to quality metrics."""

    # Log-probability of every prompt token after the first, given its prefix.
    PROMPT_LOGPROBS = "prompt_logprobs"
    # Logits over the full vocabulary at every position of a sequence.
    FULL_VOCAB_LOGITS = "full_vocab_logits"
    # Greedy text generation from token-id prompts.
    GENERATE = "generate"


# Measurement protocol every evaluator must report: metric runtime primitives (``EvaluatorCapability``) with
# quality metrics computed by ``quality_metrics``. Bump when the primitives' semantics change.
EVALUATOR_PROTOCOL = "metric_runtime_v1"

# What each Strategy evaluator backend provides. Quality metrics declare what they need, and a Strategy that
# pairs a metric with a backend lacking it is rejected at load time.
EVALUATOR_CAPABILITIES: dict[str, frozenset[EvaluatorCapability]] = {
    "hf": frozenset({EvaluatorCapability.PROMPT_LOGPROBS, EvaluatorCapability.FULL_VOCAB_LOGITS}),
    "vllm": frozenset({EvaluatorCapability.PROMPT_LOGPROBS, EvaluatorCapability.GENERATE}),
}


class MetricRuntime(Protocol):
    """A model with either the baseline or one candidate applied, as seen by a quality metric.

    Methods outside the evaluator's ``capabilities`` raise ``EvaluatorUnavailableError``.
    """

    def prompt_logprobs(self, sequences: tuple[tuple[int, ...], ...]) -> list[list[float]]:
        """Per sequence, ``log p(token[i] | token[:i])`` for ``i = 1 .. len - 1``."""
        ...

    def full_vocab_logits(self, sequence: tuple[int, ...]) -> torch.Tensor:
        """Logits of shape ``[len(sequence), vocab_size]`` for one sequence."""
        ...

    def generate(
        self, prompts: tuple[tuple[int, ...], ...], *, max_new_tokens: int, stop: tuple[str, ...]
    ) -> list[str]:
        """Greedy completions (text, stop strings removed) for token-id prompts."""
        ...


@dataclass(frozen=True, slots=True)
class AppliedCandidate:
    """A runtime with one candidate applied, and the evidence that it was applied exactly."""

    runtime: MetricRuntime
    qconfig_hash: str
    runtime_audit: RuntimeQConfigAudit


class CandidateEvaluator(Protocol):
    """Runtime boundary used by plan selection.

    The evaluator applies the baseline or a candidate and isolates them from each other; quality metrics
    measure through the yielded ``MetricRuntime``. ``baseline`` raises ``PlanSelectionError`` on failure;
    ``candidate`` raises ``CandidateQuantizationError`` when the candidate cannot be applied.
    """

    @property
    def descriptor(self) -> EvaluatorDescriptor: ...

    @property
    def capabilities(self) -> frozenset[EvaluatorCapability]: ...

    def baseline(self) -> AbstractContextManager[MetricRuntime]: ...

    def candidate(
        self,
        decision_space: DecisionSpace,
        candidate: Candidate,
        qconfig: QConfig,
        calibration_tokens: TokenDataset,
    ) -> AbstractContextManager[AppliedCandidate]: ...

    def close(self) -> None: ...


__all__ = [
    "EVALUATOR_CAPABILITIES",
    "EVALUATOR_PROTOCOL",
    "AppliedCandidate",
    "CandidateEvaluator",
    "EvaluatorCapability",
    "EvaluatorDescriptor",
    "MetricRuntime",
    "ModelFactory",
    "RuntimeQConfigAudit",
]
