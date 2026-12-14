#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Evaluator backends for Plan Selection.

``base`` defines the protocol and the runtime primitives; ``hf`` and ``vllm`` implement it; ``factory`` builds the
Strategy-selected evaluator. Only ``base`` is re-exported here: the backends import quality metrics, which import
this protocol, so importing them from the package root would be circular.
"""

from .base import (
    EVALUATOR_CAPABILITIES,
    EVALUATOR_PROTOCOL,
    AppliedCandidate,
    CandidateEvaluator,
    EvaluatorCapability,
    EvaluatorDescriptor,
    MetricRuntime,
    ModelFactory,
    RuntimeQConfigAudit,
)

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
