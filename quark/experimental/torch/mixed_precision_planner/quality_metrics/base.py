#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Extension interface for Plan Selection quality metrics.

A metric measures the baseline and every candidate through the primitives of an evaluator runtime
(``evaluator.MetricRuntime``) and turns the two measurements into a degradation that one quality gate bounds.
To add a metric, add a ``QualityMetricName`` value, subclass ``QualityMetricImpl`` in a new module of this
package, and map the value to the class in ``QUALITY_METRICS`` in this package's ``__init__.py``.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, ClassVar

from .._serialization import StrictSchema
from ..data import PromptDataset, TokenDataset
from ..errors import PlanSelectionError, SchemaValidationError
from ..evaluators.base import EVALUATOR_CAPABILITIES, EvaluatorCapability, MetricRuntime
from ..mixed_precision_strategy import EvaluatorBackend, QualityMetricConfig, QualityMetricName


@dataclass(frozen=True, slots=True)
class MetricResult(StrictSchema):
    """One measurement of one metric, on the baseline or on one candidate."""

    metric: str
    version: int
    value: float
    # Number of scored items (tokens, positions or questions); equal between a baseline and its candidates.
    count: int
    # Metric-specific values for inspection; not used by gates or selection.
    details: dict[str, float]

    def __post_init__(self) -> None:
        if not self.metric or self.version <= 0:
            raise SchemaValidationError("Metric result needs a metric name and a positive version.")
        if not math.isfinite(self.value) or self.count <= 0:
            raise SchemaValidationError("Metric result value must be finite and count must be positive.")
        if any(not math.isfinite(value) for value in self.details.values()):
            raise SchemaValidationError("Metric result details must be finite.")


@dataclass(frozen=True, slots=True)
class MetricInputs:
    """The materialized inputs of one selection run."""

    # The Wikitext-2 next-token manifest (``ppl``, ``kl``).
    eval_tokens: TokenDataset
    # Prompt datasets of generation metrics, keyed by metric name.
    prompts: Mapping[str, PromptDataset] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class NoOptions(StrictSchema):
    """Options schema of a metric without options."""


class QualityMetricImpl(ABC):
    """Base class of every quality metric.

    One instance is created per selection run, so a metric may keep state between ``measure_baseline`` and
    the candidates (``kl`` keeps the teacher distribution).
    """

    name: ClassVar[QualityMetricName]
    # Bump whenever the metric's numerical results change for the same inputs.
    version: ClassVar[int]
    # Runtime primitives the metric calls; Strategy load rejects a backend that lacks one.
    requires: ClassVar[frozenset[EvaluatorCapability]]
    options_schema: ClassVar[type[StrictSchema]] = NoOptions
    # Whether the metric consumes a ``PromptDataset`` (materialized by ``materialize_prompts``).
    uses_prompts: ClassVar[bool] = False

    def __init__(self, config: QualityMetricConfig) -> None:
        if config.name is not self.name:
            raise SchemaValidationError(f"{type(self).__name__} cannot run metric {config.name.value!r}.")
        self.config = config
        self.options: Any = self.parse_options(config.options)

    @classmethod
    def parse_options(cls, options: Mapping[str, Any]) -> StrictSchema:
        return cls.options_schema.from_dict(dict(options), path=f"quality_metrics.{cls.name.value}.options")

    def materialize_prompts(self, tokenizer: Any, tokenizer_id: str) -> PromptDataset:
        raise PlanSelectionError(f"Quality metric {self.name.value!r} does not use prompts.")

    def validate_prompts(self, prompts: PromptDataset, *, tokenizer_fingerprint: str | None = None) -> None:
        raise PlanSelectionError(f"Quality metric {self.name.value!r} does not use prompts.")

    def measure_baseline(self, runtime: MetricRuntime, inputs: MetricInputs) -> MetricResult:
        """Measure the unquantized model. Defaults to ``measure``."""
        return self.measure(runtime, inputs)

    @abstractmethod
    def measure(self, runtime: MetricRuntime, inputs: MetricInputs) -> MetricResult:
        """Measure the model currently applied to ``runtime``."""

    @classmethod
    @abstractmethod
    def degradation(cls, baseline: MetricResult, result: MetricResult) -> float:
        """How much worse ``result`` is than ``baseline``; larger is worse, gated by ``max_degradation``."""

    def _result(self, value: float, count: int, details: dict[str, float] | None = None) -> MetricResult:
        return MetricResult(
            metric=self.name.value, version=self.version, value=value, count=count, details=details or {}
        )


def missing_capabilities(metric: type[QualityMetricImpl], backend: EvaluatorBackend) -> frozenset[EvaluatorCapability]:
    return metric.requires - EVALUATOR_CAPABILITIES[backend.value]


__all__ = [
    "MetricInputs",
    "MetricResult",
    "NoOptions",
    "QualityMetricImpl",
    "missing_capabilities",
]
