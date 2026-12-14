#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from ._serialization import StrictSchema, atomic_write_json, load_json_object
from .errors import SchemaValidationError


class HardwareTarget(StrEnum):
    MI355 = "mi355"


class SearchGranularity(StrEnum):
    FINE = "fine"


class SensitivityMethod(StrEnum):
    WEIGHT_MSE = "weight_mse"
    OUTPUT_FISHER = "output_fisher"
    LOGIT_KL = "logit_kl"


class SearchAlgorithm(StrEnum):
    LINEAR_PROGRAMMING = "linear_programming"


class BudgetScope(StrEnum):
    # Every Linear outside the LLMTemplate excludes, including fixed-native ones.
    QUANTIZABLE = "quantizable"
    # Only the members of searchable Decision Units; fixed-native modules are outside the budget.
    SEARCHABLE = "searchable"


# Implemented in deployment_backends/; every value maps to a class in DEPLOYMENT_BACKENDS.
class DeploymentBackendName(StrEnum):
    NO_FUSION = "no_fusion"
    VLLM = "vllm"


class EvaluatorBackend(StrEnum):
    HF = "hf"
    VLLM = "vllm"


# Implemented in quality_metrics/; every value maps to a class in QUALITY_METRICS.
class QualityMetricName(StrEnum):
    PPL = "ppl"
    KL = "kl"
    GSM8K = "gsm8k"


# Implemented in selection_policies/; every value maps to a class in SELECTION_POLICIES.
class SelectionPolicyName(StrEnum):
    LOWEST_EFFECTIVE_BITS = "lowest_effective_bits"


@dataclass(frozen=True, slots=True)
class HardwareConfig(StrictSchema):
    target: HardwareTarget


@dataclass(frozen=True, slots=True)
class DeploymentBackendConfig(StrictSchema):
    name: DeploymentBackendName


def _validate_quantization_formats(formats: tuple[str, ...], field_name: str) -> None:
    if not formats:
        raise SchemaValidationError(f"{field_name} must not be empty.")
    if any(not scheme for scheme in formats):
        raise SchemaValidationError(f"{field_name} must not contain empty values.")
    if len(set(formats)) != len(formats):
        raise SchemaValidationError(f"{field_name} must not contain duplicates.")
    if set(formats) == {"native"}:
        raise SchemaValidationError(
            f"{field_name} must include at least one quantized scheme; native is always a candidate."
        )


@dataclass(frozen=True, slots=True)
class ModuleSearchSpaceConfig(StrictSchema):
    """Candidate schemes for the modules matched by ``module_name_patterns``, replacing the global set."""

    module_name_patterns: tuple[str, ...]
    quantization_formats: tuple[str, ...]
    # False keeps native as the scoring and cost reference but stops search from selecting it.
    allow_no_quant: bool = True

    def __post_init__(self) -> None:
        if not self.module_name_patterns:
            raise SchemaValidationError("module_search_spaces.module_name_patterns must not be empty.")
        if any(not pattern for pattern in self.module_name_patterns):
            raise SchemaValidationError("module_search_spaces.module_name_patterns must not contain empty values.")
        if len(set(self.module_name_patterns)) != len(self.module_name_patterns):
            raise SchemaValidationError("module_search_spaces.module_name_patterns must not contain duplicates.")
        _validate_quantization_formats(self.quantization_formats, "module_search_spaces.quantization_formats")
        if not self.allow_no_quant and "native" in self.quantization_formats:
            raise SchemaValidationError(
                "module_search_spaces lists native in quantization_formats but sets allow_no_quant to false; "
                "remove native or allow it."
            )


@dataclass(frozen=True, slots=True)
class DecisionSpaceConfig(StrictSchema):
    exclude_patterns: tuple[str, ...] = ()
    # Candidate schemes; None searches the hardware default set. native is always a candidate, listed or not.
    # With module_search_spaces, this is the set of the modules no rule matches.
    quantization_formats: tuple[str, ...] | None = None
    module_search_spaces: tuple[ModuleSearchSpaceConfig, ...] | None = None

    def __post_init__(self) -> None:
        if any(not pattern for pattern in self.exclude_patterns):
            raise SchemaValidationError("exclude_patterns must not contain empty values.")
        if len(set(self.exclude_patterns)) != len(self.exclude_patterns):
            raise SchemaValidationError("exclude_patterns must not contain duplicates.")
        if self.quantization_formats is not None:
            if not self.quantization_formats:
                raise SchemaValidationError(
                    "decision_space.quantization_formats must not be empty; omit it to use the hardware default."
                )
            _validate_quantization_formats(self.quantization_formats, "decision_space.quantization_formats")
        if self.module_search_spaces is not None:
            if not self.module_search_spaces:
                raise SchemaValidationError("decision_space.module_search_spaces must not be empty; omit it instead.")
            patterns = [pattern for space in self.module_search_spaces for pattern in space.module_name_patterns]
            repeated = sorted({pattern for pattern in patterns if patterns.count(pattern) > 1})
            if repeated:
                raise SchemaValidationError(
                    f"module_search_spaces patterns must appear in only one rule; repeated: {repeated}."
                )


@dataclass(frozen=True, slots=True)
class SensitivityProfileConfig(StrictSchema):
    # Exactly one method per profile; scores from different methods are not comparable or additive.
    method: SensitivityMethod
    # Calibration sequences per forward/backward pass of data-driven methods (``output_fisher``). A larger batch
    # amortizes the per-pass work (weight QDQ of every unit) at the cost of activation memory.
    batch_size: int = 1

    def __post_init__(self) -> None:
        if isinstance(self.batch_size, bool) or not isinstance(self.batch_size, int) or self.batch_size < 1:
            raise SchemaValidationError("sensitivity_profile.batch_size must be a positive integer.")


@dataclass(frozen=True, slots=True)
class CalibrationConfig(StrictSchema):
    dataset: str
    num_samples: int
    max_length: int
    batch_size: int
    revision: str | None = None
    # Give the routed experts of one MoE layer one static input scale per projection after calibration (Quark's
    # ``QConfig.sync_moe_expert_input_amax``, off by default as in Quark). Only the HF evaluator needs it: set it
    # when routed experts may get a static input scheme (``fp8``, ``mxfp4_fp8``) and the deployment backend shares
    # that scale per layer (``vllm``; ``MixedPrecisionStrategy`` rejects it with any other deployment backend). The
    # planner does not check the evaluator or the schemes. The vLLM evaluator already shares the scale.
    sync_moe_expert_input_amax: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.sync_moe_expert_input_amax, bool):
            raise SchemaValidationError("Calibration sync_moe_expert_input_amax must be a boolean.")
        if self.dataset != "pileval":
            raise SchemaValidationError("MVP calibration dataset must be 'pileval'.")
        if self.revision == "":
            raise SchemaValidationError("Calibration revision must not be empty.")
        if not 1 <= self.num_samples <= 128:
            raise SchemaValidationError("Calibration num_samples must be between 1 and 128.")
        if not 1 <= self.max_length <= 2048:
            raise SchemaValidationError("Calibration max_length must be between 1 and 2048.")
        if self.batch_size != 1:
            raise SchemaValidationError("MVP calibration batch_size must be 1.")


@dataclass(frozen=True, slots=True)
class BudgetConfig(StrictSchema):
    metric: str
    value: float
    scope: BudgetScope

    def __post_init__(self) -> None:
        if self.metric != "effective_bits":
            raise SchemaValidationError("MVP budget must use effective_bits.")
        if not math.isfinite(self.value) or self.value <= 0:
            raise SchemaValidationError("Budget value must be finite and positive.")


@dataclass(frozen=True, slots=True)
class DiversityConfig(StrictSchema):
    high_impact_fraction: float = 0.3
    min_high_impact_differences: int = 1

    def __post_init__(self) -> None:
        if not math.isfinite(self.high_impact_fraction) or not 0.0 < self.high_impact_fraction <= 1.0:
            raise SchemaValidationError("high_impact_fraction must be finite and in (0, 1].")
        if self.min_high_impact_differences <= 0:
            raise SchemaValidationError("min_high_impact_differences must be positive.")


@dataclass(frozen=True, slots=True)
class SearchConfig(StrictSchema):
    granularity: SearchGranularity
    algorithm: SearchAlgorithm
    budget: BudgetConfig
    num_candidates: int
    diversity: DiversityConfig = field(default_factory=DiversityConfig)

    def __post_init__(self) -> None:
        if not 1 <= self.num_candidates <= 20:
            raise SchemaValidationError("num_candidates must be between 1 and 20.")


@dataclass(frozen=True, slots=True)
class EvalTokensConfig(StrictSchema):
    """The Wikitext-2 next-token manifest shared by token-level quality metrics (``ppl``, ``kl``)."""

    dataset: str
    num_chunks: int
    max_length: int
    revision: str | None = None

    def __post_init__(self) -> None:
        if self.dataset != "wikitext2":
            raise SchemaValidationError("plan_selection.eval_tokens.dataset must be 'wikitext2'.")
        if self.revision == "":
            raise SchemaValidationError("eval_tokens revision must not be empty.")
        if not 1 <= self.num_chunks <= 32:
            raise SchemaValidationError("eval_tokens num_chunks must be between 1 and 32.")
        if self.max_length != 2048:
            raise SchemaValidationError("eval_tokens max_length must be 2048.")


@dataclass(frozen=True, slots=True)
class QualityMetricConfig(StrictSchema):
    """One quality gate: a registered metric, its gate, and the metric's own options."""

    name: QualityMetricName
    # Gate on the metric's degradation against the unquantized baseline; units depend on the metric.
    max_degradation: float
    # Validated by the metric's ``options_schema`` in ``quality_metrics/``.
    options: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not math.isfinite(self.max_degradation) or self.max_degradation < 0:
            raise SchemaValidationError("max_degradation must be finite and non-negative.")
        # Imported here because quality_metrics imports this module.
        from .quality_metrics import QUALITY_METRICS

        QUALITY_METRICS[self.name].parse_options(self.options)


@dataclass(frozen=True, slots=True)
class EvaluatorConfig(StrictSchema):
    backend: EvaluatorBackend


@dataclass(frozen=True, slots=True)
class PlanSelectionConfig(StrictSchema):
    evaluator: EvaluatorConfig
    eval_tokens: EvalTokensConfig
    # Every gate must pass; the selection policy breaks ties by the first metric.
    quality_metrics: tuple[QualityMetricConfig, ...]
    selection_policy: SelectionPolicyName

    def __post_init__(self) -> None:
        if not self.quality_metrics:
            raise SchemaValidationError("plan_selection.quality_metrics must not be empty.")
        names = [metric.name for metric in self.quality_metrics]
        if len(set(names)) != len(names):
            raise SchemaValidationError("plan_selection.quality_metrics must not repeat a metric.")
        # Imported here because evaluators imports this module.
        from .quality_metrics import QUALITY_METRICS, missing_capabilities

        for metric in self.quality_metrics:
            missing = missing_capabilities(QUALITY_METRICS[metric.name], self.evaluator.backend)
            if missing:
                raise SchemaValidationError(
                    f"Quality metric {metric.name.value!r} needs {sorted(capability.value for capability in missing)}, which the "
                    f"{self.evaluator.backend.value!r} evaluator does not provide."
                )


@dataclass(frozen=True, slots=True)
class OutputConfig(StrictSchema):
    dir: str

    def __post_init__(self) -> None:
        if not self.dir:
            raise SchemaValidationError("output.dir must not be empty.")


@dataclass(frozen=True, slots=True)
class MixedPrecisionStrategy(StrictSchema):
    schema_version: int
    hardware: HardwareConfig
    deployment_backend: DeploymentBackendConfig
    decision_space: DecisionSpaceConfig
    sensitivity_profile: SensitivityProfileConfig
    calibration: CalibrationConfig
    search: SearchConfig
    plan_selection: PlanSelectionConfig
    output: OutputConfig
    seed: int

    def __post_init__(self) -> None:
        if self.schema_version != 2:
            raise SchemaValidationError(f"Unsupported strategy schema version: {self.schema_version}.")
        if isinstance(self.seed, bool) or not 1 <= self.seed <= 2_147_483_647:
            raise SchemaValidationError("seed must be an integer between 1 and 2147483647.")
        # Quark syncs by name across all routed experts of a layer, whatever scheme each got. Only the vllm backend
        # puts them in one Decision Unit (one scheme) and deploys one input scale per layer; with no_fusion the sync
        # would merge scales of experts with different schemes and models no deployment.
        if (
            self.calibration.sync_moe_expert_input_amax
            and self.deployment_backend.name is not DeploymentBackendName.VLLM
        ):
            raise SchemaValidationError(
                "calibration.sync_moe_expert_input_amax requires deployment_backend.name 'vllm', whose FusedMoE "
                f"shares one input scale per MoE layer; got {self.deployment_backend.name.value!r}."
            )
        # Imported here because hardware_capability imports HardwareTarget from this module.
        from .hardware_capability import validate_requested_schemes

        if self.decision_space.quantization_formats is not None:
            validate_requested_schemes(self.hardware.target, self.decision_space.quantization_formats)
        for space in self.decision_space.module_search_spaces or ():
            validate_requested_schemes(self.hardware.target, space.quantization_formats)

    @classmethod
    def load(cls, path: str | Path) -> MixedPrecisionStrategy:
        return cls.from_dict(load_json_object(path))

    def save(self, path: str | Path) -> None:
        atomic_write_json(path, self.to_dict())


__all__ = ["MixedPrecisionStrategy"]
