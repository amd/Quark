#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from __future__ import annotations

from pathlib import Path

import pytest

from quark.experimental.torch.mixed_precision_planner import MixedPrecisionStrategy
from quark.experimental.torch.mixed_precision_planner.errors import SchemaValidationError
from quark.experimental.torch.mixed_precision_planner.mixed_precision_strategy import (
    BudgetConfig,
    BudgetScope,
    CalibrationConfig,
    DecisionSpaceConfig,
    DiversityConfig,
    EvalTokensConfig,
    OutputConfig,
    PlanSelectionConfig,
    QualityMetricConfig,
    QualityMetricName,
)


def strategy_dict() -> dict[str, object]:
    return {
        "schema_version": 2,
        "hardware": {"target": "mi355"},
        "deployment_backend": {"name": "no_fusion"},
        "decision_space": {"exclude_patterns": []},
        "sensitivity_profile": {"method": "weight_mse"},
        "calibration": {
            "dataset": "pileval",
            "num_samples": 16,
            "max_length": 512,
            "batch_size": 1,
        },
        "search": {
            "granularity": "fine",
            "algorithm": "linear_programming",
            "budget": {
                "metric": "effective_bits",
                "value": 8.5,
                "scope": "quantizable",
            },
            "num_candidates": 5,
        },
        "plan_selection": {
            "evaluator": {"backend": "hf"},
            "eval_tokens": {"dataset": "wikitext2", "num_chunks": 1, "max_length": 2048},
            "quality_metrics": [{"name": "ppl", "max_degradation": 0.02}],
            "selection_policy": "lowest_effective_bits",
        },
        "output": {"dir": "./run"},
        "seed": 42,
    }


def test_strategy_round_trip(tmp_path: Path) -> None:
    strategy = MixedPrecisionStrategy.from_dict(strategy_dict())
    assert strategy.search.diversity == DiversityConfig()
    path = tmp_path / "strategy.json"
    strategy.save(path)
    assert MixedPrecisionStrategy.load(path) == strategy


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("hardware", "target"), "mi300"),
        (("deployment_backend", "name"), "other"),
        (("sensitivity_profile", "method"), "prior"),
        (("sensitivity_profile", "method"), ["weight_mse"]),
        (("calibration", "dataset"), "wikitext2"),
        (("search", "granularity"), "coarse"),
        (("search", "algorithm"), "enumeration"),
        (("search", "num_candidates"), 0),
        (("plan_selection", "selection_policy"), "best_quality"),
    ],
)
def test_strategy_rejects_unsupported_values(path: tuple[str, str], value: object) -> None:
    data = strategy_dict()
    section = data[path[0]]
    assert isinstance(section, dict)
    section[path[1]] = value
    with pytest.raises(SchemaValidationError):
        MixedPrecisionStrategy.from_dict(data)


def test_strategy_rejects_unknown_field_and_version() -> None:
    data = strategy_dict()
    data["unknown"] = True
    with pytest.raises(SchemaValidationError, match="unknown fields"):
        MixedPrecisionStrategy.from_dict(data)

    data = strategy_dict()
    data["schema_version"] = 1
    with pytest.raises(SchemaValidationError):
        MixedPrecisionStrategy.from_dict(data)

    for invalid_seed in (-1, 0, 2_147_483_648):
        data = strategy_dict()
        data["seed"] = invalid_seed
        with pytest.raises(SchemaValidationError, match="seed"):
            MixedPrecisionStrategy.from_dict(data)


def test_strategy_keeps_deployment_and_evaluator_backends_independent() -> None:
    data = strategy_dict()
    deployment = data["deployment_backend"]
    plan_selection = data["plan_selection"]
    assert isinstance(deployment, dict) and isinstance(plan_selection, dict)
    plan_selection["evaluator"] = {"backend": "vllm"}
    strategy = MixedPrecisionStrategy.from_dict(data)
    assert strategy.deployment_backend.name.value == "no_fusion"
    assert strategy.plan_selection.evaluator.backend.value == "vllm"

    deployment["name"] = "vllm"
    plan_selection["evaluator"] = {"backend": "hf"}
    strategy = MixedPrecisionStrategy.from_dict(data)
    assert strategy.deployment_backend.name.value == "vllm"
    assert strategy.plan_selection.evaluator.backend.value == "hf"

    plan_selection["evaluator"] = {"backend": "hf", "protocol": "token_ppl_v1"}
    with pytest.raises(SchemaValidationError, match="unknown fields"):
        MixedPrecisionStrategy.from_dict(data)


def test_strategy_quality_metrics() -> None:
    data = strategy_dict()
    plan_selection = data["plan_selection"]
    assert isinstance(plan_selection, dict)
    plan_selection["quality_metrics"] = [
        {"name": "ppl", "max_degradation": 0.02},
        {"name": "kl", "max_degradation": 0.05},
    ]
    strategy = MixedPrecisionStrategy.from_dict(data)
    assert [metric.name for metric in strategy.plan_selection.quality_metrics] == [
        QualityMetricName.PPL,
        QualityMetricName.KL,
    ]

    invalid = [
        ([], "must not be empty"),
        ([{"name": "ppl", "max_degradation": 0.02}, {"name": "ppl", "max_degradation": 0.03}], "repeat"),
        ([{"name": "other", "max_degradation": 0.02}], "must be one of"),
        ([{"name": "ppl", "max_degradation": -0.1}], "max_degradation"),
        ([{"name": "ppl", "max_degradation": 0.1, "options": {"x": 1}}], "unknown fields"),
        ([{"name": "gsm8k", "max_degradation": 0.1, "options": {"num_questions": 10}}], "generate"),
    ]
    for metrics, match in invalid:
        plan_selection["quality_metrics"] = metrics
        with pytest.raises(SchemaValidationError, match=match):
            MixedPrecisionStrategy.from_dict(data)

    plan_selection["evaluator"] = {"backend": "vllm"}
    plan_selection["quality_metrics"] = [{"name": "kl", "max_degradation": 0.1}]
    with pytest.raises(SchemaValidationError, match="full_vocab_logits"):
        MixedPrecisionStrategy.from_dict(data)
    for options, match in (
        ({}, "missing"),
        ({"num_questions": 0}, "num_questions"),
        ({"num_questions": 10, "num_shots": 9}, "num_shots"),
        ({"num_questions": 10, "max_new_tokens": 0}, "max_new_tokens"),
        ({"num_questions": 10, "revision": ""}, "revision"),
    ):
        plan_selection["quality_metrics"] = [{"name": "gsm8k", "max_degradation": 0.1, "options": options}]
        with pytest.raises(SchemaValidationError, match=match):
            MixedPrecisionStrategy.from_dict(data)
    plan_selection["quality_metrics"] = [
        {"name": "ppl", "max_degradation": 0.02},
        {"name": "gsm8k", "max_degradation": 0.03, "options": {"num_questions": 250}},
    ]
    strategy = MixedPrecisionStrategy.from_dict(data)
    assert strategy.plan_selection.quality_metrics[1].options == {"num_questions": 250}


def test_strategy_component_validation() -> None:
    invalid_factories = [
        lambda: DecisionSpaceConfig(("",)),
        lambda: DecisionSpaceConfig(("x", "x")),
        lambda: DecisionSpaceConfig(quantization_formats=()),
        lambda: DecisionSpaceConfig(quantization_formats=("",)),
        lambda: DecisionSpaceConfig(quantization_formats=("fp8", "fp8")),
        lambda: DecisionSpaceConfig(quantization_formats=("native",)),
        lambda: CalibrationConfig("other", 1, 16, 1),
        lambda: CalibrationConfig("pileval", 0, 16, 1),
        lambda: CalibrationConfig("pileval", 1, 0, 1),
        lambda: CalibrationConfig("pileval", 1, 16, 2),
        lambda: CalibrationConfig("pileval", 1, 16, 1, ""),
        lambda: BudgetConfig("other", 1.0, BudgetScope.QUANTIZABLE),
        lambda: BudgetConfig("effective_bits", 0.0, BudgetScope.QUANTIZABLE),
        lambda: BudgetConfig.from_dict({"metric": "effective_bits", "value": 1.0, "scope": "other"}),
        lambda: DiversityConfig(0.0, 1),
        lambda: DiversityConfig(1.01, 1),
        lambda: DiversityConfig(0.3, 0),
        lambda: EvalTokensConfig("other", 1, 2048),
        lambda: EvalTokensConfig("wikitext2", 0, 2048),
        lambda: EvalTokensConfig("wikitext2", 33, 2048),
        lambda: EvalTokensConfig("wikitext2", 1, 1024),
        lambda: EvalTokensConfig("wikitext2", 1, 2048, ""),
        lambda: QualityMetricConfig(QualityMetricName.PPL, float("nan")),
        lambda: PlanSelectionConfig.from_dict(
            {
                "evaluator": {"backend": "hf"},
                "eval_tokens": {"dataset": "wikitext2", "num_chunks": 1, "max_length": 2048},
                "quality_metrics": [{"name": "ppl", "max_degradation": 0.02}],
                "selection_policy": "other",
            }
        ),
        lambda: OutputConfig(""),
    ]
    for factory in invalid_factories:
        with pytest.raises(SchemaValidationError):
            factory()


def test_strategy_schemes_default_to_the_hardware_set(tmp_path: Path) -> None:
    strategy = MixedPrecisionStrategy.from_dict(strategy_dict())
    assert strategy.decision_space.quantization_formats is None

    data = strategy_dict()
    data["decision_space"] = {"exclude_patterns": [], "quantization_formats": None}
    assert MixedPrecisionStrategy.from_dict(data) == strategy

    data["decision_space"] = {"exclude_patterns": [], "quantization_formats": ["ptpc_fp8", "fp8"]}
    selected = MixedPrecisionStrategy.from_dict(data)
    # The strategy keeps the user's order; the Decision Space canonicalizes it.
    assert selected.decision_space.quantization_formats == ("ptpc_fp8", "fp8")
    path = tmp_path / "strategy.json"
    selected.save(path)
    assert MixedPrecisionStrategy.load(path) == selected

    # native is always a candidate, so listing it is accepted.
    data["decision_space"] = {"exclude_patterns": [], "quantization_formats": ["native", "fp8"]}
    assert MixedPrecisionStrategy.from_dict(data).decision_space.quantization_formats == ("native", "fp8")


@pytest.mark.parametrize(
    ("schemes", "message"),
    [
        ([], "must not be empty; omit it"),
        ([""], "empty values"),
        (["fp8", "fp8"], "duplicates"),
        (["native"], "at least one quantized scheme"),
        (["fp8", "mxfp_4"], r"\['mxfp_4'\] are not supported on mi355; allowed: native, fp8, ptpc_fp8"),
        (["nvfp4"], "not supported on mi355"),
    ],
)
def test_strategy_rejects_invalid_schemes(schemes: list[str], message: str) -> None:
    data = strategy_dict()
    data["decision_space"] = {"exclude_patterns": [], "quantization_formats": schemes}
    with pytest.raises(SchemaValidationError, match=message):
        MixedPrecisionStrategy.from_dict(data)


def test_every_extension_point_value_is_registered() -> None:
    from quark.experimental.torch.mixed_precision_planner.deployment_backends import DEPLOYMENT_BACKENDS
    from quark.experimental.torch.mixed_precision_planner.evaluators import EVALUATOR_CAPABILITIES
    from quark.experimental.torch.mixed_precision_planner.mixed_precision_strategy import (
        DeploymentBackendName,
        EvaluatorBackend,
        SearchAlgorithm,
        SelectionPolicyName,
        SensitivityMethod,
    )
    from quark.experimental.torch.mixed_precision_planner.quality_metrics import QUALITY_METRICS
    from quark.experimental.torch.mixed_precision_planner.search_algorithms import SEARCH_ALGORITHMS
    from quark.experimental.torch.mixed_precision_planner.selection_policies import SELECTION_POLICIES
    from quark.experimental.torch.mixed_precision_planner.sensitivity_methods import SENSITIVITY_METHODS

    for enum, registry in (
        (DeploymentBackendName, DEPLOYMENT_BACKENDS),
        (SensitivityMethod, SENSITIVITY_METHODS),
        (SearchAlgorithm, SEARCH_ALGORITHMS),
        (QualityMetricName, QUALITY_METRICS),
        (SelectionPolicyName, SELECTION_POLICIES),
    ):
        assert set(registry) == set(enum)
        assert all(getattr(registry[value], "name", value) == value for value in enum)
    assert set(EVALUATOR_CAPABILITIES) == {backend.value for backend in EvaluatorBackend}
