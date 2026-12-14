#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from __future__ import annotations

import copy
import json
import math
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn

import quark.experimental.torch.mixed_precision_planner.data as planner_data
import quark.experimental.torch.mixed_precision_planner.evaluators.hf as hf_evaluator
import quark.experimental.torch.mixed_precision_planner.plan_selection as plan_selection
from quark.experimental.torch.mixed_precision_planner import (
    Candidates,
    MixedPrecisionPlan,
    MixedPrecisionStrategy,
    TokenDataset,
)
from quark.experimental.torch.mixed_precision_planner._artifact import Artifact
from quark.experimental.torch.mixed_precision_planner.data import (
    PromptDataset,
    TokenPurpose,
    materialize_calibration_tokens,
    materialize_eval_tokens,
)
from quark.experimental.torch.mixed_precision_planner.decision_space import build_decision_space
from quark.experimental.torch.mixed_precision_planner.errors import (
    ArtifactCompatibilityError,
    CandidateEvaluationError,
    EvaluatorStateError,
    NoCandidatePassedError,
    PlanSelectionError,
    SchemaValidationError,
)
from quark.experimental.torch.mixed_precision_planner.evaluators.base import (
    EVALUATOR_CAPABILITIES,
    AppliedCandidate,
    EvaluatorDescriptor,
    RuntimeQConfigAudit,
)
from quark.experimental.torch.mixed_precision_planner.evaluators.hf import (
    FreshModelEvaluator,
    HfMetricRuntime,
    prepend_model,
)
from quark.experimental.torch.mixed_precision_planner.kl_divergence import position_kl
from quark.experimental.torch.mixed_precision_planner.mixed_precision_plan import (
    CandidateEvaluation,
    CandidateEvaluationStatus,
)
from quark.experimental.torch.mixed_precision_planner.mixed_precision_strategy import (
    EvaluatorBackend,
    QualityMetricConfig,
    QualityMetricName,
)
from quark.experimental.torch.mixed_precision_planner.plan_selection import select_best_plan_with_evaluator
from quark.experimental.torch.mixed_precision_planner.qconfig_builder import qconfig_semantic_hash
from quark.experimental.torch.mixed_precision_planner.quality_metrics import (
    Gsm8kMetric,
    KlMetric,
    MetricInputs,
    MetricResult,
    measure_ppl,
)
from quark.experimental.torch.mixed_precision_planner.search_algorithms.linear_programming import search_candidates
from quark.experimental.torch.mixed_precision_planner.sensitivity_profile import build_sensitivity_profile

_TEST_TOKENIZER_FINGERPRINT = "sha256:test-tokenizer"
_PPL_TOKEN_COUNT = 2047


def measure_hf_ppl(model: nn.Module, tokens: TokenDataset, device: str) -> MetricResult:
    return measure_ppl(HfMetricRuntime(model, device), tokens)


def select_best_plan(
    model_factory: Any,
    space: Any,
    candidates: Any,
    strategy: MixedPrecisionStrategy,
    calibration: TokenDataset,
    ppl: TokenDataset,
    *,
    device: str,
) -> MixedPrecisionPlan:
    """Select a plan with fresh HF models, like ``MixedPrecisionPlanner.select_best_plan``."""
    evaluator = FreshModelEvaluator(
        model_factory,
        space,
        candidates.payload.model_state_fingerprint,
        candidates.payload.model_behavior_fingerprint,
        device=device,
    )
    return select_best_plan_with_evaluator(evaluator, space, candidates, strategy, calibration, ppl)


def logprobs_for(ppl_value: float) -> list[list[float]]:
    """Per-token logprobs of the one test PPL sequence whose PPL is ``ppl_value``."""
    return [[-math.log(ppl_value)] * _PPL_TOKEN_COUNT]


class ConstantRuntime:
    def __init__(self, ppl_value: float, token_count: int = _PPL_TOKEN_COUNT) -> None:
        self._ppl_value = ppl_value
        self._token_count = token_count

    def prompt_logprobs(self, sequences: tuple[tuple[int, ...], ...]) -> list[list[float]]:
        return [[-math.log(self._ppl_value)] * self._token_count for _ in sequences]


def ppl_result(ppl_value: float, count: int = _PPL_TOKEN_COUNT) -> MetricResult:
    nll_sum = math.log(ppl_value) * count
    return MetricResult(
        metric="ppl", version=1, value=math.exp(nll_sum / count), count=count, details={"nll_sum": nll_sum}
    )


class TinyLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = nn.Linear(32, 32, bias=False)
        self.k_proj = nn.Linear(32, 32, bias=False)


class TinyCausalQwen3(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(model_type="qwen3")
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(16, 32)
        self.model.layers = nn.ModuleList([TinyLayer()])
        self.lm_head = nn.Linear(32, 16, bias=False)
        self.to(dtype=torch.bfloat16)

    def forward(self, input_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        hidden = self.model.embed_tokens(input_ids)
        layer = self.model.layers[0]
        hidden = torch.tanh(layer.q_proj(hidden) + layer.k_proj(hidden))
        return {"logits": self.lm_head(hidden)}


class UniformModel(nn.Module):
    def forward(self, input_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"logits": torch.zeros((*input_ids.shape, 4), device=input_ids.device)}


def make_strategy(
    *,
    budget: float = 8.5,
    num_candidates: int = 1,
    max_degradation: float = 10.0,
    quality_metrics: list[dict[str, Any]] | None = None,
) -> MixedPrecisionStrategy:
    return MixedPrecisionStrategy.from_dict(
        {
            "schema_version": 2,
            "hardware": {"target": "mi355"},
            "deployment_backend": {"name": "no_fusion"},
            "decision_space": {"exclude_patterns": []},
            "sensitivity_profile": {"method": "weight_mse"},
            "calibration": {
                "dataset": "pileval",
                "num_samples": 2,
                "max_length": 8,
                "batch_size": 1,
            },
            "search": {
                "granularity": "fine",
                "algorithm": "linear_programming",
                "budget": {"metric": "effective_bits", "value": budget, "scope": "quantizable"},
                "num_candidates": num_candidates,
            },
            "plan_selection": {
                "evaluator": {"backend": "hf"},
                "eval_tokens": {"dataset": "wikitext2", "num_chunks": 1, "max_length": 2048},
                "quality_metrics": quality_metrics or [{"name": "ppl", "max_degradation": max_degradation}],
                "selection_policy": "lowest_effective_bits",
            },
            "output": {"dir": "./run"},
            "seed": 42,
        }
    )


def make_tokens() -> tuple[TokenDataset, TokenDataset]:
    calibration = TokenDataset.create(
        purpose=TokenPurpose.CALIBRATION,
        dataset="mit-han-lab/pile-val-backup",
        split="validation",
        revision=None,
        tokenizer_id="tiny",
        tokenizer_fingerprint=_TEST_TOKENIZER_FINGERPRINT,
        sampling_seed=42,
        sequences=(tuple(range(8)), tuple(range(8, 16))),
    )
    ppl = TokenDataset.create(
        purpose=TokenPurpose.EVAL,
        dataset="Salesforce/wikitext/wikitext-2-raw-v1",
        split="test",
        revision=None,
        tokenizer_id="tiny",
        tokenizer_fingerprint=_TEST_TOKENIZER_FINGERPRINT,
        sequences=(tuple(index % 16 for index in range(2048)),),
    )
    return calibration, ppl


def build_pipeline(
    strategy: MixedPrecisionStrategy | None = None,
) -> tuple[dict[str, torch.Tensor], object, object, TokenDataset, TokenDataset, MixedPrecisionStrategy]:
    torch.manual_seed(31)
    resolved_strategy = strategy or make_strategy()
    source = TinyCausalQwen3()
    state = copy.deepcopy(source.state_dict())
    space = build_decision_space(source, resolved_strategy)
    profile = build_sensitivity_profile(source, space, resolved_strategy)
    candidates = search_candidates(space, profile, resolved_strategy)
    calibration, ppl = make_tokens()
    return state, space, candidates, calibration, ppl, resolved_strategy


def test_token_dataset_round_trip_and_dataloader(tmp_path: Path) -> None:
    calibration, _ = make_tokens()
    path = tmp_path / "tokens.json"
    calibration.save(path)
    loaded = TokenDataset.load(path)
    assert loaded == calibration
    batch = next(iter(loaded.to_dataloader("cpu")))
    assert batch["input_ids"].shape == (1, 8)
    assert batch["input_ids"].dtype is torch.long

    with pytest.raises(SchemaValidationError, match="hash"):
        replace(calibration, token_hash="sha256:wrong")
    with pytest.raises(SchemaValidationError, match="hash"):
        replace(calibration, sampling_seed=43)
    with pytest.raises(SchemaValidationError, match="common length"):
        TokenDataset.create(
            purpose=TokenPurpose.CALIBRATION,
            dataset="dataset",
            split="split",
            revision=None,
            tokenizer_id="tokenizer",
            tokenizer_fingerprint=_TEST_TOKENIZER_FINGERPRINT,
            sequences=((1, 2), (1, 2, 3)),
        )


def test_token_dataset_and_materialization_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(SchemaValidationError, match="metadata"):
        TokenDataset.create(
            purpose=TokenPurpose.CALIBRATION,
            dataset="",
            split="validation",
            revision=None,
            tokenizer_id="tiny",
            tokenizer_fingerprint=_TEST_TOKENIZER_FINGERPRINT,
            sequences=((1, 2),),
        )
    with pytest.raises(SchemaValidationError, match="non-negative"):
        TokenDataset.create(
            purpose=TokenPurpose.CALIBRATION,
            dataset="dataset",
            split="validation",
            revision=None,
            tokenizer_id="tiny",
            tokenizer_fingerprint=_TEST_TOKENIZER_FINGERPRINT,
            sequences=((1, -1),),
        )
    with pytest.raises(SchemaValidationError, match="sampling seed"):
        TokenDataset.create(
            purpose=TokenPurpose.CALIBRATION,
            dataset="dataset",
            split="validation",
            revision=None,
            tokenizer_id="tiny",
            tokenizer_fingerprint=_TEST_TOKENIZER_FINGERPRINT,
            sequences=((1, 2),),
        )
    with pytest.raises(SchemaValidationError, match="unused sampling seed"):
        TokenDataset.create(
            purpose=TokenPurpose.EVAL,
            dataset="dataset",
            split="test",
            revision=None,
            tokenizer_id="tiny",
            tokenizer_fingerprint=_TEST_TOKENIZER_FINGERPRINT,
            sampling_seed=42,
            sequences=((1, 2),),
        )
    with pytest.raises(SchemaValidationError, match="non-negative integers"):
        TokenDataset.create(
            purpose=TokenPurpose.EVAL,
            dataset="dataset",
            split="test",
            revision=None,
            tokenizer_id="tiny",
            tokenizer_fingerprint=_TEST_TOKENIZER_FINGERPRINT,
            sequences=((1.5, 2),),  # type: ignore[arg-type]
        )
    with pytest.raises(SchemaValidationError, match="sampling seed"):
        TokenDataset.create(
            purpose=TokenPurpose.CALIBRATION,
            dataset="dataset",
            split="validation",
            revision=None,
            tokenizer_id="tiny",
            tokenizer_fingerprint=_TEST_TOKENIZER_FINGERPRINT,
            sampling_seed=True,  # type: ignore[arg-type]
            sequences=((1, 2),),
        )

    def missing_datasets(_name: str) -> object:
        raise ImportError

    monkeypatch.setattr(planner_data.importlib, "import_module", missing_datasets)
    with pytest.raises(PlanSelectionError, match="datasets"):
        planner_data._load_hf_dataset("dataset", None, "test", None)

    tokenizer = SimpleNamespace(eos_token_id=None, encode=lambda text, add_special_tokens=False: [1] * len(text))
    with pytest.raises(PlanSelectionError, match="required"):
        planner_data._materialize_sequences([{"text": ""}, {"text": "x"}], tokenizer, count=2, length=4)


def test_materialize_tokens_uses_fixed_dataset_splits(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeDataset(list[dict[str, str]]):
        def shuffle(self, seed: int) -> FakeDataset:
            assert seed == 42
            return self

    calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def load_dataset(*args: object, **kwargs: object) -> FakeDataset:
        calls.append((args, kwargs))
        return FakeDataset([{"text": "x" * 3000}])

    tokenizer = SimpleNamespace(eos_token_id=2, encode=lambda text, add_special_tokens=False: [1] * len(text))
    monkeypatch.setattr(
        planner_data.importlib, "import_module", lambda _name: SimpleNamespace(load_dataset=load_dataset)
    )
    strategy = make_strategy()
    strategy = replace(
        strategy,
        calibration=replace(strategy.calibration, revision="revision"),
        plan_selection=replace(
            strategy.plan_selection,
            eval_tokens=replace(strategy.plan_selection.eval_tokens, revision="revision"),
        ),
    )

    calibration = materialize_calibration_tokens(tokenizer, "tiny", strategy)
    ppl = materialize_eval_tokens(tokenizer, "tiny", strategy)
    assert len(calibration.sequences) == 2 and len(calibration.sequences[0]) == 8
    assert calibration.sampling_seed == strategy.seed
    assert calibration.revision == "revision"
    assert len(ppl.sequences) == 1 and len(ppl.sequences[0]) == 2048
    assert ppl.sampling_seed is None
    assert ppl.revision == "revision"
    assert calls[0][1]["split"] == "validation"
    assert calls[1][1]["split"] == "test"
    assert calls[0][1]["streaming"] is True
    assert calls[1][1]["streaming"] is True


def test_token_level_ppl_math() -> None:
    tokens = TokenDataset.create(
        purpose=TokenPurpose.EVAL,
        dataset="test",
        split="test",
        revision=None,
        tokenizer_id="test",
        tokenizer_fingerprint=_TEST_TOKENIZER_FINGERPRINT,
        sequences=((0, 1, 2, 3, 0),),
    )
    result = measure_hf_ppl(UniformModel(), tokens, "cpu")
    assert (result.metric, result.count) == ("ppl", 4)
    assert result.details["nll_sum"] == pytest.approx(4 * math.log(4))
    assert result.value == pytest.approx(4.0)


def test_ppl_validation_and_error_paths() -> None:
    with pytest.raises(SchemaValidationError, match="finite"):
        MetricResult("ppl", 1, math.inf, 1, {})
    with pytest.raises(SchemaValidationError, match="count must be positive"):
        MetricResult("ppl", 1, 1.0, 0, {})
    with pytest.raises(SchemaValidationError, match="details"):
        MetricResult("ppl", 1, 1.0, 1, {"nll_sum": math.nan})
    with pytest.raises(SchemaValidationError, match="positive version"):
        MetricResult("ppl", 0, 1.0, 1, {})

    calibration, _ = make_tokens()
    with pytest.raises(PlanSelectionError, match="eval token"):
        measure_hf_ppl(UniformModel(), calibration, "cpu")

    tokens = TokenDataset.create(
        purpose=TokenPurpose.EVAL,
        dataset="test",
        split="test",
        revision=None,
        tokenizer_id="test",
        tokenizer_fingerprint=_TEST_TOKENIZER_FINGERPRINT,
        sequences=((0, 1),),
    )

    class AttrModel(nn.Module):
        def forward(self, input_ids: torch.Tensor) -> object:
            return SimpleNamespace(logits=torch.zeros((*input_ids.shape, 2)))

    assert measure_hf_ppl(AttrModel(), tokens, "cpu").value == pytest.approx(2.0)

    class MissingLogits(nn.Module):
        def forward(self, input_ids: torch.Tensor) -> object:
            return object()

    with pytest.raises(PlanSelectionError, match="logits"):
        measure_hf_ppl(MissingLogits(), tokens, "cpu")

    class BadShape(nn.Module):
        def forward(self, input_ids: torch.Tensor) -> dict[str, torch.Tensor]:
            return {"logits": torch.zeros((1, 2))}

    with pytest.raises(PlanSelectionError, match="shape"):
        measure_hf_ppl(BadShape(), tokens, "cpu")

    class OverflowModel(nn.Module):
        def forward(self, input_ids: torch.Tensor) -> dict[str, torch.Tensor]:
            logits = torch.tensor([[[0.0, -1000.0], [0.0, -1000.0]]])
            return {"logits": logits}

    with pytest.raises(PlanSelectionError, match="overflowed"):
        measure_hf_ppl(OverflowModel(), tokens, "cpu")

    class NanModel(nn.Module):
        def forward(self, input_ids: torch.Tensor) -> dict[str, torch.Tensor]:
            return {"logits": torch.full((*input_ids.shape, 2), torch.nan)}

    with pytest.raises(PlanSelectionError, match="non-finite"):
        measure_hf_ppl(NanModel(), tokens, "cpu")


def test_full_candidate_evaluation_and_plan_round_trip(tmp_path: Path) -> None:
    torch.manual_seed(23)
    source = TinyCausalQwen3()
    source_state = copy.deepcopy(source.state_dict())
    strategy = make_strategy()
    space = build_decision_space(source, strategy)
    profile = build_sensitivity_profile(source, space, strategy)
    candidates = search_candidates(space, profile, strategy)
    calibration, ppl = make_tokens()
    created: list[int] = []
    created_models: list[nn.Module] = []

    def model_factory() -> nn.Module:
        model = TinyCausalQwen3()
        model.load_state_dict(source_state)
        created.append(id(model))
        created_models.append(model)
        return model

    plan = select_best_plan(
        model_factory,
        space,
        candidates,
        strategy,
        calibration,
        ppl,
        device="cpu",
    )
    assert len(created) == 2 and len(set(created)) == 2
    assert plan.payload.selected_candidate.candidate_id == candidates.payload.candidates[0].candidate_id
    assert plan.payload.evaluations[0].status is CandidateEvaluationStatus.SUCCEEDED
    assert plan.payload.calibration_token_hash == calibration.token_hash
    assert plan.payload.eval_token_hash == ppl.token_hash
    assert plan.artifact_id == plan.artifact.artifact_id

    path = tmp_path / "mixed_precision_plan.json"
    plan.save(path)
    assert MixedPrecisionPlan.load(path) == plan

    invalid_payloads = [
        ({"candidates_id": "bad"}, "candidates_id"),
        ({"quality_metrics": ()}, "at least one quality metric"),
        ({"baseline": ()}, "baseline does not match"),
        ({"prompt_hashes": {"gsm8k": "sha256:x"}}, "prompt hashes"),
        ({"calibration_token_hash": "bad"}, "token hashes"),
        ({"evaluations": plan.payload.evaluations + (plan.payload.evaluations[0],)}, "duplicate"),
        (
            {"selected_candidate": replace(plan.payload.selected_candidate, candidate_id="sha256:missing")},
            "successful evaluation",
        ),
    ]
    for changes, message in invalid_payloads:
        with pytest.raises(SchemaValidationError, match=message):
            replace(plan.payload, **changes)

    evaluation = plan.payload.evaluations[0]
    assert evaluation.metrics is not None and evaluation.runtime_audit is not None
    (baseline,) = plan.payload.baseline
    assert baseline.metric == "ppl" and baseline.count == _PPL_TOKEN_COUNT
    wrong_audit = replace(evaluation.runtime_audit, assignment_hash="sha256:wrong")
    with pytest.raises(SchemaValidationError, match="runtime audit"):
        replace(plan.payload, evaluations=(replace(evaluation, runtime_audit=wrong_audit),))
    (result,) = evaluation.metrics
    with pytest.raises(SchemaValidationError, match="differ from its baseline"):
        replace(plan.payload, evaluations=(replace(evaluation, metrics=(replace(result, count=result.count - 1),)),))
    with pytest.raises(SchemaValidationError, match="ppl degradation"):
        replace(plan.payload, evaluations=(replace(evaluation, degradations={"ppl": 0.123}),))
    failed_gate_evaluation = replace(
        evaluation, metrics=(replace(result, value=baseline.value * 2.0),), degradations={"ppl": 1.0}
    )
    with pytest.raises(SchemaValidationError, match="quality gate"):
        replace(
            plan.payload,
            evaluations=(failed_gate_evaluation,),
            quality_metrics=(replace(plan.payload.quality_metrics[0], max_degradation=0.5),),
        )


def test_prepend_model_reuses_profile_model_for_baseline() -> None:
    state, space, candidates, calibration, ppl, strategy = build_pipeline()
    profile_model = TinyCausalQwen3()
    profile_model.load_state_dict(state)
    loaded_models = 0

    def model_factory() -> nn.Module:
        nonlocal loaded_models
        loaded_models += 1
        model = TinyCausalQwen3()
        model.load_state_dict(state)
        return model

    selection_model_factory = prepend_model(profile_model, model_factory)
    del profile_model
    plan = select_best_plan(
        selection_model_factory,
        space,
        candidates,
        strategy,
        calibration,
        ppl,
        device="cpu",
    )

    assert loaded_models == len(candidates.payload.candidates)
    assert plan.payload.evaluations[0].status is CandidateEvaluationStatus.SUCCEEDED


def test_no_candidate_passes_quality_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(29)
    source = TinyCausalQwen3()
    state = copy.deepcopy(source.state_dict())
    strategy = make_strategy(max_degradation=0.0)
    space = build_decision_space(source, strategy)
    profile = build_sensitivity_profile(source, space, strategy)
    candidates = search_candidates(space, profile, strategy)
    calibration, ppl = make_tokens()
    results = iter([logprobs_for(1.0), logprobs_for(2.0)])

    monkeypatch.setattr(hf_evaluator, "token_logprobs", lambda *_args, **_kwargs: next(results))
    monkeypatch.setattr(
        hf_evaluator,
        "audit_qconfig",
        lambda _model, _space, candidate, qconfig: SimpleNamespace(
            resolved_quantized=(),
            resolved_native=(),
            assignment_hash=candidate.candidate_id,
            qconfig_hash=qconfig_semantic_hash(qconfig),
        ),
    )

    def factory() -> nn.Module:
        model = TinyCausalQwen3()
        model.load_state_dict(state)
        return model

    with pytest.raises(NoCandidatePassedError):
        select_best_plan(factory, space, candidates, strategy, calibration, ppl, device="cpu")


def test_plan_selection_input_validation() -> None:
    _, space, candidates, calibration, ppl, strategy = build_pipeline()

    with pytest.raises(PlanSelectionError, match="Calibration"):
        plan_selection.validate_plan_selection_inputs(
            space,
            candidates,
            strategy,
            TokenDataset.create(
                purpose=TokenPurpose.EVAL,
                dataset=calibration.dataset,
                split=calibration.split,
                revision=None,
                tokenizer_id="tiny",
                tokenizer_fingerprint=_TEST_TOKENIZER_FINGERPRINT,
                sequences=calibration.sequences,
            ),
            ppl,
        )
    with pytest.raises(PlanSelectionError, match="Eval token"):
        plan_selection.validate_plan_selection_inputs(space, candidates, strategy, calibration, calibration)
    with pytest.raises(PlanSelectionError, match="same tokenizer"):
        other_tokenizer = TokenDataset.create(
            purpose=TokenPurpose.EVAL,
            dataset=ppl.dataset,
            split=ppl.split,
            revision=None,
            tokenizer_id="other",
            tokenizer_fingerprint="sha256:other-tokenizer",
            sequences=ppl.sequences,
        )
        plan_selection.validate_plan_selection_inputs(space, candidates, strategy, calibration, other_tokenizer)
    wrong_dataset = TokenDataset.create(
        purpose=TokenPurpose.CALIBRATION,
        dataset="other",
        split="validation",
        revision=None,
        tokenizer_id=calibration.tokenizer_id,
        tokenizer_fingerprint=calibration.tokenizer_fingerprint,
        sampling_seed=calibration.sampling_seed,
        sequences=calibration.sequences,
    )
    with pytest.raises(PlanSelectionError, match="Calibration"):
        plan_selection.validate_plan_selection_inputs(space, candidates, strategy, wrong_dataset, ppl)
    wrong_revision = TokenDataset.create(
        purpose=calibration.purpose,
        dataset=calibration.dataset,
        split=calibration.split,
        revision="other",
        tokenizer_id=calibration.tokenizer_id,
        tokenizer_fingerprint=calibration.tokenizer_fingerprint,
        sampling_seed=calibration.sampling_seed,
        sequences=calibration.sequences,
    )
    with pytest.raises(PlanSelectionError, match="Calibration"):
        planner_data.validate_token_datasets(wrong_revision, ppl, strategy)
    with pytest.raises(PlanSelectionError, match="Calibration"):
        planner_data.validate_token_datasets(calibration, ppl, replace(strategy, seed=43))
    changed_seed_calibration = TokenDataset.create(
        purpose=calibration.purpose,
        dataset=calibration.dataset,
        split=calibration.split,
        revision=calibration.revision,
        tokenizer_id=calibration.tokenizer_id,
        tokenizer_fingerprint=calibration.tokenizer_fingerprint,
        sampling_seed=43,
        sequences=calibration.sequences,
    )
    planner_data.validate_token_datasets(changed_seed_calibration, ppl, replace(strategy, seed=43))
    with pytest.raises(ArtifactCompatibilityError, match="inputs"):
        plan_selection.validate_plan_selection_inputs(
            space,
            candidates,
            make_strategy(budget=9.0),
            calibration,
            ppl,
        )
    with pytest.raises(ArtifactCompatibilityError, match="inputs"):
        plan_selection.validate_plan_selection_inputs(
            space,
            candidates,
            replace(strategy, seed=43),
            calibration,
            ppl,
        )

    with pytest.raises(SchemaValidationError, match="Artifact envelope"):
        replace(
            candidates,
            payload=replace(candidates.payload, decision_space_id="sha256:other"),
        )
    other_artifact = Artifact.create(
        "candidates",
        candidates.payload.to_dict(),
        model_fingerprint="other",
    )
    with pytest.raises(ArtifactCompatibilityError, match="model"):
        plan_selection.validate_plan_selection_inputs(
            space,
            replace(candidates, artifact=other_artifact),
            strategy,
            calibration,
            ppl,
        )


def test_plan_selection_rechecks_recorded_candidate_diversity() -> None:
    source = TinyCausalQwen3()
    strategy = make_strategy(budget=16.0, num_candidates=3)
    space = build_decision_space(source, strategy)
    profile = build_sensitivity_profile(source, space, strategy)
    candidates = search_candidates(space, profile, strategy)
    calibration, ppl = make_tokens()
    tampered_payload = replace(
        candidates.payload,
        diversity_unit_ids=tuple(unit.unit_id for unit in space.payload.decision_units),
        min_diversity_differences=2,
    )

    with pytest.raises(ArtifactCompatibilityError, match="high-impact diversity"):
        plan_selection.validate_plan_selection_inputs(
            space,
            Candidates.create(
                tampered_payload,
                decision_space=space,
                sensitivity_profile=profile,
                strategy=strategy,
            ),
            strategy,
            calibration,
            ppl,
        )


def test_plan_selection_baseline_and_factory_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    state, space, candidates, calibration, ppl, strategy = build_pipeline()

    with pytest.raises(PlanSelectionError, match="torch.nn.Module"):
        select_best_plan(lambda: object(), space, candidates, strategy, calibration, ppl, device="cpu")  # type: ignore[arg-type]

    def factory() -> nn.Module:
        model = TinyCausalQwen3()
        model.load_state_dict(state)
        return model

    monkeypatch.setattr(
        hf_evaluator, "token_logprobs", lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("boom"))
    )
    with pytest.raises(PlanSelectionError, match="Baseline evaluation failed"):
        select_best_plan(factory, space, candidates, strategy, calibration, ppl, device="cpu")

    monkeypatch.undo()
    with pytest.raises(PlanSelectionError, match="profiled checkpoint"):
        select_best_plan(TinyCausalQwen3, space, candidates, strategy, calibration, ppl, device="cpu")


def test_plan_selection_records_quantize_and_eval_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    state, space, candidates, calibration, ppl, strategy = build_pipeline()

    def factory() -> nn.Module:
        model = TinyCausalQwen3()
        model.load_state_dict(state)
        return model

    class FailingQuantizer:
        def __init__(self, _qconfig: object) -> None:
            pass

        def quantize_model(self, *_args: object, **_kwargs: object) -> nn.Module:
            raise RuntimeError("quantize failed")

    monkeypatch.setattr(hf_evaluator, "ModelQuantizer", FailingQuantizer)
    monkeypatch.setattr(hf_evaluator, "token_logprobs", lambda *_args, **_kwargs: logprobs_for(1.0))
    with pytest.raises(NoCandidatePassedError, match="quantize_error"):
        select_best_plan(factory, space, candidates, strategy, calibration, ppl, device="cpu")

    monkeypatch.undo()
    results: Any = iter([logprobs_for(1.0), RuntimeError("eval failed")])

    def evaluate(*_args: object, **_kwargs: object) -> list[list[float]]:
        result = next(results)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(hf_evaluator, "token_logprobs", evaluate)
    monkeypatch.setattr(
        hf_evaluator,
        "audit_qconfig",
        lambda _model, _space, candidate, qconfig: SimpleNamespace(
            resolved_quantized=(),
            resolved_native=(),
            assignment_hash=candidate.candidate_id,
            qconfig_hash=qconfig_semantic_hash(qconfig),
        ),
    )
    with pytest.raises(NoCandidatePassedError, match="eval_error"):
        select_best_plan(factory, space, candidates, strategy, calibration, ppl, device="cpu")


def test_injected_evaluator_rejects_bad_audit_and_closes() -> None:
    _, space, candidates, calibration, ppl, strategy = build_pipeline()
    close_calls = 0

    class BadAuditEvaluator:
        descriptor = EvaluatorDescriptor("hf", "metric_runtime_v1", 1, "test", {})
        capabilities = EVALUATOR_CAPABILITIES["hf"]

        @contextmanager
        def baseline(self) -> Iterator[ConstantRuntime]:
            yield ConstantRuntime(1.0)

        @contextmanager
        def candidate(
            self,
            _space: Any,
            _candidate: Any,
            qconfig: Any,
            calibration_tokens: TokenDataset,
        ) -> Iterator[AppliedCandidate]:
            qconfig_hash = qconfig_semantic_hash(qconfig)
            yield AppliedCandidate(
                runtime=ConstantRuntime(1.0),  # type: ignore[arg-type]
                qconfig_hash=qconfig_hash,
                runtime_audit=RuntimeQConfigAudit(
                    backend="hf",
                    assignment_hash="sha256:wrong-candidate",
                    runtime_qconfig_hash=qconfig_hash,
                    resolved_quantized=(),
                    resolved_native=(),
                    calibration_token_hash=calibration_tokens.token_hash,
                    calibrated_sequences=len(calibration_tokens.sequences),
                    calibrated_tokens=sum(len(sequence) for sequence in calibration_tokens.sequences),
                ),
            )

        def close(self) -> None:
            nonlocal close_calls
            close_calls += 1

    with pytest.raises(PlanSelectionError, match="runtime audit"):
        select_best_plan_with_evaluator(
            BadAuditEvaluator(),
            space,
            candidates,
            strategy,
            calibration,
            ppl,
        )
    assert close_calls == 1


def test_plan_selection_rejects_partial_ppl_measurements() -> None:
    _, space, candidates, calibration, ppl, strategy = build_pipeline()

    class PartialPplEvaluator:
        descriptor = EvaluatorDescriptor("hf", "metric_runtime_v1", 1, "test", {})
        capabilities = EVALUATOR_CAPABILITIES["hf"]

        @contextmanager
        def baseline(self) -> Iterator[ConstantRuntime]:
            yield ConstantRuntime(1.0, token_count=1)

        def candidate(self, *_args: object, **_kwargs: object) -> Any:
            raise AssertionError("candidate evaluation must not start")

        def close(self) -> None:
            pass

    with pytest.raises(
        PlanSelectionError, match="Baseline evaluation failed: Runtime scored 1 tokens of a 2048-token sequence"
    ):
        select_best_plan_with_evaluator(
            PartialPplEvaluator(),
            space,
            candidates,
            strategy,
            calibration,
            ppl,
        )


def test_plan_selection_rejects_reused_model_and_clears_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    state, space, candidates, calibration, ppl, strategy = build_pipeline()
    shared = TinyCausalQwen3()
    shared.load_state_dict(state)
    monkeypatch.setattr(hf_evaluator, "token_logprobs", lambda *_args, **_kwargs: logprobs_for(1.0))
    collected: list[bool] = []
    cleared: list[bool] = []
    monkeypatch.setattr(hf_evaluator.gc, "collect", lambda: collected.append(True))
    monkeypatch.setattr(hf_evaluator.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(hf_evaluator.torch.cuda, "empty_cache", lambda: cleared.append(True))

    with pytest.raises(PlanSelectionError, match="reused a model instance"):
        select_best_plan(lambda: shared, space, candidates, strategy, calibration, ppl, device="cpu")

    expected_cleanup_calls = len(candidates.payload.candidates) + 2
    assert len(collected) == expected_cleanup_calls
    assert len(cleared) == expected_cleanup_calls


def test_candidate_evaluation_schema_validation() -> None:
    with pytest.raises(SchemaValidationError, match="incomplete"):
        CandidateEvaluation(
            "sha256:candidate",
            CandidateEvaluationStatus.SUCCEEDED,
            None,
            None,
            None,
            None,
            None,
        )
    with pytest.raises(SchemaValidationError, match="only an error"):
        CandidateEvaluation(
            "sha256:candidate",
            CandidateEvaluationStatus.EVAL_ERROR,
            (ppl_result(1.0, 1),),
            {"ppl": 0.0},
            None,
            None,
            "error",
        )


class LogitsRuntime:
    def __init__(self, logits: torch.Tensor) -> None:
        self._logits = logits

    def full_vocab_logits(self, sequence: tuple[int, ...]) -> torch.Tensor:
        assert len(sequence) == self._logits.shape[0]
        return self._logits


def test_kl_metric_math() -> None:
    _, ppl = make_tokens()
    tokens = TokenDataset.create(
        purpose=TokenPurpose.EVAL,
        dataset=ppl.dataset,
        split=ppl.split,
        revision=None,
        tokenizer_id="tiny",
        tokenizer_fingerprint=_TEST_TOKENIZER_FINGERPRINT,
        sequences=((1, 2),),
    )
    inputs = MetricInputs(eval_tokens=tokens)
    metric = KlMetric(QualityMetricConfig(QualityMetricName.KL, 0.1))
    with pytest.raises(PlanSelectionError, match="baseline measured first"):
        metric.measure(LogitsRuntime(torch.zeros(2, 2)), inputs)
    baseline = metric.measure_baseline(LogitsRuntime(torch.zeros(2, 2)), inputs)
    assert baseline.value == 0.0 and baseline.count == 2

    same = metric.measure(LogitsRuntime(torch.zeros(2, 2)), inputs)
    assert same.value == pytest.approx(0.0, abs=1e-12)
    student = torch.tensor([[math.log(3.0), 0.0], [0.0, 0.0]])
    result = metric.measure(LogitsRuntime(student), inputs)
    # Position 0: KL((0.5, 0.5) || (0.75, 0.25)) = 0.5 * ln(4/3); position 1: 0.
    assert result.value == pytest.approx(0.25 * math.log(4.0 / 3.0), rel=1e-6)
    assert result.details["max_position_kl"] == pytest.approx(0.5 * math.log(4.0 / 3.0), rel=1e-6)
    assert KlMetric.degradation(baseline, result) == result.value
    with pytest.raises(CandidateEvaluationError, match="shape"):
        metric.measure(LogitsRuntime(torch.zeros(2, 3)), inputs)


def test_kl_metric_ignores_zero_probability_teacher_entries() -> None:
    _, ppl = make_tokens()
    tokens = TokenDataset.create(
        purpose=TokenPurpose.EVAL,
        dataset=ppl.dataset,
        split=ppl.split,
        revision=None,
        tokenizer_id="tiny",
        tokenizer_fingerprint=_TEST_TOKENIZER_FINGERPRINT,
        sequences=((1, 2),),
    )
    inputs = MetricInputs(eval_tokens=tokens)
    metric = KlMetric(QualityMetricConfig(QualityMetricName.KL, 0.1))
    # A masked vocabulary entry: -inf teacher logit, so 0 * -inf must count as 0, not NaN.
    teacher = torch.tensor([[0.0, 0.0, float("-inf")], [0.0, 0.0, float("-inf")]])
    metric.measure_baseline(LogitsRuntime(teacher), inputs)
    assert metric.measure(LogitsRuntime(teacher), inputs).value == pytest.approx(0.0, abs=1e-12)
    student = torch.tensor([[math.log(3.0), 0.0, 0.0], [0.0, 0.0, float("-inf")]])
    result = metric.measure(LogitsRuntime(student), inputs)
    # Position 0: KL((0.5, 0.5, 0) || (0.6, 0.2, 0.2)) = 0.5 * ln(0.5 / 0.6) + 0.5 * ln(0.5 / 0.2); position 1: 0.
    expected = 0.5 * (0.5 * math.log(0.5 / 0.6) + 0.5 * math.log(0.5 / 0.2))
    assert result.value == pytest.approx(expected, rel=1e-6)
    # The student giving zero probability where the teacher has mass is still an infinite KL.
    with pytest.raises(CandidateEvaluationError, match="non-finite"):
        metric.measure(LogitsRuntime(torch.tensor([[float("-inf"), 0.0, 0.0], [0.0, 0.0, 0.0]])), inputs)


def test_kl_keeps_close_small_kls_in_order() -> None:
    # Realistic vocabulary and BF16 teacher logits; FP32 log-softmax rounding is as large as these KLs.
    generator = torch.Generator().manual_seed(0)
    teacher = (3 * torch.randn(4, 151936, generator=generator)).to(torch.bfloat16)
    noise = torch.randn(4, 151936, generator=generator, dtype=torch.float64)

    def reference_kl(student: torch.Tensor) -> float:
        teacher_log_probs = teacher.double().log_softmax(-1)
        return float((teacher_log_probs.exp() * (teacher_log_probs - student.log_softmax(-1))).sum())

    closer = teacher.double() + 7.0e-4 * noise
    farther = teacher.double() + 7.5e-4 * noise
    expected = (reference_kl(closer), reference_kl(farther))
    actual = (float(position_kl(teacher, closer).sum()), float(position_kl(teacher, farther).sum()))

    assert 1e-7 < expected[0] < expected[1] < 1e-5
    assert actual[0] < actual[1]
    assert actual == pytest.approx(expected, rel=1e-9)


def test_ppl_and_kl_gates_on_fresh_hf_models(tmp_path: Path) -> None:
    metrics = [{"name": "ppl", "max_degradation": 10.0}, {"name": "kl", "max_degradation": 10.0}]
    state, space, candidates, calibration, ppl, strategy = build_pipeline(make_strategy(quality_metrics=metrics))

    def factory() -> nn.Module:
        model = TinyCausalQwen3()
        model.load_state_dict(state)
        return model

    plan = select_best_plan(factory, space, candidates, strategy, calibration, ppl, device="cpu")
    ppl_baseline, kl_baseline = plan.payload.baseline
    assert (ppl_baseline.metric, kl_baseline.metric) == ("ppl", "kl")
    assert kl_baseline.value == 0.0 and kl_baseline.count == 2048
    (evaluation,) = plan.payload.evaluations
    assert evaluation.degradations is not None and set(evaluation.degradations) == {"ppl", "kl"}
    assert evaluation.degradations["kl"] > 0.0
    path = tmp_path / "plan.json"
    plan.save(path)
    assert MixedPrecisionPlan.load(path) == plan

    strict = make_strategy(quality_metrics=[metrics[0], {"name": "kl", "max_degradation": 0.0}])
    with pytest.raises(NoCandidatePassedError, match="kl<=0.0"):
        select_best_plan(factory, space, candidates, strict, calibration, ppl, device="cpu")


def test_eval_tokens_start_with_the_tokenizer_bos(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        planner_data.importlib,
        "import_module",
        lambda _name: SimpleNamespace(load_dataset=lambda *_args, **_kwargs: [{"text": "x" * 5000}]),
    )
    tokenizer = SimpleNamespace(
        bos_token_id=7, eos_token_id=2, encode=lambda text, add_special_tokens=False: [1] * len(text)
    )
    tokens = materialize_eval_tokens(tokenizer, "tiny", make_strategy())
    assert tokens.prepended_token_id == 7
    assert tokens.sequences[0][:2] == (7, 1) and len(tokens.sequences[0]) == 2048
    with pytest.raises(SchemaValidationError, match="prepended token"):
        TokenDataset.create(
            purpose=TokenPurpose.EVAL,
            dataset=tokens.dataset,
            split=tokens.split,
            revision=None,
            tokenizer_id="tiny",
            tokenizer_fingerprint=_TEST_TOKENIZER_FINGERPRINT,
            prepended_token_id=8,
            sequences=tokens.sequences,
        )
    tokenizer.bos_token_id = None
    assert materialize_eval_tokens(tokenizer, "tiny", make_strategy()).sequences[0][0] == 1


def _gsm8k_rows(split: str) -> list[dict[str, str]]:
    if split == "train":
        return [{"question": f"Shot {index}?", "answer": f"Work. #### {index}"} for index in range(8)]
    return [{"question": "What is 2 + 2?", "answer": "2 + 2 = 4. #### 4"}, {"question": "1 + 6?", "answer": "#### 7"}]


class GenerationRuntime:
    def __init__(self, texts: list[str]) -> None:
        self.texts = texts
        self.calls: list[tuple[int, tuple[str, ...]]] = []

    def generate(
        self, prompts: tuple[tuple[int, ...], ...], *, max_new_tokens: int, stop: tuple[str, ...]
    ) -> list[str]:
        self.calls.append((max_new_tokens, stop))
        return self.texts[: len(prompts)]


def test_gsm8k_prompts_scoring_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        planner_data.importlib,
        "import_module",
        lambda _name: SimpleNamespace(load_dataset=lambda _path, _name, split, **_kwargs: _gsm8k_rows(split)),
    )
    tokenizer = SimpleNamespace(
        bos_token_id=9,
        eos_token_id=2,
        encode=lambda text, add_special_tokens=False: [ord(char) % 100 for char in text],
    )
    config = QualityMetricConfig(QualityMetricName.GSM8K, 0.1, {"num_questions": 2, "num_shots": 2})
    metric = Gsm8kMetric(config)
    prompts = metric.materialize_prompts(tokenizer, "tiny")
    monkeypatch.undo()  # import_module is patched process-wide; restore it before scoring imports anything.
    assert len(prompts.prompts) == 2 and all(prompt[0] == 9 for prompt in prompts.prompts)
    assert prompts.references == ("2 + 2 = 4. #### 4", "#### 7")
    assert prompts.options == {"num_questions": 2, "num_shots": 2, "prepended_token_id": 9}
    metric.validate_prompts(prompts, tokenizer_fingerprint=prompts.tokenizer_fingerprint)
    assert PromptDataset.from_dict(prompts.to_dict()) == prompts
    with pytest.raises(PlanSelectionError, match="current tokenizer"):
        metric.validate_prompts(prompts, tokenizer_fingerprint="sha256:other")
    other = Gsm8kMetric(QualityMetricConfig(QualityMetricName.GSM8K, 0.1, {"num_questions": 2, "num_shots": 3}))
    with pytest.raises(PlanSelectionError, match="regenerate"):
        other.validate_prompts(prompts)
    with pytest.raises(SchemaValidationError, match="hash"):
        replace(prompts, references=("#### 4", "#### 8"))

    _, ppl = make_tokens()
    inputs = MetricInputs(eval_tokens=ppl, prompts={"gsm8k": prompts})
    runtime = GenerationRuntime(["So 2 + 2 = 4.", "The answer is 8"])
    baseline = metric.measure_baseline(runtime, inputs)
    assert baseline.value == 0.5 and baseline.count == 2 and baseline.details == {"correct": 1.0, "invalid": 0.0}
    assert runtime.calls[0][0] == 256 and "Question:" in runtime.calls[0][1]
    worse = metric.measure(GenerationRuntime(["no idea", "7"]), inputs)
    assert worse.details == {"correct": 1.0, "invalid": 1.0}
    assert Gsm8kMetric.degradation(baseline, metric.measure(GenerationRuntime(["0", "0"]), inputs)) == 1.0
    with pytest.raises(PlanSelectionError, match="undefined"):
        Gsm8kMetric.degradation(replace(baseline, value=0.0), baseline)
    with pytest.raises(PlanSelectionError, match="prompt manifest"):
        metric.measure(runtime, MetricInputs(eval_tokens=ppl))

    gsm8k_strategy = replace(
        make_strategy(),
        plan_selection=replace(
            make_strategy().plan_selection,
            evaluator=replace(make_strategy().plan_selection.evaluator, backend=EvaluatorBackend.VLLM),
            quality_metrics=(config,),
        ),
    )
    plan_selection.validate_prompt_datasets(gsm8k_strategy, {"gsm8k": prompts})
    with pytest.raises(PlanSelectionError, match="needs its prompt manifest"):
        plan_selection.validate_prompt_datasets(gsm8k_strategy, {})
    with pytest.raises(PlanSelectionError, match="outside the Strategy"):
        plan_selection.validate_prompt_datasets(make_strategy(), {"gsm8k": prompts})


def test_hf_runtime_is_released_when_its_context_exits() -> None:
    state, space, candidates, calibration, ppl, _ = build_pipeline()

    def factory() -> nn.Module:
        model = TinyCausalQwen3()
        model.load_state_dict(state)
        return model

    evaluator = FreshModelEvaluator(
        factory,
        space,
        candidates.payload.model_state_fingerprint,
        candidates.payload.model_behavior_fingerprint,
        device="cpu",
    )
    with evaluator.baseline() as runtime:
        assert len(runtime.prompt_logprobs(ppl.sequences)[0]) == _PPL_TOKEN_COUNT
    # A caller that keeps the runtime must not keep the model alive or measure a stale model.
    with pytest.raises(EvaluatorStateError, match="released"):
        runtime.prompt_logprobs(ppl.sequences)
    assert runtime._model is None  # type: ignore[attr-defined]


def test_gsm8k_zero_baseline_fails_before_any_candidate() -> None:
    _, ppl = make_tokens()
    prompts = PromptDataset.create(
        metric="gsm8k",
        dataset="openai/gsm8k/main",
        split="test",
        revision=None,
        tokenizer_id="tiny",
        tokenizer_fingerprint=_TEST_TOKENIZER_FINGERPRINT,
        options={"num_questions": 1, "num_shots": 5, "prepended_token_id": None},
        prompts=((1, 2),),
        references=("#### 4",),
    )
    metric = Gsm8kMetric(QualityMetricConfig(QualityMetricName.GSM8K, 0.1, {"num_questions": 1}))
    with pytest.raises(PlanSelectionError, match="baseline accuracy is 0"):
        metric.measure_baseline(GenerationRuntime(["5"]), MetricInputs(eval_tokens=ppl, prompts={"gsm8k": prompts}))


def test_kl_teacher_must_fit_in_host_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    import quark.experimental.torch.mixed_precision_planner.kl_divergence as kl_module

    _, ppl = make_tokens()
    monkeypatch.setattr(kl_module.psutil, "virtual_memory", lambda: SimpleNamespace(available=1024))
    metric = KlMetric(QualityMetricConfig(QualityMetricName.KL, 0.1))
    with pytest.raises(PlanSelectionError, match="host memory"):
        metric.measure_baseline(LogitsRuntime(torch.zeros(2048, 16)), MetricInputs(eval_tokens=ppl))

    # The teacher is cached in the runtime's dtype: BF16 logits need half the bytes of FP32 ones.
    bf16_bytes = len(ppl.sequences) * 2048 * 16 * 2
    monkeypatch.setattr(kl_module.psutil, "virtual_memory", lambda: SimpleNamespace(available=1.5 * bf16_bytes))
    logits = torch.zeros(2048, 16)
    with pytest.raises(PlanSelectionError, match="host memory"):
        metric.measure_baseline(LogitsRuntime(logits), MetricInputs(eval_tokens=ppl))
    metric.measure_baseline(LogitsRuntime(logits.to(torch.bfloat16)), MetricInputs(eval_tokens=ppl))


def test_token_manifest_without_prepended_token_asks_to_regenerate(tmp_path: Path) -> None:
    _, ppl = make_tokens()
    data = ppl.to_dict()
    del data["prepended_token_id"]
    path = tmp_path / "eval_tokens.json"
    path.write_text(json.dumps(data))
    with pytest.raises(SchemaValidationError, match="regenerated"):
        TokenDataset.load(path)


def test_plan_selection_rejects_an_evaluator_with_another_protocol() -> None:
    _, space, candidates, calibration, ppl, strategy = build_pipeline()

    class OldProtocolEvaluator:
        descriptor = EvaluatorDescriptor("hf", "token_ppl_v1", 1, "test", {})
        capabilities = EVALUATOR_CAPABILITIES["hf"]

        def baseline(self) -> Any:
            raise AssertionError("must not measure")

        def close(self) -> None:
            pass

    with pytest.raises(PlanSelectionError, match="protocol"):
        select_best_plan_with_evaluator(OldProtocolEvaluator(), space, candidates, strategy, calibration, ppl)  # type: ignore[arg-type]
