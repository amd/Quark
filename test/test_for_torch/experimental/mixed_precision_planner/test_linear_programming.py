#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
import scipy.optimize
import torch
from torch import nn

import quark.experimental.torch.mixed_precision_planner.search_algorithms.linear_programming as linear_programming
import quark.experimental.torch.mixed_precision_planner.sensitivity_profile as sensitivity_profile_module
from quark.common.utils.testing_utils import slow_test
from quark.experimental.torch.mixed_precision_planner import (
    Candidates,
    MixedPrecisionStrategy,
    SensitivityProfile,
)
from quark.experimental.torch.mixed_precision_planner._artifact import Artifact
from quark.experimental.torch.mixed_precision_planner.accounting.cost import calculate_weight_storage
from quark.experimental.torch.mixed_precision_planner.candidates import (
    AssignmentEntry,
    SearchTerminationReason,
    validate_assignment,
)
from quark.experimental.torch.mixed_precision_planner.decision_space import build_decision_space
from quark.experimental.torch.mixed_precision_planner.errors import (
    ArtifactCompatibilityError,
    InfeasibleBudgetError,
    SchemaValidationError,
    SearchError,
    SolverUnavailableError,
)
from quark.experimental.torch.mixed_precision_planner.mixed_precision_strategy import DiversityConfig
from quark.experimental.torch.mixed_precision_planner.quantizable_modules import ModuleStatus
from quark.experimental.torch.mixed_precision_planner.search_algorithms.linear_programming import search_candidates
from quark.experimental.torch.mixed_precision_planner.sensitivity_methods.weight_mse import (
    WeightMseMethod,
    calculate_weight_mse,
)
from quark.experimental.torch.mixed_precision_planner.sensitivity_profile import build_sensitivity_profile


class TinyLayer(nn.Module):
    def __init__(self, width: int = 32) -> None:
        super().__init__()
        self.q_proj = nn.Linear(width, width, bias=False)
        self.k_proj = nn.Linear(width, width, bias=False)


class TinyQwen3(nn.Module):
    def __init__(self, width: int = 32) -> None:
        super().__init__()
        self.config = SimpleNamespace(model_type="qwen3")
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([TinyLayer(width)])
        self.lm_head = nn.Linear(width, 16, bias=False)
        self.to(dtype=torch.bfloat16)


class Qwen3LikeLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(32, 32, bias=False)
        self.self_attn.k_proj = nn.Linear(32, 16, bias=False)
        self.self_attn.v_proj = nn.Linear(32, 16, bias=False)
        self.self_attn.o_proj = nn.Linear(32, 32, bias=False)
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(32, 64, bias=False)
        self.mlp.up_proj = nn.Linear(32, 64, bias=False)
        self.mlp.down_proj = nn.Linear(64, 32, bias=False)


class Qwen3LikeModel(nn.Module):
    def __init__(self, *, num_layers: int = 28) -> None:
        super().__init__()
        self.config = SimpleNamespace(model_type="qwen3")
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(Qwen3LikeLayer() for _ in range(num_layers))
        self.lm_head = nn.Linear(32, 16, bias=False)
        self.to(dtype=torch.bfloat16)


def make_strategy(
    *,
    budget: float = 12.0,
    num_candidates: int = 3,
    deployment_backend: str = "no_fusion",
    evaluator_backend: str = "hf",
    exclude_patterns: list[str] | None = None,
    schemes: list[str] | None = None,
    method: str = "weight_mse",
) -> MixedPrecisionStrategy:
    decision_space: dict[str, object] = {"exclude_patterns": exclude_patterns or []}
    if schemes is not None:
        decision_space["quantization_formats"] = schemes
    return MixedPrecisionStrategy.from_dict(
        {
            "schema_version": 2,
            "hardware": {"target": "mi355"},
            "deployment_backend": {"name": deployment_backend},
            "decision_space": decision_space,
            "sensitivity_profile": {"method": method},
            "calibration": {
                "dataset": "pileval",
                "num_samples": 16,
                "max_length": 512,
                "batch_size": 1,
            },
            "search": {
                "granularity": "fine",
                "algorithm": "linear_programming",
                "budget": {"metric": "effective_bits", "value": budget, "scope": "quantizable"},
                "num_candidates": num_candidates,
            },
            "plan_selection": {
                "evaluator": {"backend": evaluator_backend},
                "eval_tokens": {"dataset": "wikitext2", "num_chunks": 1, "max_length": 2048},
                "quality_metrics": [{"name": "ppl", "max_degradation": 0.02}],
                "selection_policy": "lowest_effective_bits",
            },
            "output": {"dir": "./run"},
            "seed": 42,
        }
    )


def build_inputs() -> tuple[object, object]:
    torch.manual_seed(5)
    model = TinyQwen3()
    strategy = make_strategy()
    space = build_decision_space(model, strategy)
    profile = build_sensitivity_profile(model, space, strategy)
    return space, profile


def test_evaluator_choice_does_not_change_search_artifacts() -> None:
    torch.manual_seed(7)
    model = TinyQwen3()
    hf_strategy = make_strategy(num_candidates=1, evaluator_backend="hf")
    vllm_strategy = make_strategy(num_candidates=1, evaluator_backend="vllm")

    hf_space = build_decision_space(model, hf_strategy)
    vllm_space = build_decision_space(model, vllm_strategy)
    assert hf_space.payload == vllm_space.payload
    assert hf_space.artifact_id == vllm_space.artifact_id

    hf_profile = build_sensitivity_profile(model, hf_space, hf_strategy)
    vllm_profile = build_sensitivity_profile(model, vllm_space, vllm_strategy)
    assert hf_profile.payload == vllm_profile.payload
    assert hf_profile.artifact_id == vllm_profile.artifact_id
    hf_candidates = search_candidates(hf_space, hf_profile, hf_strategy)
    vllm_candidates = search_candidates(
        vllm_space,
        vllm_profile,
        vllm_strategy,
    )
    assert hf_candidates.payload == vllm_candidates.payload
    assert hf_candidates.artifact_id == vllm_candidates.artifact_id


def test_top_k_search_is_complete_deterministic_and_round_trips(tmp_path: Path) -> None:
    space, profile = build_inputs()
    strategy = make_strategy(budget=16.0, num_candidates=6)
    first = search_candidates(space, profile, strategy)
    second = search_candidates(space, profile, strategy)

    assert first.payload.termination_reason is SearchTerminationReason.REQUESTED_CANDIDATE_COUNT_REACHED
    assert len(first.payload.candidates) == 6
    assert [candidate.candidate_id for candidate in first.payload.candidates] == [
        candidate.candidate_id for candidate in second.payload.candidates
    ]
    assert all(candidate.effective_bits <= 16.0 for candidate in first.payload.candidates)
    assert all(
        [entry.module_name for entry in candidate.assignment]
        == ["lm_head", "model.layers.0.k_proj", "model.layers.0.q_proj"]
        for candidate in first.payload.candidates
    )
    assert first.payload.solver_name == "scipy_highs"
    assert first.payload.solver_version.startswith("scipy-")
    assert first.payload.diversity_unit_ids == ("model.layers.0.k_proj",)
    assert first.payload.min_diversity_differences == 1
    skeleton_schemes = {
        next(entry.scheme for entry in candidate.assignment if entry.module_name == "model.layers.0.k_proj")
        for candidate in first.payload.candidates
    }
    assert skeleton_schemes == {"native", "fp8", "ptpc_fp8", "mxfp4_fp8", "mxfp4", "mxfp8_e4m3"}

    path = tmp_path / "candidates.json"
    first.save(path)
    assert Candidates.load(path) == first


def test_search_rejects_impossible_high_impact_diversity() -> None:
    space, profile = build_inputs()
    strategy = make_strategy(num_candidates=2)
    strategy = replace(
        strategy,
        search=replace(
            strategy.search,
            diversity=DiversityConfig(high_impact_fraction=0.3, min_high_impact_differences=2),
        ),
    )
    with pytest.raises(SchemaValidationError, match="min_high_impact_differences"):
        search_candidates(space, profile, strategy)


def test_top_k_enforces_pairwise_high_impact_differences() -> None:
    space, profile = build_inputs()
    strategy = make_strategy(budget=16.0, num_candidates=3)
    strategy = replace(
        strategy,
        search=replace(
            strategy.search,
            diversity=DiversityConfig(high_impact_fraction=1.0, min_high_impact_differences=2),
        ),
    )
    result = search_candidates(space, profile, strategy)

    assert result.payload.diversity_unit_ids == (
        "model.layers.0.k_proj",
        "model.layers.0.q_proj",
    )
    assignments = [
        {entry.module_name: entry.scheme for entry in candidate.assignment} for candidate in result.payload.candidates
    ]
    for index, assignment in enumerate(assignments):
        for other in assignments[index + 1 :]:
            differences = sum(assignment[unit_id] != other[unit_id] for unit_id in result.payload.diversity_unit_ids)
            assert differences >= result.payload.min_diversity_differences


def test_vllm_deployment_constraints_expand_one_scheme_to_every_hf_member() -> None:
    strategy = make_strategy(
        num_candidates=1,
        deployment_backend="vllm",
        evaluator_backend="hf",
    )
    model = Qwen3LikeModel(num_layers=1)
    space = build_decision_space(model, strategy)
    profile = build_sensitivity_profile(model, space, strategy)
    candidate = search_candidates(space, profile, strategy).payload.candidates[0]
    assignment = {entry.module_name: entry.scheme for entry in candidate.assignment}

    assert len(space.payload.decision_units) == 4
    assert len(profile.payload.records) == 4 * 6
    qkv_native = next(
        record
        for record in profile.payload.records
        if record.unit_id == "model.layers.0.self_attn.qkv_proj" and record.scheme == "native"
    )
    qkv_fp8 = next(
        record
        for record in profile.payload.records
        if record.unit_id == "model.layers.0.self_attn.qkv_proj" and record.scheme == "fp8"
    )
    qkv_unit = next(unit for unit in space.payload.decision_units if unit.unit_id == qkv_fp8.unit_id)
    fused_qkv_weight = torch.cat(
        [dict(model.named_modules())[member].weight for member in qkv_unit.members],
        dim=0,
    )
    fused_qkv_score = calculate_weight_mse(
        fused_qkv_weight,
        "fp8",
        total_quantizable_params=space.payload.total_quantizable_params,
        model_type="qwen3",
    )
    fused_qkv_cost = calculate_weight_storage(
        tuple(fused_qkv_weight.shape),
        "bfloat16",
        "fp8",
        model_type="qwen3",
    )
    assert qkv_native.cost.num_params == 2048
    assert qkv_native.cost.total_bits == 2048 * 16
    assert qkv_fp8.diagnostics["squared_error"] == fused_qkv_score.squared_error
    assert qkv_fp8.diagnostics["signal_power"] == fused_qkv_score.signal_power
    assert qkv_fp8.loss == fused_qkv_score.weighted_score
    assert qkv_fp8.cost == fused_qkv_cost
    assert len(candidate.assignment) == 8
    for layer_index in range(1):
        prefix = f"model.layers.{layer_index}"
        assert (
            len(
                {
                    assignment[f"{prefix}.self_attn.q_proj"],
                    assignment[f"{prefix}.self_attn.k_proj"],
                    assignment[f"{prefix}.self_attn.v_proj"],
                }
            )
            == 1
        )
        assert assignment[f"{prefix}.mlp.gate_proj"] == assignment[f"{prefix}.mlp.up_proj"]

    incompatible = list(candidate.assignment)
    q_index = next(
        index for index, entry in enumerate(incompatible) if entry.module_name == "model.layers.0.self_attn.q_proj"
    )
    replacement_scheme = "native" if incompatible[q_index].scheme != "native" else "fp8"
    incompatible[q_index] = replace(incompatible[q_index], scheme=replacement_scheme)
    with pytest.raises(SchemaValidationError, match="deployment-compatible"):
        validate_assignment(space, replace(candidate, assignment=tuple(incompatible)))


def test_vllm_forced_native_group_is_costed_and_expanded() -> None:
    strategy = make_strategy(
        budget=12.0,
        num_candidates=1,
        deployment_backend="vllm",
        evaluator_backend="hf",
        exclude_patterns=["*.k_proj"],
    )
    model = Qwen3LikeModel(num_layers=1)
    space = build_decision_space(model, strategy)
    profile = build_sensitivity_profile(model, space, strategy)
    candidate = search_candidates(space, profile, strategy).payload.candidates[0]

    qkv_names = {
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.self_attn.k_proj",
        "model.layers.0.self_attn.v_proj",
    }
    fixed_names = {module_name for cost in profile.payload.fixed_native_costs for module_name in cost.module_names}
    assignment = {entry.module_name: entry.scheme for entry in candidate.assignment}
    assert fixed_names == qkv_names
    assert {assignment[name] for name in qkv_names} == {"native"}

    incomplete_profile = SensitivityProfile.create(
        replace(profile.payload, fixed_native_costs=profile.payload.fixed_native_costs[1:]),
        decision_space=space,
        strategy=strategy,
    )
    with pytest.raises(ArtifactCompatibilityError, match="fixed-native"):
        linear_programming._validate_inputs(space, incomplete_profile)


# The largest search problem in the tests: the 196 decision units of Qwen3-0.6B.
@slow_test
def test_search_scales_to_qwen3_decision_count() -> None:
    torch.manual_seed(6)
    model = Qwen3LikeModel()
    strategy = make_strategy(num_candidates=1)
    space = build_decision_space(model, strategy)
    profile = build_sensitivity_profile(model, space, strategy)
    result = search_candidates(space, profile, strategy)

    assert len(space.payload.decision_units) == 196
    assert len(result.payload.candidates[0].assignment) == 197
    assert result.payload.termination_reason is SearchTerminationReason.REQUESTED_CANDIDATE_COUNT_REACHED


def test_search_returns_partial_when_diverse_space_is_exhausted() -> None:
    space, profile = build_inputs()
    result = search_candidates(space, profile, make_strategy(num_candidates=7))
    assert result.payload.termination_reason is SearchTerminationReason.SEARCH_SPACE_EXHAUSTED
    assert len(result.payload.candidates) == 6


def test_search_meets_four_bit_budget_with_both_mxfp4_schemes() -> None:
    model = TinyQwen3(width=32)
    strategy = make_strategy(budget=4.25, num_candidates=2)
    space = build_decision_space(model, strategy)
    profile = build_sensitivity_profile(model, space, strategy)
    result = search_candidates(space, profile, strategy)

    assert len(result.payload.candidates) == 2
    diversity_unit = result.payload.diversity_unit_ids[0]
    diversity_schemes = set()
    for candidate in result.payload.candidates:
        assignment = {entry.module_name: entry.scheme for entry in candidate.assignment}
        assert assignment.pop("lm_head") == "native"
        assert set(assignment.values()) <= {"mxfp4_fp8", "mxfp4"}
        assert candidate.effective_bits == pytest.approx(4.25)
        diversity_schemes.add(assignment[diversity_unit])
    assert diversity_schemes == {"mxfp4_fp8", "mxfp4"}


def test_lexicographic_tie_break_prefers_lowest_storage() -> None:
    model = TinyQwen3()
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, nn.Linear):
                module.weight.zero_()
    strategy = make_strategy(budget=16.0, num_candidates=1)
    space = build_decision_space(model, strategy)
    profile = build_sensitivity_profile(model, space, strategy)
    result = search_candidates(space, profile, strategy)
    assert result.payload.candidates[0].effective_bits == pytest.approx(4.25)


def test_lexicographic_tie_break_preserves_large_integer_loss() -> None:
    space, profile = build_inputs()
    strategy = make_strategy(budget=4.25, num_candidates=1)
    losses = dict(
        zip(
            (unit.unit_id for unit in space.payload.decision_units),
            (6_410_039_626_160, 6_410_039_626_161),
            strict=True,
        )
    )
    # The MPS writer rounds a 12_820_079_252_321.5 bound down to
    # 12_820_079_252_320, incorrectly excluding every feasible MXFP4 assignment.
    records = tuple(
        replace(record, loss=losses[record.unit_id] / 10**15) if record.scheme in ("mxfp4_fp8", "mxfp4") else record
        for record in profile.payload.records
    )
    adjusted = SensitivityProfile.create(
        replace(profile.payload, records=records),
        decision_space=space,
        strategy=strategy,
    )
    result = search_candidates(space, adjusted, strategy)

    candidate = result.payload.candidates[0]
    assert candidate.effective_bits == pytest.approx(4.25)
    assert candidate.predicted_loss == pytest.approx(sum(losses.values()) / 10**15)


def test_lexicographic_loss_is_not_traded_for_storage() -> None:
    space, profile = build_inputs()
    first_unit = space.payload.decision_units[0].unit_id
    records = []
    for record in profile.payload.records:
        if record.scheme in ("ptpc_fp8", "mxfp4_fp8", "mxfp4"):
            loss = 1.0
        elif record.scheme == "fp8" and record.unit_id == first_unit:
            loss = 5e-13
        elif record.scheme == "fp8":
            loss = 0.0
        else:
            loss = record.loss
        records.append(replace(record, loss=loss))
    strategy = make_strategy(budget=12.0078125, num_candidates=1)
    adjusted = SensitivityProfile.create(
        replace(profile.payload, records=tuple(records)),
        decision_space=space,
        strategy=strategy,
    )
    result = search_candidates(space, adjusted, strategy)
    assert result.payload.candidates[0].effective_bits == pytest.approx(12.0078125)


# Per-layer (mxfp4, mxfp8_e4m3) losses x 1e15 of the 57 routed-expert units of MiniMax-M3.1-Flash (output_fisher,
# 16 pileval samples). With these, the preprocessing of CBC (the previous solver) reported a storage tie-break
# Infeasible.
_MINIMAX_EXPERT_LOSSES = (
    (66938819022995, 4057352011955),
    (53841822346784, 3489599190040),
    (53388099909581, 3407938502566),
    (44800684480521, 2722654467797),
    (36770966814998, 2107903201829),
    (40128899443503, 2361571494729),
    (42767976829127, 2605757420331),
    (42610539881750, 2553308076209),
    (44703420366641, 2935454285072),
    (52586432182356, 3122213764113),
    (49857962245122, 3374224923522),
    (41035278050508, 2480050302841),
    (45836389348924, 2867222080842),
    (41443658464404, 2528118756208),
    (45614705514272, 2909340355856),
    (44364372992535, 2660426788772),
    (45162377207439, 2750113704309),
    (38566447075963, 2361940162385),
    (30632317146698, 1859050930865),
    (33692307864631, 2169163506906),
    (18679237224997, 1104287832555),
    (15479613944468, 1011433030160),
    (14588720448101, 912816392433),
    (8797599826400, 515860488470),
    (7153903014810, 448732594436),
    (5466637847307, 379058238603),
    (4278099655278, 282443881419),
    (4868549147688, 265320925967),
    (3142124668478, 161173504983),
    (1896674988576, 121453128859),
    (1803008279863, 110262622213),
    (1147506675850, 73883725476),
    (969136836028, 60508803948),
    (788562117731, 49848557745),
    (747031679641, 45849283785),
    (627719137377, 41292266914),
    (675032481340, 43153345873),
    (1126938976425, 73058160057),
    (613747898367, 38258604528),
    (773898446383, 47460208532),
    (756489724496, 45402954703),
    (690818058791, 43674568926),
    (735058400152, 45075091732),
    (751867925733, 46285055324),
    (632086085047, 39251161226),
    (610236379043, 37712165316),
    (787584319878, 54297064669),
    (509125354493, 31074847318),
    (771181638389, 50228272957),
    (952763288015, 55196237775),
    (728371955608, 43549267695),
    (842234444188, 52912283517),
    (961694079322, 60218655242),
    (683947280418, 42429190788),
    (518259723758, 29296090474),
    (410064052613, 25236450303),
    (290996806199, 17823670674),
)


class OneProjLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = nn.Linear(32, 32, bias=False)


class MiniMaxExpertsLike(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(model_type="qwen3")
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(OneProjLayer() for _ in _MINIMAX_EXPERT_LOSSES)
        self.lm_head = nn.Linear(32, 16, bias=False)
        self.to(dtype=torch.bfloat16)


def build_minimax_tie_break_inputs() -> tuple[object, SensitivityProfile, MixedPrecisionStrategy]:
    config = make_strategy(budget=4.68, num_candidates=5, exclude_patterns=["lm_head"]).to_dict()
    config["decision_space"]["module_search_spaces"] = [
        {"module_name_patterns": ["*"], "quantization_formats": ["mxfp4", "mxfp8_e4m3"], "allow_no_quant": False}
    ]
    strategy = MixedPrecisionStrategy.from_dict(config)
    model = MiniMaxExpertsLike()
    space = build_decision_space(model, strategy)
    profile = build_sensitivity_profile(model, space, strategy)
    losses = {}
    for unit, (mxfp4_loss, mxfp8_loss) in zip(space.payload.decision_units, _MINIMAX_EXPERT_LOSSES, strict=True):
        losses[(unit.unit_id, "mxfp4")] = mxfp4_loss / 10**15
        losses[(unit.unit_id, "mxfp8_e4m3")] = mxfp8_loss / 10**15
    records = tuple(
        replace(record, loss=losses[(record.unit_id, record.scheme)])
        if (record.unit_id, record.scheme) in losses
        else record
        for record in profile.payload.records
    )
    adjusted = SensitivityProfile.create(
        replace(profile.payload, records=records),
        decision_space=space,
        strategy=strategy,
    )
    return space, adjusted, strategy


def _assert_five_loss_optimal_candidates(result: Candidates) -> None:
    candidates = result.payload.candidates
    assert len(candidates) == 5
    assert len({candidate.candidate_id for candidate in candidates}) == 5
    assert all(candidate.effective_bits == pytest.approx(4.25 + 6 * 4 / 57) for candidate in candidates)


def test_storage_tie_break_survives_minimax_losses(monkeypatch: pytest.MonkeyPatch) -> None:
    space, profile, strategy = build_minimax_tie_break_inputs()
    warnings: list[str] = []
    monkeypatch.setattr(linear_programming.logger, "warning", warnings.append)
    _assert_five_loss_optimal_candidates(search_candidates(space, profile, strategy))
    assert warnings == []


def _fail_tie_break(monkeypatch: pytest.MonkeyPatch, outcome: object) -> None:
    """Make the second solve (the first candidate's storage tie-break) return ``outcome``, or raise it."""
    real_solve = linear_programming._solve_milp
    calls = 0

    def solve(*args: object, **kwargs: object) -> object:
        nonlocal calls
        calls += 1
        if calls != 2:
            return real_solve(*args, **kwargs)  # type: ignore[arg-type]
        # The storage tie-break has coefficients too large for HiGHS presolve.
        assert kwargs == {"presolve": False}
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(linear_programming, "_solve_milp", solve)


def test_storage_tie_break_falls_back_when_solver_reports_infeasible(monkeypatch: pytest.MonkeyPatch) -> None:
    # A solver can report a feasible storage tie-break Infeasible on losses this large. The search must keep the
    # loss-optimal assignment for that candidate instead of failing.
    _fail_tie_break(monkeypatch, ("Infeasible", None))
    warnings: list[str] = []
    monkeypatch.setattr(linear_programming.logger, "warning", warnings.append)
    space, profile, strategy = build_minimax_tie_break_inputs()
    _assert_five_loss_optimal_candidates(search_candidates(space, profile, strategy))
    assert len(warnings) == 1
    assert "Infeasible" in warnings[0]


def test_storage_tie_break_solver_error_keeps_loss_optimal_assignment(monkeypatch: pytest.MonkeyPatch) -> None:
    space, profile = build_inputs()
    strategy = make_strategy(num_candidates=1)
    expected = search_candidates(space, profile, strategy).payload.candidates[0].assignment
    _fail_tie_break(monkeypatch, RuntimeError("solver crashed"))
    warnings: list[str] = []
    monkeypatch.setattr(linear_programming.logger, "warning", warnings.append)
    result = search_candidates(space, profile, strategy)
    assert len(warnings) == 1 and "solver crashed" in warnings[0]
    # The warning names the candidate by id, since candidates are re-ranked after the search.
    assert result.payload.candidates[0].candidate_id in warnings[0]
    # The fixture's loss-optimal assignment is unique, so the tie-break result and the fallback coincide.
    assert result.payload.candidates[0].assignment == expected


def test_storage_tie_break_exact_check() -> None:
    space, profile = build_inputs()
    records = linear_programming._record_map(profile)
    loss_coefficients = {pair: round(record.loss * 10**15) for pair, record in records.items()}
    unit_a, unit_b = (unit.unit_id for unit in space.payload.decision_units)
    optimal = {unit_a: "fp8", unit_b: "fp8"}

    def rejection(tie_broken: dict[str, str] | None, **overrides: object) -> str | None:
        arguments: dict[str, object] = {
            "loss_coefficients": loss_coefficients,
            "records": records,
            "no_good_solutions": [],
            "diversity_unit_set": {unit_a, unit_b},
            "min_diversity_differences": 1,
        }
        arguments.update(overrides)
        return linear_programming._tie_break_rejection(tie_broken, optimal, **arguments)  # type: ignore[arg-type]

    assert rejection(dict(optimal)) is None
    assert rejection(None) == "invalid one-hot assignment"
    worse = {unit_a: "mxfp4", unit_b: "fp8"}
    assert "integer loss" in str(rejection(worse))
    # A lower loss than the first step (which stopped short of the optimum) is accepted even with more storage.
    lower_loss = {**loss_coefficients, (unit_a, "native"): loss_coefficients[(unit_a, "fp8")] - 1}
    assert rejection({unit_a: "native", unit_b: "fp8"}, loss_coefficients=lower_loss) is None
    equal_loss = dict.fromkeys(loss_coefficients, 0)
    assert "storage" in str(rejection({unit_a: "native", unit_b: "fp8"}, loss_coefficients=equal_loss))
    assert rejection(dict(optimal), no_good_solutions=[tuple(optimal.items())]) == "repeats an earlier candidate"
    near = ((unit_a, "fp8"), (unit_b, "mxfp4"))
    assert "diversity" in str(rejection(dict(optimal), no_good_solutions=[near], diversity_unit_set={unit_a}))


def test_search_rejects_incomplete_loaded_profile() -> None:
    space, profile = build_inputs()
    strategy = make_strategy()
    incomplete = SensitivityProfile.create(
        replace(profile.payload, records=profile.payload.records[:-1]),
        decision_space=space,
        strategy=strategy,
    )
    with pytest.raises(SchemaValidationError, match="Incomplete sensitivity matrix"):
        search_candidates(space, incomplete, strategy)


def test_search_rejects_a_profile_from_another_method() -> None:
    space, profile = build_inputs()
    with pytest.raises(ArtifactCompatibilityError, match="'weight_mse'.*'output_fisher'"):
        search_candidates(space, profile, make_strategy(method="output_fisher"))


def test_search_rejects_infeasible_budget() -> None:
    space, profile = build_inputs()
    with pytest.raises(InfeasibleBudgetError, match="minimum"):
        search_candidates(space, profile, make_strategy(budget=4.0))


def test_search_rejects_invalid_timeout_and_missing_solver(monkeypatch: pytest.MonkeyPatch) -> None:
    space, profile = build_inputs()
    strategy = make_strategy()
    with pytest.raises(SchemaValidationError, match="timeout"):
        search_candidates(space, profile, strategy, timeout_seconds=0)

    monkeypatch.delattr(scipy.optimize, "milp")
    with pytest.raises(SolverUnavailableError, match="SciPy 1.9"):
        search_candidates(space, profile, strategy)


def test_missing_scipy_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing_module(_name: str) -> object:
        raise ImportError

    monkeypatch.setattr(linear_programming.importlib, "import_module", missing_module)
    with pytest.raises(SolverUnavailableError, match="SciPy is required"):
        linear_programming._load_scipy()


def test_solve_milp_maps_solver_status(monkeypatch: pytest.MonkeyPatch) -> None:
    one_hot = ({0: 1.0, 1: 1.0}, 1.0, 1.0)
    status, values = linear_programming._solve_milp([2.0, 1.0], [one_hot], 60)
    assert status == "Optimal" and [round(value) for value in values] == [0, 1]
    assert linear_programming._solve_milp([2.0, 1.0], [one_hot, ({0: 1.0, 1: 1.0}, 2.0, 2.0)], 60) == (
        "Infeasible",
        None,
    )
    # A time limit is not an optimum, even when HiGHS holds a feasible solution.
    monkeypatch.setattr(
        scipy.optimize, "milp", lambda **_kwargs: SimpleNamespace(status=1, message="Time limit reached.", x=[0, 1])
    )
    assert linear_programming._solve_milp([2.0, 1.0], [one_hot], 60) == ("Time limit reached.", None)


def test_search_input_compatibility_checks() -> None:
    space, profile = build_inputs()
    strategy = make_strategy()
    wrong_space_profile = SensitivityProfile.create(
        replace(profile.payload, decision_space_id="sha256:other"),
        decision_space=space,
        strategy=strategy,
    )
    with pytest.raises(ArtifactCompatibilityError, match="belong"):
        linear_programming._validate_inputs(space, wrong_space_profile)

    other_artifact = Artifact.create(
        "sensitivity_profile",
        profile.payload.to_dict(),
        model_fingerprint="other",
    )
    with pytest.raises(ArtifactCompatibilityError, match="model"):
        linear_programming._validate_inputs(space, SensitivityProfile(other_artifact, profile.payload))
    with pytest.raises(ArtifactCompatibilityError, match="denominator"):
        wrong_denominator = SensitivityProfile.create(
            replace(
                profile.payload,
                total_quantizable_params=profile.payload.total_quantizable_params + 1,
            ),
            decision_space=space,
            strategy=strategy,
        )
        linear_programming._validate_inputs(
            space,
            wrong_denominator,
        )

    no_search_modules = tuple(
        replace(module, status=ModuleStatus.TEMPLATE_EXCLUDED) for module in space.payload.modules
    )
    with pytest.raises(SchemaValidationError, match="total_quantizable_params"):
        replace(space.payload, modules=no_search_modules, decision_units=())


def test_search_maps_non_optimal_and_solver_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    space, profile = build_inputs()
    strategy = make_strategy()

    monkeypatch.setattr(linear_programming, "_solve_milp", lambda *_args, **_kwargs: ("Time limit reached.", None))
    with pytest.raises(SearchError, match="did not finish optimally: Time limit reached"):
        search_candidates(space, profile, strategy)

    def fail(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("solver crashed")

    monkeypatch.setattr(linear_programming, "_solve_milp", fail)
    with pytest.raises(SearchError, match="solver crashed"):
        search_candidates(space, profile, strategy)

    def unavailable(*_args: object, **_kwargs: object) -> object:
        raise SolverUnavailableError("no solver")

    monkeypatch.setattr(linear_programming, "_solve_milp", unavailable)
    with pytest.raises(SolverUnavailableError, match="no solver"):
        search_candidates(space, profile, strategy)


def test_search_maps_solver_infeasible_and_invalid_assignment(monkeypatch: pytest.MonkeyPatch) -> None:
    space, profile = build_inputs()
    strategy = make_strategy()

    monkeypatch.setattr(linear_programming, "_solve_milp", lambda *_args, **_kwargs: ("Infeasible", None))
    with pytest.raises(InfeasibleBudgetError, match="HiGHS"):
        search_candidates(space, profile, strategy)

    monkeypatch.setattr(
        linear_programming, "_solve_milp", lambda objective, *_args, **_kwargs: ("Optimal", [0.0] * len(objective))
    )
    with pytest.raises(SearchError, match="one-hot"):
        search_candidates(space, profile, strategy)


def test_search_post_solve_budget_audit(monkeypatch: pytest.MonkeyPatch) -> None:
    space, profile = build_inputs()
    monkeypatch.setattr(
        linear_programming,
        "_make_candidate",
        lambda *_args, **_kwargs: SimpleNamespace(total_bits=10**30),
    )
    with pytest.raises(SearchError, match="post-solve budget"):
        search_candidates(space, profile, make_strategy())


def test_make_candidate_requires_complete_assignment() -> None:
    space, profile = build_inputs()
    records = linear_programming._record_map(profile)
    selected = {space.payload.decision_units[0].unit_id: "fp8"}
    with pytest.raises(SchemaValidationError, match="cover"):
        linear_programming._make_candidate(
            selected,
            decision_space=space,
            records=records,
            fixed_native_bits=0,
            budget_param_count=space.payload.total_quantizable_params,
            rank=1,
        )


def test_candidates_payload_validation() -> None:
    space, profile = build_inputs()
    result = search_candidates(space, profile, make_strategy(budget=16.0))
    payload = result.payload

    with pytest.raises(SchemaValidationError, match="ranks"):
        replace(payload, candidates=(replace(payload.candidates[0], rank=2),) + payload.candidates[1:])
    with pytest.raises(SchemaValidationError, match="budget"):
        replace(payload, budget_limit_bits=0.0)
    with pytest.raises(SchemaValidationError, match="requested"):
        replace(payload, requested_candidates=0)
    with pytest.raises(SchemaValidationError, match="Exhausted"):
        replace(payload, termination_reason=SearchTerminationReason.SEARCH_SPACE_EXHAUSTED)
    with pytest.raises(SchemaValidationError, match="diversity unit"):
        replace(payload, diversity_unit_ids=payload.diversity_unit_ids + payload.diversity_unit_ids)
    with pytest.raises(SchemaValidationError, match="diversity difference"):
        replace(payload, min_diversity_differences=0)


def test_candidate_value_validation() -> None:
    space, profile = build_inputs()
    result = search_candidates(space, profile, make_strategy())
    candidate = result.payload.candidates[0]

    with pytest.raises(SchemaValidationError, match="module_name"):
        AssignmentEntry("", "native")
    invalid_changes = [
        ({"candidate_id": "bad"}, "SHA-256"),
        ({"rank": 0}, "rank"),
        ({"predicted_loss": -1.0}, "predicted_loss"),
        ({"total_bits": 0}, "total_bits"),
        ({"effective_bits": 0.0}, "effective_bits"),
        ({"assignment": tuple(reversed(candidate.assignment))}, "sorted"),
        ({"assignment": (candidate.assignment[0], candidate.assignment[0])}, "unique"),
    ]
    for changes, message in invalid_changes:
        with pytest.raises(SchemaValidationError, match=message):
            replace(candidate, **changes)


def test_candidate_envelope_validation() -> None:
    space, profile = build_inputs()
    result = search_candidates(space, profile, make_strategy(budget=16.0))
    payload = result.payload
    candidates = payload.candidates

    invalid_changes = [
        ({"decision_space_id": "bad"}, "input ids"),
        ({"solver_name": "other"}, "SciPy"),
        ({"candidates": candidates[:-1]}, "requested candidate count"),
        (
            {
                "candidates": (
                    candidates[0],
                    replace(candidates[1], candidate_id=candidates[0].candidate_id),
                    candidates[2],
                )
            },
            "ids",
        ),
        ({"budget_limit_bits": candidates[0].total_bits - 1}, "exceeds"),
        (
            {
                "candidates": (replace(candidates[0], effective_bits=candidates[0].effective_bits + 1.0),)
                + candidates[1:]
            },
            "does not match",
        ),
        (
            {"termination_reason": cast(SearchTerminationReason, "unknown")},
            "termination reason",
        ),
    ]
    for changes, message in invalid_changes:
        with pytest.raises(SchemaValidationError, match=message):
            replace(payload, **changes)

    assert result.artifact_id == result.artifact.artifact_id


@pytest.mark.parametrize(
    ("model_factory", "deployment_backend", "exclude_patterns"),
    [
        (TinyQwen3, "no_fusion", None),
        (lambda: Qwen3LikeModel(num_layers=2), "vllm", ["*layers.0.self_attn.k_proj"]),
    ],
)
def test_budget_precheck_matches_search_minimum(model_factory, deployment_backend, exclude_patterns) -> None:
    torch.manual_seed(8)
    model = model_factory()

    def strategy_with(budget: float = 12.0) -> MixedPrecisionStrategy:
        return make_strategy(budget=budget, deployment_backend=deployment_backend, exclude_patterns=exclude_patterns)

    space = build_decision_space(model, strategy_with())
    profile = build_sensitivity_profile(model, space, strategy_with())
    records = linear_programming._record_map(profile)
    minimum_bits = sum(item.cost.total_bits for item in profile.payload.fixed_native_costs) + sum(
        min(records[(unit.unit_id, scheme)].cost.total_bits for scheme in unit.allowed_schemes)
        for unit in space.payload.decision_units
    )
    minimum_effective = minimum_bits / space.payload.total_quantizable_params

    sensitivity_profile_module._check_budget_feasibility(space, strategy_with(minimum_effective))
    search_candidates(space, profile, strategy_with(minimum_effective))
    below = strategy_with(minimum_effective - 1e-3)
    with pytest.raises(InfeasibleBudgetError, match=r"minimum is ([\d.]+)\.$") as precheck_error:
        sensitivity_profile_module._check_budget_feasibility(space, below)
    with pytest.raises(InfeasibleBudgetError) as search_error:
        search_candidates(space, profile, below)
    assert str(search_error.value) == str(precheck_error.value)

    # The reported minimum is rounded up, so using it as the budget must succeed.
    reported = float(str(precheck_error.value).rsplit("minimum is ", 1)[1].rstrip("."))
    assert minimum_effective <= reported < minimum_effective + 1e-4
    sensitivity_profile_module._check_budget_feasibility(space, strategy_with(reported))
    search_candidates(space, profile, strategy_with(reported))


@pytest.mark.parametrize(
    ("minimum_bits", "total_params", "expected"),
    [
        (3_649_047_504, 440_401_920, 8.28573),  # Qwen3-0.6B-Base with layer 0 excluded
        (800, 100, 8.0),
        (1_250, 100, 12.5),
        (12_345_678_901, 100_000_000_000, 0.123457),
        (8_285_730_000_001, 1_000_000_000_000, 8.28574),  # one bit above a 6-digit boundary
    ],
)
def test_reported_minimum_is_rounded_up_to_a_feasible_budget(
    minimum_bits: int, total_params: int, expected: float
) -> None:
    reported = sensitivity_profile_module._reported_minimum(minimum_bits, total_params)
    assert reported == expected
    assert reported * total_params + 1e-6 >= minimum_bits


def test_infeasible_budget_fails_before_profiling_but_not_the_decision_space(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = TinyQwen3()
    # The budget is not a Decision Space input, so an infeasible one does not block building it.
    space = build_decision_space(model, make_strategy(budget=4.0))

    def fail(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("profiling must not start for an infeasible budget")

    monkeypatch.setattr(sensitivity_profile_module, "preprocess_for_quantization", fail)
    monkeypatch.setattr(WeightMseMethod, "score", fail)
    with pytest.raises(InfeasibleBudgetError, match="minimum"):
        build_sensitivity_profile(model, space, make_strategy(budget=4.0))

    # Compatibility is validated first: a mismatched strategy reports that, not a budget error.
    mismatched = make_strategy(budget=4.0, exclude_patterns=["*.k_proj"])
    with pytest.raises(ArtifactCompatibilityError):
        build_sensitivity_profile(model, space, mismatched)


def test_search_only_uses_requested_schemes() -> None:
    torch.manual_seed(11)
    model = TinyQwen3()
    strategy = make_strategy(budget=16.0, num_candidates=3, schemes=["fp8"])
    space = build_decision_space(model, strategy)
    profile = build_sensitivity_profile(model, space, strategy)
    assert {record.scheme for record in profile.payload.records} == {"native", "fp8"}
    assert len(profile.payload.records) == len(space.payload.decision_units) * 2

    result = search_candidates(space, profile, strategy)
    for candidate in result.payload.candidates:
        assert {entry.scheme for entry in candidate.assignment} <= {"native", "fp8"}


def test_budget_minimum_follows_requested_schemes() -> None:
    model = TinyQwen3()
    # By default every 32x32 unit can use mxfp4 (4.25 bits), so a budget of 8.4 is feasible.
    default_space = build_decision_space(model, make_strategy(budget=8.4))
    build_sensitivity_profile(model, default_space, make_strategy(budget=8.4))

    # With only ptpc_fp8, each unit pays one 16-bit scale per output channel: 8 + 32 * 16 / 1024 = 8.5 bits.
    strategy = make_strategy(budget=8.4, schemes=["ptpc_fp8"])
    space = build_decision_space(model, strategy)
    with pytest.raises(InfeasibleBudgetError, match=r"minimum is 8\.5\.$"):
        build_sensitivity_profile(model, space, strategy)
