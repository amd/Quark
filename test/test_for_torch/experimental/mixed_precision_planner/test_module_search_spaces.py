#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn

import quark.experimental.torch.mixed_precision_planner.decision_space as decision_space_module
from quark.experimental.torch.mixed_precision_planner import DecisionSpace, MixedPrecisionStrategy
from quark.experimental.torch.mixed_precision_planner.candidates import (
    Candidates,
    SearchTerminationReason,
    validate_assignment,
)
from quark.experimental.torch.mixed_precision_planner.decision_space import DecisionUnit, build_decision_space
from quark.experimental.torch.mixed_precision_planner.errors import (
    ArtifactCompatibilityError,
    InfeasibleBudgetError,
    SchemaValidationError,
)
from quark.experimental.torch.mixed_precision_planner.quantizable_modules import ModuleStatus
from quark.experimental.torch.mixed_precision_planner.search_algorithms.linear_programming import search_candidates
from quark.experimental.torch.mixed_precision_planner.sensitivity_profile import build_sensitivity_profile

ATTENTION = "*.self_attn.*"
MLP = "*.mlp.*"


class _Layer(nn.Module):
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


class _Qwen3Like(nn.Module):
    def __init__(self, num_layers: int = 2) -> None:
        super().__init__()
        self.config = SimpleNamespace(model_type="qwen3")
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(_Layer() for _ in range(num_layers))
        self.lm_head = nn.Linear(32, 16, bias=False)
        self.to(dtype=torch.bfloat16)


def _model() -> _Qwen3Like:
    torch.manual_seed(3)
    return _Qwen3Like()


def _strategy(
    *,
    spaces: list[dict[str, Any]] | None = None,
    schemes: list[str] | None = None,
    exclude_patterns: list[str] | None = None,
    deployment_backend: str = "no_fusion",
    budget: float = 8.5,
    num_candidates: int = 1,
    diversity: dict[str, object] | None = None,
) -> MixedPrecisionStrategy:
    decision_space: dict[str, object] = {"exclude_patterns": exclude_patterns or []}
    if schemes is not None:
        decision_space["quantization_formats"] = schemes
    if spaces is not None:
        decision_space["module_search_spaces"] = spaces
    return MixedPrecisionStrategy.from_dict(
        {
            "schema_version": 2,
            "hardware": {"target": "mi355"},
            "deployment_backend": {"name": deployment_backend},
            "decision_space": decision_space,
            "sensitivity_profile": {"method": "weight_mse"},
            "calibration": {"dataset": "pileval", "num_samples": 16, "max_length": 512, "batch_size": 1},
            "search": {
                "granularity": "fine",
                "algorithm": "linear_programming",
                "budget": {"metric": "effective_bits", "value": budget, "scope": "quantizable"},
                "num_candidates": num_candidates,
                **({"diversity": diversity} if diversity is not None else {}),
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
    )


def _rule(patterns: list[str], schemes: list[str], **extra: object) -> dict[str, object]:
    return {"module_name_patterns": patterns, "quantization_formats": schemes, **extra}


def _units(space: DecisionSpace) -> dict[str, DecisionUnit]:
    return {unit.unit_id: unit for unit in space.payload.decision_units}


def _candidates(strategy: MixedPrecisionStrategy) -> tuple[DecisionSpace, Candidates]:
    model = _model()
    space = build_decision_space(model, strategy)
    profile = build_sensitivity_profile(model, space, strategy)
    candidates = search_candidates(space, profile, strategy)
    for candidate in candidates.payload.candidates:
        validate_assignment(space, candidate)
    return space, candidates


def _search(strategy: MixedPrecisionStrategy) -> tuple[DecisionSpace, dict[str, str]]:
    space, candidates = _candidates(strategy)
    best = candidates.payload.candidates[0]
    return space, {entry.module_name: entry.scheme for entry in best.assignment}


# ---- Strategy ------------------------------------------------------------------------------------


def test_rules_round_trip_and_keep_the_users_order(tmp_path: Path) -> None:
    strategy = _strategy(spaces=[_rule([ATTENTION], ["fp8"]), _rule([MLP], ["mxfp4", "fp8"], allow_no_quant=False)])
    first, second = strategy.decision_space.module_search_spaces or ()
    assert first.allow_no_quant and first.quantization_formats == ("fp8",)
    assert not second.allow_no_quant and second.quantization_formats == ("mxfp4", "fp8")
    path = tmp_path / "strategy.json"
    strategy.save(path)
    assert MixedPrecisionStrategy.load(path) == strategy


@pytest.mark.parametrize(
    ("spaces", "message"),
    [
        ([], "module_search_spaces must not be empty"),
        ([{"module_name_patterns": [ATTENTION]}], "missing required fields"),
        ([_rule([], ["fp8"])], "module_name_patterns must not be empty"),
        ([_rule([""], ["fp8"])], "module_name_patterns must not contain empty values"),
        ([_rule([ATTENTION, ATTENTION], ["fp8"])], "module_name_patterns must not contain duplicates"),
        ([_rule([ATTENTION], [])], "quantization_formats must not be empty"),
        ([_rule([ATTENTION], ["fp8", "fp8"])], "quantization_formats must not contain duplicates"),
        ([_rule([ATTENTION], ["native"])], "at least one quantized scheme"),
        ([_rule([ATTENTION], ["nvfp4"])], "not supported on mi355"),
        ([_rule([ATTENTION], ["fp8"], allow_no_quant="no")], "must be a boolean"),
        ([_rule([ATTENTION], ["fp8"], extra=1)], "unknown fields"),
        ([_rule([ATTENTION], ["fp8"]), _rule([ATTENTION], ["mxfp4"])], "only one rule"),
        ([_rule([ATTENTION], ["native", "fp8"], allow_no_quant=False)], "lists native .* allow_no_quant to false"),
    ],
)
def test_strategy_rejects_invalid_rules(spaces: list[dict[str, Any]], message: str) -> None:
    with pytest.raises(SchemaValidationError, match=message):
        _strategy(spaces=spaces)


# ---- Decision Space ------------------------------------------------------------------------------


def test_matched_units_use_the_rule_and_the_others_use_the_global_set() -> None:
    space = build_decision_space(_model(), _strategy(spaces=[_rule([ATTENTION], ["fp8"])]))
    units = _units(space)
    assert units["model.layers.0.self_attn.q_proj"].allowed_schemes == ("native", "fp8")
    # Not matched and not excluded: searched over the hardware default set.
    assert units["model.layers.0.mlp.down_proj"].allowed_schemes == (
        "native",
        "fp8",
        "ptpc_fp8",
        "mxfp4_fp8",
        "mxfp4",
        "mxfp8_e4m3",
    )
    assert all(unit.allow_no_quant for unit in units.values())
    assert space.payload.supported_schemes == ("native", "fp8", "ptpc_fp8", "mxfp4_fp8", "mxfp4", "mxfp8_e4m3")


def test_global_set_and_rules_replace_each_other_and_supported_is_their_union() -> None:
    space = build_decision_space(_model(), _strategy(schemes=["mxfp4"], spaces=[_rule([ATTENTION], ["fp8"])]))
    units = _units(space)
    assert units["model.layers.1.self_attn.o_proj"].allowed_schemes == ("native", "fp8")
    assert units["model.layers.1.mlp.gate_proj"].allowed_schemes == ("native", "mxfp4")
    assert space.payload.supported_schemes == ("native", "fp8", "mxfp4")


def test_exclusions_win_over_rules() -> None:
    space = build_decision_space(
        _model(),
        _strategy(spaces=[_rule([ATTENTION], ["fp8"])], exclude_patterns=[MLP, "model.layers.1.self_attn.q_proj"]),
    )
    by_name = {module.name: module for module in space.payload.modules}
    assert by_name["model.layers.0.mlp.up_proj"].status is ModuleStatus.FORCED_NATIVE_USER
    assert by_name["model.layers.1.self_attn.q_proj"].status is ModuleStatus.FORCED_NATIVE_USER
    assert by_name["lm_head"].status is ModuleStatus.TEMPLATE_EXCLUDED
    assert sorted(_units(space)) == [
        f"model.layers.{layer}.self_attn.{proj}_proj"
        for layer in (0, 1)
        for proj in ("k", "o", "q", "v")
        if (layer, proj) != (1, "q")
    ]


def test_allow_no_quant_is_recorded_on_the_unit() -> None:
    space = build_decision_space(
        _model(), _strategy(spaces=[_rule([ATTENTION], ["fp8"], allow_no_quant=False)], exclude_patterns=[MLP])
    )
    for unit in space.payload.decision_units:
        assert unit.allowed_schemes == ("native", "fp8")
        assert not unit.allow_no_quant and unit.selectable_schemes == ("fp8",)


def test_decision_space_round_trips_with_rules(tmp_path: Path) -> None:
    strategy = _strategy(spaces=[_rule([ATTENTION], ["fp8"], allow_no_quant=False)])
    space = build_decision_space(_model(), strategy)
    path = tmp_path / "decision_space.json"
    space.save(path)
    loaded = DecisionSpace.load(path)
    assert loaded == space
    loaded.validate_compatibility(strategy)


def test_the_decision_space_records_each_rule_and_the_units_it_decides() -> None:
    space = build_decision_space(
        _model(),
        _strategy(
            schemes=["mxfp4"],
            spaces=[
                _rule([ATTENTION], ["fp8"]),
                _rule(["model.layers.0.mlp.*"], ["mxfp4", "fp8"], allow_no_quant=False),
            ],
        ),
    )
    attention, layer0_mlp = space.payload.module_search_spaces or ()
    assert attention.module_name_patterns == (ATTENTION,)
    assert attention.quantization_formats == ("native", "fp8") and attention.allow_no_quant
    assert attention.unit_ids == tuple(
        f"model.layers.{layer}.self_attn.{proj}_proj" for layer in (0, 1) for proj in ("k", "o", "q", "v")
    )
    assert layer0_mlp.quantization_formats == ("native", "fp8", "mxfp4") and not layer0_mlp.allow_no_quant
    assert layer0_mlp.unit_ids == tuple(f"model.layers.0.mlp.{proj}_proj" for proj in ("down", "gate", "up"))
    # Layer 1's MLP uses the global set and belongs to no record.
    assert "model.layers.1.mlp.up_proj" not in {unit for record in (attention, layer0_mlp) for unit in record.unit_ids}


def test_a_payload_whose_records_disagree_with_its_units_is_rejected() -> None:
    space = build_decision_space(_model(), _strategy(spaces=[_rule([ATTENTION], ["fp8"])]))
    (record,) = space.payload.module_search_spaces or ()
    for broken, message in (
        (replace(record, unit_ids=(*record.unit_ids, "zz.missing")), "distinct, existing units"),
        (replace(record, allow_no_quant=False), "does not follow its module_search_spaces rule"),
        (replace(record, quantization_formats=("native",)), "does not follow its module_search_spaces rule"),
    ):
        with pytest.raises(SchemaValidationError, match=message):
            replace(space.payload, module_search_spaces=(broken,))
    with pytest.raises(SchemaValidationError, match="omitted rather than empty"):
        replace(space.payload, module_search_spaces=())


@pytest.mark.parametrize(
    ("built", "now", "message"),
    [
        (
            {"spaces": [_rule([ATTENTION], ["fp8"])]},
            {"spaces": [_rule([ATTENTION], ["fp8"], allow_no_quant=False)]},
            r"module_search_spaces\[0\] \['\*\.self_attn\.\*'\] changed allow_no_quant from True to False\.",
        ),
        (
            {"spaces": [_rule([ATTENTION], ["fp8"])]},
            {"spaces": [_rule(["*.self_attn.*_proj"], ["fp8"])]},
            r"The module_search_spaces rules changed: this Decision Space was built with \[\['\*\.self_attn\.\*'\]\], "
            r"but the Strategy now has \[\['\*\.self_attn\.\*_proj'\]\]\.",
        ),
        (
            {"spaces": [_rule([ATTENTION], ["fp8"])]},
            {},
            r"The Strategy no longer has module_search_spaces; this Decision Space was built with 1\.",
        ),
        (
            {},
            {"spaces": [_rule([ATTENTION], ["fp8"])]},
            r"The Strategy now has 1 module_search_spaces rule\(s\); this Decision Space was built without\.",
        ),
    ],
)
def test_a_changed_rule_is_named_in_the_compatibility_error(
    built: dict[str, Any], now: dict[str, Any], message: str
) -> None:
    space = build_decision_space(_model(), _strategy(**built))
    with pytest.raises(ArtifactCompatibilityError, match=rf"inputs.*{message} Regenerate"):
        space.validate_compatibility(_strategy(**now))


def test_a_rule_that_forbids_native_needs_a_scheme_the_shapes_support() -> None:
    # MXFP4 needs input dimensions divisible by 32; down_proj's is 64, q_proj's 32, so build a model with 16.
    class Narrow(_Qwen3Like):
        def __init__(self) -> None:
            super().__init__(num_layers=1)
            self.model.layers[0].self_attn.q_proj = nn.Linear(16, 16, bias=False).to(torch.bfloat16)

    with pytest.raises(SchemaValidationError, match="forbids native, but none of its schemes"):
        build_decision_space(
            Narrow(), _strategy(spaces=[_rule(["*.q_proj"], ["mxfp4"], allow_no_quant=False)], exclude_patterns=[MLP])
        )
    # Allowing native does not help: the rule would search nothing.
    with pytest.raises(SchemaValidationError, match=r"offers none of its schemes \['mxfp4'\] to any of its 1"):
        build_decision_space(Narrow(), _strategy(spaces=[_rule(["*.q_proj"], ["mxfp4"])]))


def test_a_scheme_some_units_cannot_take_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    class Narrow(_Qwen3Like):
        def __init__(self) -> None:
            super().__init__(num_layers=1)
            self.model.layers[0].self_attn.q_proj = nn.Linear(16, 16, bias=False).to(torch.bfloat16)

    warnings: list[str] = []
    monkeypatch.setattr(
        decision_space_module.logger, "warning", lambda message, *args, **kwargs: warnings.append(message)
    )
    space = build_decision_space(Narrow(), _strategy(spaces=[_rule([ATTENTION], ["fp8", "mxfp4"])]))
    units = _units(space)
    assert units["model.layers.0.self_attn.q_proj"].allowed_schemes == ("native", "fp8")
    assert units["model.layers.0.self_attn.k_proj"].allowed_schemes == ("native", "fp8", "mxfp4")
    (warning,) = warnings
    assert "cannot offer some of its schemes to its 4 Decision Unit(s)" in warning
    assert warning.endswith("not offered: mxfp4 to 1 unit(s).")


def test_rule_patterns_must_match_and_must_not_overlap() -> None:
    with pytest.raises(SchemaValidationError, match=r"did not match any Linear module: \['\*\.experts\.\*'\]"):
        build_decision_space(_model(), _strategy(spaces=[_rule([ATTENTION, "*.experts.*"], ["fp8"])]))
    with pytest.raises(SchemaValidationError, match="matched by more than one module_search_spaces rule"):
        build_decision_space(_model(), _strategy(spaces=[_rule([ATTENTION], ["fp8"]), _rule(["*.q_proj"], ["mxfp4"])]))


def test_a_rule_that_decides_no_unit_is_rejected() -> None:
    # Every module the second rule matches is excluded, and exclusions win: the rule would be dropped silently.
    with pytest.raises(
        SchemaValidationError,
        match=r"module_search_spaces\[1\] \['\*\.mlp\.\*'\] decides no Decision Unit: the 6 module\(s\) it matches "
        r"are all excluded or forced native \(\{'forced_native_user': 6\}\)",
    ):
        build_decision_space(
            _model(),
            _strategy(spaces=[_rule([ATTENTION], ["fp8"]), _rule([MLP], ["mxfp4"])], exclude_patterns=[MLP]),
        )
    # The same when every rule is emptied, which leaves nothing to search.
    with pytest.raises(SchemaValidationError, match=r"module_search_spaces\[0\] .* decides no Decision Unit"):
        build_decision_space(
            _model(), _strategy(spaces=[_rule([ATTENTION], ["fp8"])], exclude_patterns=[ATTENTION, MLP])
        )


def test_a_rule_that_also_matches_excluded_modules_warns(monkeypatch: pytest.MonkeyPatch) -> None:
    warnings: list[str] = []
    monkeypatch.setattr(
        decision_space_module.logger, "warning", lambda message, *args, **kwargs: warnings.append(message)
    )
    # The rule still decides layer 1's attention; layer 0's is excluded, so it stays native and the rule says so.
    space = build_decision_space(
        _model(), _strategy(spaces=[_rule([ATTENTION], ["fp8"])], exclude_patterns=["model.layers.0.self_attn.*"])
    )
    units = _units(space)
    assert "model.layers.0.self_attn.q_proj" not in units
    assert units["model.layers.1.self_attn.q_proj"].allowed_schemes == ("native", "fp8")
    (warning,) = warnings
    assert warning.startswith("module_search_spaces[0] ['*.self_attn.*'] also matches 4 module(s) that are excluded")
    assert "{'forced_native_user': 4}" in warning and "model.layers.0.self_attn.k_proj" in warning
    # A rule that matches only modules it decides does not warn.
    warnings.clear()
    build_decision_space(_model(), _strategy(spaces=[_rule([ATTENTION], ["fp8"])]))
    assert warnings == []


def test_a_rule_whose_fused_groups_are_all_forced_native_is_rejected() -> None:
    # Excluding k_proj forces every q/k/v group native under vLLM, so a rule over q/k/v decides nothing.
    with pytest.raises(
        SchemaValidationError,
        match=r"decides no Decision Unit: the 4 module\(s\) it matches are all excluded or forced native "
        r"\(\{'forced_native_deployment': 4\}\)",
    ):
        build_decision_space(
            _model(),
            _strategy(
                spaces=[_rule(["*.q_proj", "*.v_proj"], ["fp8"])],
                exclude_patterns=["*.k_proj"],
                deployment_backend="vllm",
            ),
        )


def test_supported_schemes_list_only_the_sets_some_unit_uses() -> None:
    # Every module no rule matches is excluded, so the default global set is not searched and is not reported.
    only_attention = build_decision_space(
        _model(), _strategy(spaces=[_rule([ATTENTION], ["fp8"])], exclude_patterns=[MLP])
    )
    assert only_attention.payload.supported_schemes == ("native", "fp8")
    only_attention.validate_compatibility(_strategy(spaces=[_rule([ATTENTION], ["fp8"])], exclude_patterns=[MLP]))
    # Changing a rule's set invalidates the Decision Space, and the error says which rule changed how.
    with pytest.raises(
        ArtifactCompatibilityError,
        match=r"inputs.*module_search_spaces\[0\] \['\*\.self_attn\.\*'\] changed its schemes from \(native, fp8\) to "
        r"\(native, mxfp4\)\. Regenerate",
    ):
        only_attention.validate_compatibility(_strategy(spaces=[_rule([ATTENTION], ["mxfp4"])], exclude_patterns=[MLP]))
    # A change elsewhere is not misreported as one of the candidate schemes.
    with pytest.raises(ArtifactCompatibilityError, match="inputs") as excinfo:
        only_attention.validate_compatibility(
            _strategy(spaces=[_rule([ATTENTION], ["fp8"])], exclude_patterns=[MLP, "model.layers.0.self_attn.q_proj"])
        )
    assert "candidate schemes changed" not in str(excinfo.value)
    # Units that use the global set keep it in the union.
    mixed = build_decision_space(_model(), _strategy(schemes=["mxfp4"], spaces=[_rule([ATTENTION], ["fp8"])]))
    assert mixed.payload.supported_schemes == ("native", "fp8", "mxfp4")


def test_vllm_fused_groups_must_be_matched_by_one_rule() -> None:
    with pytest.raises(SchemaValidationError, match="split across module_search_spaces rules"):
        build_decision_space(_model(), _strategy(spaces=[_rule(["*.q_proj"], ["fp8"])], deployment_backend="vllm"))
    with pytest.raises(SchemaValidationError, match="split across module_search_spaces rules"):
        build_decision_space(
            _model(),
            _strategy(
                spaces=[_rule(["*.q_proj"], ["fp8"]), _rule(["*.k_proj", "*.v_proj"], ["mxfp4"])],
                deployment_backend="vllm",
            ),
        )
    # Matching the whole group is fine, and so is a group a user exclusion forces native while the rule still
    # decides other units (o_proj here).
    space = build_decision_space(_model(), _strategy(spaces=[_rule([ATTENTION], ["fp8"])], deployment_backend="vllm"))
    assert _units(space)["model.layers.0.self_attn.qkv_proj"].allowed_schemes == ("native", "fp8")
    excluded = build_decision_space(
        _model(),
        _strategy(spaces=[_rule([ATTENTION], ["fp8"])], exclude_patterns=["*.k_proj"], deployment_backend="vllm"),
    )
    by_name = {module.name: module for module in excluded.payload.modules}
    assert by_name["model.layers.0.self_attn.q_proj"].status is ModuleStatus.FORCED_NATIVE_DEPLOYMENT
    assert _units(excluded)["model.layers.0.self_attn.o_proj"].allowed_schemes == ("native", "fp8")


def test_fingerprint_ignores_scheme_order_and_native_but_not_rules() -> None:
    base = build_decision_space(_model(), _strategy(spaces=[_rule([ATTENTION], ["fp8", "mxfp4"])]))
    spelled = build_decision_space(_model(), _strategy(spaces=[_rule([ATTENTION], ["native", "mxfp4", "fp8"])]))
    assert spelled.artifact_id == base.artifact_id
    base.validate_compatibility(_strategy(spaces=[_rule([ATTENTION], ["mxfp4", "fp8"])]))
    for changed in (
        _strategy(spaces=[_rule([ATTENTION], ["fp8"])]),
        _strategy(spaces=[_rule([ATTENTION], ["fp8", "mxfp4"], allow_no_quant=False)]),
        _strategy(spaces=[_rule(["*.self_attn.*_proj"], ["fp8", "mxfp4"])]),
        _strategy(),
    ):
        with pytest.raises(ArtifactCompatibilityError, match="inputs"):
            base.validate_compatibility(changed)


def test_without_rules_the_decision_space_is_unchanged() -> None:
    space = build_decision_space(_model(), _strategy())
    assert "module_search_spaces" not in space.artifact.payload
    assert all("allow_no_quant" not in unit for unit in space.artifact.payload["decision_units"])  # type: ignore[union-attr]


# ---- Search --------------------------------------------------------------------------------------


def test_search_only_attention() -> None:
    # Attention is 1/3 of the searched weights here; MLP stays native, so the budget is between 13.3 and 16.
    space, assignment = _search(_strategy(spaces=[_rule([ATTENTION], ["fp8"])], exclude_patterns=[MLP], budget=14.5))
    attention = {name: scheme for name, scheme in assignment.items() if ".self_attn." in name}
    assert set(attention.values()) == {"native", "fp8"}
    assert all(scheme == "native" for name, scheme in assignment.items() if ".self_attn." not in name)


def test_search_never_selects_native_when_a_rule_forbids_it() -> None:
    strategy = _strategy(
        spaces=[_rule([ATTENTION], ["fp8"], allow_no_quant=False)], exclude_patterns=[MLP], budget=15.9
    )
    _, assignment = _search(strategy)
    # A single scheme without native fixes the matched modules to it, even when the budget would allow native.
    assert all(scheme == "fp8" for name, scheme in assignment.items() if ".self_attn." in name)
    assert all(scheme == "native" for name, scheme in assignment.items() if ".self_attn." not in name)


def test_forbidding_native_raises_the_minimum_budget() -> None:
    strategy = _strategy(
        spaces=[_rule([ATTENTION], ["fp8"], allow_no_quant=False)], exclude_patterns=[MLP], budget=12.0
    )
    with pytest.raises(InfeasibleBudgetError, match="minimum"):
        _search(strategy)


def test_search_keeps_each_unit_within_its_own_candidates() -> None:
    _, assignment = _search(_strategy(schemes=["mxfp4"], spaces=[_rule([ATTENTION], ["fp8"])], budget=8.0))
    assert {scheme for name, scheme in assignment.items() if ".self_attn." in name} <= {"native", "fp8"}
    assert {scheme for name, scheme in assignment.items() if ".mlp." in name} <= {"native", "mxfp4"}
    assert "fp8" in assignment.values() and "mxfp4" in assignment.values()


# ---- Top-K diversity -----------------------------------------------------------------------------

# Attention (8 units) fixed to FP8 and layer 0's MLP (3 units) searched over the default set: 11 units, 3 can change.
_FIXED_ATTENTION_AND_ONE_MLP = {
    "spaces": [_rule([ATTENTION], ["fp8"], allow_no_quant=False)],
    "exclude_patterns": ["model.layers.1.mlp.*"],
    "budget": 13.0,
}


def test_units_that_cannot_change_are_not_high_impact_units() -> None:
    _, candidates = _candidates(_strategy(**_FIXED_ATTENTION_AND_ONE_MLP, num_candidates=3))  # type: ignore[arg-type]
    # 30% of 11 units is 3, all taken from the MLP units that can change.
    assert candidates.payload.diversity_unit_ids == tuple(
        f"model.layers.0.mlp.{proj}_proj" for proj in ("down", "gate", "up")
    )
    assert len(candidates.payload.candidates) == 3


def test_a_diversity_that_only_fixed_units_could_meet_is_rejected_up_front() -> None:
    # Counting the 8 fixed units, 4 differences out of 11 high-impact units would pass the pre-check and search would
    # silently stop after one candidate; only the 3 units that can change count.
    strategy = _strategy(
        **_FIXED_ATTENTION_AND_ONE_MLP,  # type: ignore[arg-type]
        num_candidates=3,
        diversity={"high_impact_fraction": 1.0, "min_high_impact_differences": 4},
    )
    with pytest.raises(SchemaValidationError, match="min_high_impact_differences=4 exceeds the 3 selected"):
        _candidates(strategy)


def test_when_no_unit_can_change_search_returns_the_only_assignment() -> None:
    strategy = _strategy(
        spaces=[_rule([ATTENTION], ["fp8"], allow_no_quant=False)],
        exclude_patterns=[MLP],
        budget=15.9,
        num_candidates=3,
    )
    _, candidates = _candidates(strategy)
    assert len(candidates.payload.candidates) == 1
    assert candidates.payload.termination_reason is SearchTerminationReason.SEARCH_SPACE_EXHAUSTED
