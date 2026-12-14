#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Unit tests for the fnmatch-wildcard MoE per-expert scaling entries in algo_configs.

The AWQ / SmoothQuant / AutoSmoothQuant configs express per-expert scaling groups as a
single wildcard entry (e.g. ``mlp.experts.*.down_proj``) instead of a ``range(N)``
comprehension. ``get_layers_for_scaling`` routes such an entry through its MoE branch,
which re-derives each expert's prefix from the matched key and appends the bare-leaf
``prev_op`` / ``inp`` names.

These tests drive the *shipped* map entries against a stand-in decoder layer whose module
structure is fixed ground truth -- the real HF architecture, declared independently of the
config. A typo in the real ``algo_configs.py`` (a wrong ``prev_op`` / ``inp`` leaf, a
broken glob) then fails to bind against the fixed model and the test fails, rather than
silently passing. Each ``MoeCase`` covers one shipped wildcard form, including the grok
``prev_op: "linear"`` / ``moe_block.experts.*.linear_1`` shape.
"""

from dataclasses import dataclass

import pytest
import torch
import torch.nn as nn

from quark.common.utils.testing_utils import torch_device
from quark.torch.algorithm.utils.prepare import get_layers_for_scaling
from quark.torch.quantization.config.algo_configs import AUTOSMOOTHQUANT_MAP, AWQ_MAP, SQ_MAP

HIDDEN = 8
INTER = 16


@dataclass(frozen=True)
class MoeCase:
    """Ground-truth architecture for one shipped MoE wildcard config, declared independently of it.

    ``container`` is the ModuleList holding the experts; ``leaves`` are the Linear submodule
    names each expert actually exposes on the real model. ``prev_leaf`` / ``layer_leaf`` /
    ``inp_leaf`` are the bindings the shipped config MUST resolve to -- if the config's
    ``prev_op`` / ``layers`` / ``inp`` drift from these real leaf names, the group fails to
    bind and the test fails.
    """

    id: str
    cfg_map: dict
    model_type: str
    container: str
    leaves: tuple[str, ...]
    prev_leaf: str
    layer_leaf: str
    inp_leaf: str


MOE_CASES = [
    MoeCase(
        "qwen2_moe-awq",
        AWQ_MAP,
        "qwen2_moe",
        "mlp.experts",
        ("up_proj", "down_proj"),
        "up_proj",
        "down_proj",
        "down_proj",
    ),
    MoeCase(
        "grok-1-awq", AWQ_MAP, "grok-1", "moe_block.experts", ("linear", "linear_1"), "linear", "linear_1", "linear_1"
    ),
    MoeCase(
        "grok-1-sq", SQ_MAP, "grok-1", "moe_block.experts", ("linear", "linear_1"), "linear", "linear_1", "linear_1"
    ),
    MoeCase(
        "qwen3_moe-asq",
        AUTOSMOOTHQUANT_MAP,
        "qwen3_moe",
        "mlp.experts",
        ("up_proj", "down_proj"),
        "up_proj",
        "down_proj",
        "down_proj",
    ),
]
_CASE_IDS = [c.id for c in MOE_CASES]


def _wildcard_entry(scaling_layers: list[dict[str, object]]) -> dict[str, object]:
    """Return the single MoE per-expert entry (the one whose layer pattern contains ``*``)."""
    wildcard = [e for e in scaling_layers if any("*" in str(name) for name in e["layers"])]
    assert len(wildcard) == 1, f"expected exactly one MoE wildcard entry, found {len(wildcard)}"
    return wildcard[0]


def _build_layer(case: MoeCase, num_experts: int) -> nn.Module:
    """Build a decoder layer exposing ``<container>.<i>.<leaf>`` linears -- fixed ground truth."""

    class Expert(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            for leaf in case.leaves:
                setattr(self, leaf, nn.Linear(HIDDEN, HIDDEN, bias=False))

    layer = nn.Module()
    parent = layer
    segments = case.container.split(".")
    for seg in segments[:-1]:
        child = nn.Module()
        setattr(parent, seg, child)
        parent = child
    setattr(parent, segments[-1], nn.ModuleList([Expert() for _ in range(num_experts)]))
    return layer.to(torch_device)


def _build_input_feat(module: nn.Module) -> dict[str, torch.Tensor]:
    return {name: torch.zeros(1, device=torch_device) for name, m in module.named_modules() if isinstance(m, nn.Linear)}


def _loop_form(case: MoeCase, num_experts: int) -> list[dict[str, object]]:
    return [
        {
            "prev_op": f"{case.container}.{i}.{case.prev_leaf}",
            "layers": [f"{case.container}.{i}.{case.layer_leaf}"],
            "inp": f"{case.container}.{i}.{case.inp_leaf}",
        }
        for i in range(num_experts)
    ]


def _group_key(group: dict[str, object]) -> tuple[int, tuple[int, ...], int]:
    return (id(group["prev_op"]), tuple(id(x) for x in group["layers"]), id(group["inp"]))


@pytest.mark.parametrize("case", MOE_CASES, ids=_CASE_IDS)
def test_shipped_wildcard_entry_expands_one_group_per_expert(case: MoeCase):
    entry = _wildcard_entry(case.cfg_map[case.model_type].scaling_layers)
    num_experts = 5
    layer = _build_layer(case, num_experts)
    input_feat = _build_input_feat(layer)

    groups = get_layers_for_scaling(layer, input_feat, module_kwargs={}, scaling_layers=[entry])

    assert len(groups) == num_experts
    experts = layer.get_submodule(case.container)
    for i, expert in enumerate(experts):
        scaled = getattr(expert, case.layer_leaf)
        prev = getattr(expert, case.prev_leaf)
        matching = [g for g in groups if g["layers"][0] is scaled]
        assert len(matching) == 1, f"expert {i} {case.layer_leaf} should appear in exactly one group"
        assert matching[0]["prev_op"] is prev
        assert matching[0]["inp"] is input_feat[f"{case.container}.{i}.{case.inp_leaf}"]


@pytest.mark.parametrize("case", MOE_CASES, ids=_CASE_IDS)
def test_shipped_wildcard_entry_matches_explicit_loop(case: MoeCase):
    entry = _wildcard_entry(case.cfg_map[case.model_type].scaling_layers)
    num_experts = 5
    layer = _build_layer(case, num_experts)
    input_feat = _build_input_feat(layer)

    wildcard = get_layers_for_scaling(layer, input_feat, module_kwargs={}, scaling_layers=[entry])
    loop = get_layers_for_scaling(layer, input_feat, module_kwargs={}, scaling_layers=_loop_form(case, num_experts))

    # Same module bindings regardless of ordering: wildcard is a drop-in for the range() loop.
    assert {_group_key(g) for g in wildcard} == {_group_key(g) for g in loop}
    assert len(wildcard) == len(loop) == num_experts


@pytest.mark.parametrize("case", MOE_CASES, ids=_CASE_IDS)
def test_shipped_wildcard_entry_scales_to_expert_count(case: MoeCase):
    entry = _wildcard_entry(case.cfg_map[case.model_type].scaling_layers)
    # The wildcard is independent of any hard-coded expert count: it adapts to the model.
    for num_experts in (1, 3, 16):
        layer = _build_layer(case, num_experts)
        input_feat = _build_input_feat(layer)
        groups = get_layers_for_scaling(layer, input_feat, module_kwargs={}, scaling_layers=[entry])
        assert len(groups) == num_experts


if __name__ == "__main__":
    for _case in MOE_CASES:
        test_shipped_wildcard_entry_expands_one_group_per_expert(_case)
        test_shipped_wildcard_entry_matches_explicit_loop(_case)
        test_shipped_wildcard_entry_scales_to_expert_count(_case)
