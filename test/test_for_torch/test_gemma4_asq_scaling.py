#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Unit tests for the shipped gemma4 AutoSmoothQuant scaling configs (QUARK-1148).

Both configs smooth ONLY the MLP (never attention, because gemma4's QK-norm distorts the
attention activation-magnitude signal). Two ``model_type`` keys cover the gemma4 family:

  * ``gemma4`` -- the 26B MoE, whose decoder layer carries a dense shared ``mlp.*`` branch plus
    ``experts.*`` routed experts. The wildcard ``experts.*.down_proj`` entry expands to one group
    per expert, and no-ops when the same config is applied to a dense (expert-free) layer.
  * ``gemma4_unified`` -- the dense E-series (E2B/E4B/31B), whose decoder layer has only ``mlp.*``
    and no ``experts``. It carries just the two dense MLP entries (no wildcard).

These tests drive the real configs (not a hand-written copy) through ``get_layers_for_scaling`` to
lock in that behaviour and guard against a reintroduced hard-coded expert count.
"""

import torch
import torch.nn as nn

from quark.common.utils.testing_utils import torch_device
from quark.torch.algorithm.utils.prepare import get_layers_for_scaling
from quark.torch.quantization.config.algo_configs import AUTOSMOOTHQUANT_MAP

HIDDEN = 8
INTER = 16


class MLP(nn.Module):
    """The always-on dense FFN branch (Gemma4TextMLP): shared expert on the MoE, sole MLP on E-series."""

    def __init__(self) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(HIDDEN, INTER, bias=False)
        self.up_proj = nn.Linear(HIDDEN, INTER, bias=False)
        self.down_proj = nn.Linear(INTER, HIDDEN, bias=False)


class Expert(nn.Module):
    """A routed expert FFN for the gemma4 MoE variant (Gemma4SparseMoeBlock)."""

    def __init__(self) -> None:
        super().__init__()
        self.up_proj = nn.Linear(HIDDEN, INTER, bias=False)
        self.down_proj = nn.Linear(INTER, HIDDEN, bias=False)


class Gemma4DecoderLayer(nn.Module):
    """Stand-in gemma4 decoder layer. ``num_experts=0`` models the dense E-series (no routed experts)."""

    def __init__(self, num_experts: int) -> None:
        super().__init__()
        self.pre_feedforward_layernorm = nn.RMSNorm(HIDDEN)
        self.mlp = MLP()
        if num_experts > 0:
            self.experts = nn.ModuleList([Expert() for _ in range(num_experts)])


def _build_input_feat(module: nn.Module) -> dict[str, torch.Tensor]:
    """Map every Linear submodule name to a placeholder hooked-input tensor, as the algorithm would."""
    return {name: torch.zeros(1, device=torch_device) for name, m in module.named_modules() if isinstance(m, nn.Linear)}


def _scaling_layers(model_type: str = "gemma4") -> list[dict[str, object]]:
    """Return the shipped ``scaling_layers`` for the given gemma4 AutoSmoothQuant config."""
    return AUTOSMOOTHQUANT_MAP[model_type].scaling_layers


def test_gemma4_asq_moe_expands_dense_plus_per_expert():
    """MoE layer: the gemma4 config yields the 2 dense MLP groups plus one group per routed expert."""
    num_experts = 5
    layer = Gemma4DecoderLayer(num_experts).to(torch_device)
    input_feat = _build_input_feat(layer)

    groups = get_layers_for_scaling(layer, input_feat, module_kwargs={}, scaling_layers=_scaling_layers())

    # 2 dense MLP groups + one per expert.
    assert len(groups) == 2 + num_experts

    # Dense entry 1: gate/up bound, prev_op is the pre-FFN norm, module2inspect is the shared mlp.
    dense_gate_up = [g for g in groups if g["layers"] == [layer.mlp.gate_proj, layer.mlp.up_proj]]
    assert len(dense_gate_up) == 1
    assert dense_gate_up[0]["prev_op"] is layer.pre_feedforward_layernorm
    assert dense_gate_up[0]["module2inspect"] is layer.mlp

    # Dense entry 2: mlp.up_proj -> mlp.down_proj.
    dense_down = [g for g in groups if g["layers"] == [layer.mlp.down_proj]]
    assert len(dense_down) == 1
    assert dense_down[0]["prev_op"] is layer.mlp.up_proj

    # Per-expert entry 3: each expert's own up_proj (prev_op) and down_proj, and NOT the shared mlp.down_proj.
    for i, expert in enumerate(layer.experts):
        matching = [g for g in groups if g["layers"] == [expert.down_proj]]
        assert len(matching) == 1, f"expert {i} down_proj should appear in exactly one group"
        assert matching[0]["prev_op"] is expert.up_proj
        assert matching[0]["inp"] is input_feat[f"experts.{i}.down_proj"]


def test_gemma4_asq_wildcard_no_ops_on_expert_free_layer():
    """The gemma4 config's wildcard entry no-ops on an expert-free layer, leaving the two dense MLP groups."""
    layer = Gemma4DecoderLayer(num_experts=0).to(torch_device)
    input_feat = _build_input_feat(layer)

    groups = get_layers_for_scaling(layer, input_feat, module_kwargs={}, scaling_layers=_scaling_layers())

    assert len(groups) == 2
    assert [layer.mlp.gate_proj, layer.mlp.up_proj] in [g["layers"] for g in groups]
    assert [layer.mlp.down_proj] in [g["layers"] for g in groups]


def test_gemma4_unified_asq_dense_variant_has_two_mlp_groups():
    """gemma4_unified (dense E-series): the config carries exactly the two dense MLP groups, no expert entry."""
    layer = Gemma4DecoderLayer(num_experts=0).to(torch_device)
    input_feat = _build_input_feat(layer)

    groups = get_layers_for_scaling(
        layer, input_feat, module_kwargs={}, scaling_layers=_scaling_layers("gemma4_unified")
    )

    assert len(groups) == 2
    dense_gate_up = [g for g in groups if g["layers"] == [layer.mlp.gate_proj, layer.mlp.up_proj]]
    assert len(dense_gate_up) == 1
    assert dense_gate_up[0]["prev_op"] is layer.pre_feedforward_layernorm
    assert dense_gate_up[0]["module2inspect"] is layer.mlp

    dense_down = [g for g in groups if g["layers"] == [layer.mlp.down_proj]]
    assert len(dense_down) == 1
    assert dense_down[0]["prev_op"] is layer.mlp.up_proj


def test_gemma4_asq_scales_to_expert_count():
    """The gemma4 wildcard adapts to the model's expert count -- no hard-coded 128."""
    for num_experts in (1, 3, 16):
        layer = Gemma4DecoderLayer(num_experts).to(torch_device)
        input_feat = _build_input_feat(layer)
        groups = get_layers_for_scaling(layer, input_feat, module_kwargs={}, scaling_layers=_scaling_layers())
        assert len(groups) == 2 + num_experts


if __name__ == "__main__":
    test_gemma4_asq_moe_expands_dense_plus_per_expert()
    test_gemma4_asq_wildcard_no_ops_on_expert_free_layer()
    test_gemma4_unified_asq_dense_variant_has_two_mlp_groups()
    test_gemma4_asq_scales_to_expert_count()
