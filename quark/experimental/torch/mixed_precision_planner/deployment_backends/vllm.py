#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""vLLM deployment backend: fused QKV, gate/up and Gated DeltaNet input projections, one scheme per FusedMoE layer."""

from __future__ import annotations

import re

from ..errors import SchemaValidationError
from ..quantizable_modules import QuantizableModule
from .base import DeploymentBackend, DeploymentGroup

_VLLM_FUSIONS = {
    "q_proj": ("qkv_proj", ("q_proj", "k_proj", "v_proj")),
    "k_proj": ("qkv_proj", ("q_proj", "k_proj", "v_proj")),
    "v_proj": ("qkv_proj", ("q_proj", "k_proj", "v_proj")),
    "gate_proj": ("gate_up_proj", ("gate_proj", "up_proj")),
    "up_proj": ("gate_up_proj", ("gate_proj", "up_proj")),
    # Qwen3.5 Gated DeltaNet: vLLM stacks the separate HF input projections into ``in_proj_qkvz`` and ``in_proj_ba``.
    "in_proj_qkv": ("in_proj_qkvz", ("in_proj_qkv", "in_proj_z")),
    "in_proj_z": ("in_proj_qkvz", ("in_proj_qkv", "in_proj_z")),
    "in_proj_b": ("in_proj_ba", ("in_proj_b", "in_proj_a")),
    "in_proj_a": ("in_proj_ba", ("in_proj_b", "in_proj_a")),
}
# Children of an attention module whose q/k projections vLLM folds into the parent's fused ``qkv_proj``:
# MiniMax-M3's sparse-attention indexer (``index_q_proj``/``index_k_proj`` in vLLM).
_VLLM_QKV_FOLDED_CHILDREN = ("indexer",)
_QKV_LEAVES = ("q_proj", "k_proj", "v_proj")
# One routed expert of a ``QuarkExperts`` module: ``<moe>.experts.<index>.<projection>``.
_ROUTED_EXPERT = re.compile(r"^(?P<experts>.+\.experts)\.\d+\.[^.]+$")


def _group_id(name: str) -> tuple[str, tuple[str, ...] | None]:
    parent, separator, leaf = name.rpartition(".")
    attention, _, child = parent.rpartition(".")
    if child in _VLLM_QKV_FOLDED_CHILDREN and leaf in ("q_proj", "k_proj"):
        return f"{attention}.qkv_proj", tuple(f"{attention}.{expected}" for expected in _QKV_LEAVES)
    fusion = _VLLM_FUSIONS.get(leaf)
    if fusion is None:
        return name, None
    fused_leaf, expected_leaves = fusion
    prefix = f"{parent}." if separator else ""
    return prefix + fused_leaf, tuple(prefix + expected for expected in expected_leaves)


class VllmDeploymentBackend(DeploymentBackend):
    """Groups modules the way vLLM serves them.

    ``q/k/v_proj``, ``gate/up_proj``, and the Gated DeltaNet ``in_proj_qkv/z`` and ``in_proj_b/a`` are each one fused
    weight; a sparse-attention ``indexer``'s q/k projections join
    their attention's ``qkv_proj``. All routed experts of one MoE layer form one unfused group, because vLLM's FusedMoE applies one
    quantization scheme to the whole layer, so its experts cannot be decided separately.
    """

    def build_groups(self, modules: tuple[QuantizableModule, ...]) -> tuple[DeploymentGroup, ...]:
        names = {module.name for module in modules}
        grouped: dict[str, list[str]] = {}
        expert_unit_ids: set[str] = set()
        expected_by_target: dict[str, tuple[str, ...]] = {}
        for module in modules:
            expert_match = _ROUTED_EXPERT.match(module.name)
            if expert_match is not None:
                unit_id = expert_match["experts"]
                expert_unit_ids.add(unit_id)
                grouped.setdefault(unit_id, []).append(module.name)
                continue
            unit_id, expected = _group_id(module.name)
            grouped.setdefault(unit_id, []).append(module.name)
            if expected is not None:
                expected_by_target[unit_id] = expected

        incomplete = {
            target: sorted(set(expected) - names)
            for target, expected in expected_by_target.items()
            if set(expected) - names
        }
        if incomplete:
            raise SchemaValidationError(f"Fusion constraint groups are incomplete: {incomplete}.")

        return tuple(
            DeploymentGroup(
                unit_id=target,
                members=tuple(sorted(members)),
                fused=len(members) > 1 and target not in expert_unit_ids,
            )
            for target, members in sorted(grouped.items())
        )


__all__ = ["VllmDeploymentBackend"]
