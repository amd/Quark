#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from __future__ import annotations

import pytest

from quark.experimental.torch.mixed_precision_planner.deployment_backends import (
    DEPLOYMENT_BACKENDS,
    DeploymentBackend,
    get_deployment_backend,
)
from quark.experimental.torch.mixed_precision_planner.errors import SchemaValidationError
from quark.experimental.torch.mixed_precision_planner.mixed_precision_strategy import DeploymentBackendName
from quark.experimental.torch.mixed_precision_planner.quantizable_modules import ModuleStatus, QuantizableModule

_MODULE_NAMES = (
    "lm_head",
    "model.layers.0.self_attn.q_proj",
    "model.layers.0.self_attn.k_proj",
    "model.layers.0.self_attn.v_proj",
    "model.layers.0.self_attn.o_proj",
    "model.layers.0.self_attn.indexer.q_proj",
    "model.layers.0.self_attn.indexer.k_proj",
    "model.layers.0.mlp.gate_proj",
    "model.layers.0.mlp.up_proj",
    "model.layers.0.mlp.down_proj",
    "model.layers.2.linear_attn.in_proj_qkv",
    "model.layers.2.linear_attn.in_proj_z",
    "model.layers.2.linear_attn.in_proj_b",
    "model.layers.2.linear_attn.in_proj_a",
    "model.layers.2.linear_attn.out_proj",
    *(
        f"model.layers.1.mlp.experts.{expert}.{projection}"
        for expert in range(2)
        for projection in ("gate_proj", "up_proj", "down_proj")
    ),
)


def _module(name: str) -> QuantizableModule:
    return QuantizableModule(
        name=name,
        weight_shape=(32, 32),
        source_dtype="bfloat16",
        num_params=1024,
        layer_index=0,
        storage_id=f"sha256:{name}",
        storage_offset=0,
        weight_stride=(32, 1),
        storage_aliases=(f"{name}.weight",),
        status=ModuleStatus.SEARCHABLE,
    )


def test_every_backend_name_maps_to_its_implementation() -> None:
    assert set(DEPLOYMENT_BACKENDS) == set(DeploymentBackendName)
    for name, backend_cls in DEPLOYMENT_BACKENDS.items():
        assert issubclass(backend_cls, DeploymentBackend)
        assert isinstance(get_deployment_backend(name.value), backend_cls)


def test_unknown_backend_is_rejected() -> None:
    with pytest.raises(SchemaValidationError, match="Unsupported deployment backend"):
        get_deployment_backend("other")


@pytest.mark.parametrize("name", list(DeploymentBackendName))
def test_backend_groups_satisfy_the_decision_unit_contract(name: DeploymentBackendName) -> None:
    modules = tuple(_module(module_name) for module_name in _MODULE_NAMES)
    groups = get_deployment_backend(name.value).build_groups(modules)

    unit_ids = [group.unit_id for group in groups]
    assert unit_ids == sorted(set(unit_ids))
    members = [member for group in groups for member in group.members]
    assert sorted(members) == sorted(_MODULE_NAMES)
    for group in groups:
        assert group.members == tuple(sorted(set(group.members)))
        assert not group.fused or len(group.members) > 1


def test_no_fusion_and_vllm_grouping() -> None:
    modules = tuple(_module(module_name) for module_name in _MODULE_NAMES)
    no_fusion = get_deployment_backend("no_fusion").build_groups(modules)
    assert all(len(group.members) == 1 and not group.fused for group in no_fusion)

    vllm = {group.unit_id: group for group in get_deployment_backend("vllm").build_groups(modules)}
    assert vllm["model.layers.0.self_attn.qkv_proj"].fused
    # vLLM's MiniMax-M3 folds the indexer's q/k projections into the attention's fused qkv_proj.
    assert vllm["model.layers.0.self_attn.qkv_proj"].members == (
        "model.layers.0.self_attn.indexer.k_proj",
        "model.layers.0.self_attn.indexer.q_proj",
        "model.layers.0.self_attn.k_proj",
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.self_attn.v_proj",
    )
    assert vllm["model.layers.0.mlp.gate_up_proj"].fused
    experts = vllm["model.layers.1.mlp.experts"]
    assert not experts.fused
    assert len(experts.members) == 6
    # vLLM's Qwen3.5 stacks the Gated DeltaNet input projections into in_proj_qkvz and in_proj_ba.
    linear_attn = "model.layers.2.linear_attn"
    assert vllm[f"{linear_attn}.in_proj_qkvz"].fused
    assert vllm[f"{linear_attn}.in_proj_qkvz"].members == (f"{linear_attn}.in_proj_qkv", f"{linear_attn}.in_proj_z")
    assert vllm[f"{linear_attn}.in_proj_ba"].fused
    assert vllm[f"{linear_attn}.in_proj_ba"].members == (f"{linear_attn}.in_proj_a", f"{linear_attn}.in_proj_b")
    assert not vllm[f"{linear_attn}.out_proj"].fused


def test_vllm_rejects_an_incomplete_gated_deltanet_fusion() -> None:
    modules = tuple(
        _module(f"model.layers.0.linear_attn.{projection}") for projection in ("in_proj_qkv", "in_proj_b", "in_proj_a")
    )
    with pytest.raises(SchemaValidationError, match="in_proj_qkvz"):
        get_deployment_backend("vllm").build_groups(modules)
