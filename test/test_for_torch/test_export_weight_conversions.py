#
# Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import copy
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers.quantizers.base import HfQuantizer

from quark.common.utils.import_utils import is_transformers_version_higher_or_equal
from quark.torch.export import utils as export_utils
from quark.torch.export.api import (
    _extend_weight_conversions,
    _scope_fake_quantized_conversions,
    _use_awq_weight_conversions,
)
from quark.torch.export.constants import MODULE_NAME_EXPORT_MODEL_TYPES, QUARK_WEIGHT_CONVERSIONS
from quark.torch.export.safetensors import _drop_scales_without_fp8_weights, export_hf_model
from quark.torch.export.utils import _checkpoint_names_to_module_names, get_state_dict_for_export

pytestmark = pytest.mark.skipif(
    not is_transformers_version_higher_or_equal("4.99"), reason="needs the transformers>=4.99 conversion API"
)


def test_export_keeps_the_conversions_recorded_at_load_and_scopes_the_moe_rename():
    from transformers.core_model_loading import revert_weight_conversion

    weights = {
        "model.language_model.layers.1.mlp.experts.0.w1.weight": torch.zeros(2, 2),
        "model.language_model.layers.1.mlp.gate.weight": torch.zeros(2, 2),
        # As in the model: the bias sits on the router, and a recorded rename moves it there on load.
        "model.language_model.layers.1.mlp.gate.e_score_correction_bias": torch.zeros(2),
        "model.language_model.layers.1.mlp.shared_experts.down_proj.weight": torch.zeros(2, 2),
        "model.language_model.layers.0.mlp.gate_proj.weight": torch.zeros(2, 2),
        "model.language_model.layers.0.mlp.down_proj.weight_quantizer.scale": torch.ones(1),
        "model.vision_tower.layers.0.mlp.fc1.weight": torch.zeros(2, 2),
    }
    model = _ExportModel(weights, _minimax_expert_conversions())
    _extend_weight_conversions(model, QUARK_WEIGHT_CONVERSIONS)
    count = len(model._weight_conversions)
    _extend_weight_conversions(model, QUARK_WEIGHT_CONVERSIONS)

    assert len(model._weight_conversions) == count
    # The Quark renames follow the recorded conversions, then comes one export-only renaming per fused linear.
    assert model._weight_conversions[-len(QUARK_WEIGHT_CONVERSIONS) - 1 : -1] == list(QUARK_WEIGHT_CONVERSIONS)
    assert export_utils._is_fused_quantizer_renaming(model._weight_conversions[-1])

    restored = revert_weight_conversion(model, dict(weights))

    assert "model.language_model.layers.1.block_sparse_moe.experts.0.w1.weight" not in restored  # prefix is renamed
    assert "language_model.model.layers.1.block_sparse_moe.experts.0.w1.weight" in restored
    assert "language_model.model.layers.1.block_sparse_moe.gate.weight" in restored
    assert "language_model.model.layers.1.block_sparse_moe.e_score_correction_bias" in restored
    assert "language_model.model.layers.1.block_sparse_moe.shared_experts.down_proj.weight" in restored
    assert "language_model.model.layers.0.mlp.gate_proj.weight" in restored
    assert "language_model.model.layers.0.mlp.down_proj.weight_scale" in restored
    assert "model.vision_tower.layers.0.mlp.fc1.weight" in restored


def test_fake_quantized_export_narrows_the_moe_rename():
    """``fake_quantized`` keeps the recorded conversions, so a dense or vision ``mlp`` must stay ``mlp``."""
    from transformers.core_model_loading import revert_weight_conversion

    weights = {
        "model.language_model.layers.0.mlp.gate_up_proj.weight": torch.zeros(4, 2),
        "model.language_model.layers.0.mlp.gate_up_proj.weight_quantizer.scale": torch.tensor(1.0),
        "model.language_model.layers.1.mlp.gate.weight": torch.zeros(2, 2),
        **_split_experts("model.language_model.layers.1.mlp.experts"),
        "model.vision_tower.layers.0.mlp.fc1.weight": torch.zeros(2, 2),
    }
    model = _ExportModel(dict(weights), _minimax_expert_conversions())
    _scope_fake_quantized_conversions(model)
    count = len(model._weight_conversions)
    _scope_fake_quantized_conversions(model)

    assert len(model._weight_conversions) == count
    written = revert_weight_conversion(model, get_state_dict_for_export(model))
    assert "language_model.model.layers.0.mlp.gate_proj.weight" in written
    assert "language_model.model.layers.0.mlp.up_proj.weight_quantizer.scale" in written
    assert "language_model.model.layers.1.block_sparse_moe.gate.weight" in written
    assert "language_model.model.layers.1.block_sparse_moe.experts.0.w1.weight" in written
    assert "model.vision_tower.layers.0.mlp.fc1.weight" in written


def _mixtral_conversions():
    from transformers.core_model_loading import Concatenate, MergeModulelist, WeightConverter, WeightRenaming

    return [
        WeightRenaming(source_patterns=r"\.block_sparse_moe\.", target_patterns=r"\.mlp\."),
        WeightConverter(
            source_patterns=[r"\.experts.*.w1.weight", r"\.experts.*.w3.weight"],
            target_patterns=r"\.experts.gate_up_proj",
            operations=[MergeModulelist(dim=0), Concatenate(dim=1)],
        ),
        WeightConverter(
            source_patterns=r"\.experts.*.w2.weight",
            target_patterns=r"\.experts.down_proj",
            operations=[MergeModulelist(dim=0)],
        ),
    ]


def _quark_names(weights: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {
        key.replace("weight_quantizer.scale", "weight_scale").replace("input_quantizer.scale", "input_scale"): tensor
        for key, tensor in weights.items()
    }


def _import_names(weights: dict[str, torch.Tensor]) -> set[str]:
    """Module and tensor names of the model being imported into: not quantized yet, experts fused."""
    names: set[str] = set()
    for key in weights:
        key = re.sub(r"\.experts\.\d+\..*", ".experts.gate_up_proj", re.sub(r"\.\w+_quantizer\..*", "", key))
        parts = key.split(".")
        names.update(".".join(parts[:depth]) for depth in range(1, len(parts) + 1))
    return names


def _round_trip(weights: dict[str, torch.Tensor], conversions: list[object]) -> tuple[dict, dict]:
    """Export ``weights`` as ``save_pretrained`` would, then map the written keys back as import does."""
    from transformers.core_model_loading import revert_weight_conversion

    model = _ExportModel(dict(weights), conversions)
    _extend_weight_conversions(model, QUARK_WEIGHT_CONVERSIONS)
    written = revert_weight_conversion(model, get_state_dict_for_export(model))
    return written, _checkpoint_names_to_module_names(written, conversions, _import_names(weights))


def test_expert_conversions_export_checkpoint_names_and_import_back():
    """Any model whose recorded conversions import can undo is exported with the checkpoint names."""
    prefix = "model.layers.0.mlp"
    weights = {
        f"{prefix}.gate.weight": torch.zeros(2, 2),
        **_split_experts(prefix + ".experts", leaves=("weight", "weight_quantizer.scale")),
    }

    written, imported = _round_trip(weights, _mixtral_conversions())

    assert "model.layers.0.block_sparse_moe.gate.weight" in written
    assert "model.layers.0.block_sparse_moe.experts.1.w3.weight_scale" in written
    assert set(imported) == set(_quark_names(weights))
    assert all(imported[key] is tensor for key, tensor in _quark_names(weights).items())


def test_minimax_checkpoint_names_import_back_to_module_names():
    """Renames, expert names and the split of a fused dense linear are all undone on import."""
    dense = "model.language_model.layers.0.mlp"
    moe = "model.language_model.layers.1.mlp"
    group_scale = _filled((4, 2), 0, torch.uint8)
    weights = {
        f"{dense}.gate_up_proj.weight": _filled((4, 6), 0, torch.float32),
        f"{dense}.gate_up_proj.weight_quantizer.scale": group_scale,
        f"{dense}.gate_up_proj.input_quantizer.scale": torch.tensor(1.5),
        f"{dense}.down_proj.weight": torch.zeros(6, 2),
        f"{moe}.gate.weight": torch.zeros(2, 2),
        f"{moe}.gate.e_score_correction_bias": torch.zeros(2),
        f"{moe}.shared_experts.gate_up_proj.weight": _filled((4, 6), 9, torch.float32),
        f"{moe}.shared_experts.gate_up_proj.weight_quantizer.scale": torch.tensor(3.0),
        **_split_experts(moe + ".experts", leaves=("weight", "weight_quantizer.scale")),
        "model.vision_tower.layers.0.mlp.fc1.weight": torch.ones(3, 3),
    }

    written, imported = _round_trip(weights, _minimax_expert_conversions())

    assert "language_model.model.layers.1.block_sparse_moe.e_score_correction_bias" in written
    # The weight is written as its parts; the scale stays on the fused linear, as ``from_pretrained`` has it.
    assert "language_model.model.layers.0.mlp.gate_proj.weight" in written
    assert "language_model.model.layers.0.mlp.gate_up_proj.weight_scale" in written
    assert not any(key.endswith((".gate_proj.weight_scale", ".up_proj.weight_scale")) for key in written)
    expected = _quark_names(weights)
    assert set(imported) == set(expected)
    for key, tensor in expected.items():
        assert torch.equal(imported[key], tensor), key


def test_import_joins_the_scales_that_an_earlier_export_split_across_the_parts():
    """Earlier exports wrote ``gate_proj.weight_scale`` and ``up_proj.weight_scale``; import still reads them."""
    dense = "model.language_model.layers.0.mlp"
    module = {
        f"{dense}.gate_up_proj.weight": _filled((4, 6), 0, torch.float32),
        f"{dense}.gate_up_proj.weight_scale": _filled((4, 2), 0, torch.uint8),
        f"{dense}.gate_up_proj.input_scale": torch.tensor(1.5),
    }
    written = {}
    for leaf in ("weight", "weight_scale"):
        for part, piece in zip(("gate_proj", "up_proj"), module[f"{dense}.gate_up_proj.{leaf}"].chunk(2), strict=True):
            written[f"language_model.model.layers.0.mlp.{part}.{leaf}"] = piece
    for part in ("gate_proj", "up_proj"):
        written[f"language_model.model.layers.0.mlp.{part}.input_scale"] = module[f"{dense}.gate_up_proj.input_scale"]

    imported = _checkpoint_names_to_module_names(written, _minimax_expert_conversions(), _import_names(module))

    assert set(imported) == set(module)
    for key, tensor in module.items():
        assert torch.equal(imported[key], tensor), key


def _import_fused_dense(parts: dict[str, torch.Tensor], fused: str = "model.language_model.layers.0.mlp.gate_up_proj"):
    """Import the written parts of a fused dense linear into a model that has ``fused``."""
    names = {fused.removesuffix(".gate_up_proj"), fused}
    written = {f"language_model.model.layers.0.mlp.{part}.{leaf}": tensor for (part, leaf), tensor in parts.items()}
    return _checkpoint_names_to_module_names(written, _minimax_expert_conversions(), names)


def test_import_concatenates_identical_weight_parts():
    """Two identical one-row weights are two rows of the fused weight, not a copy of one."""
    row = torch.tensor([[1.0, 2.0, 3.0, 4.0]])

    imported = _import_fused_dense({("gate_proj", "weight"): row, ("up_proj", "weight"): row.clone()})

    fused = "model.language_model.layers.0.mlp.gate_up_proj.weight"
    assert imported[fused].shape == (2, 4)
    assert torch.equal(imported[fused], torch.cat([row, row]))


def test_import_takes_an_input_quantizer_copied_onto_every_part_once():
    """Export copies the input quantizer onto both parts whatever its shape; import takes it once."""
    scale = torch.tensor([1.0, 2.0, 3.0, 4.0])

    imported = _import_fused_dense(
        {("gate_proj", "input_quantizer.scale"): scale, ("up_proj", "input_quantizer.scale"): scale.clone()}
    )

    key = "model.language_model.layers.0.mlp.gate_up_proj.input_quantizer.scale"
    assert torch.equal(imported[key], scale)


def test_import_rejects_input_copies_that_differ():
    with pytest.raises(ValueError, match="different copies"):
        _import_fused_dense(
            {
                ("gate_proj", "input_quantizer.scale"): torch.tensor([1.0, 2.0]),
                ("up_proj", "input_quantizer.scale"): torch.tensor([3.0, 4.0]),
            }
        )


def test_import_concatenates_single_row_scales_that_differ():
    """A per-row scale of a fused linear with two rows is split into two single-row parts that differ."""
    imported = _import_fused_dense(
        {
            ("gate_proj", "weight_quantizer.scale"): torch.tensor([1.0]),
            ("up_proj", "weight_quantizer.scale"): torch.tensor([2.0]),
        }
    )

    assert torch.equal(
        imported["model.language_model.layers.0.mlp.gate_up_proj.weight_quantizer.scale"], torch.tensor([1.0, 2.0])
    )


def test_import_leaves_a_checkpoint_with_module_names_unchanged():
    """The recorded renames are not idempotent, so keys that already name a module are not renamed again."""
    weights = _quark_names(
        {
            "model.language_model.layers.1.mlp.gate.e_score_correction_bias": torch.zeros(2),
            "model.language_model.layers.1.mlp.gate.weight": torch.zeros(2, 2),
            "model.language_model.layers.0.mlp.gate_up_proj.weight": torch.zeros(4, 2),
            "model.language_model.layers.0.mlp.gate_up_proj.weight_quantizer.scale": torch.ones(4, 1),
            **_split_experts("model.language_model.layers.1.mlp.experts", leaves=("weight", "weight_scale")),
        }
    )
    imported = _checkpoint_names_to_module_names(weights, _minimax_expert_conversions(), _import_names(weights))

    assert set(imported) == set(weights)
    assert all(imported[key] is tensor for key, tensor in weights.items())


def test_expert_names_are_restored_when_the_experts_are_still_fused():
    """DeepSeek-V4 stores ``mlp.experts.{i}.w1`` and the fused ``experts`` module is what exists on import."""
    weights = _split_experts("model.layers.0.mlp.experts", indices=(0,), projections=("w1", "w3", "w2"))
    names = _import_names({"model.layers.0.mlp.experts.gate_up_proj.weight": torch.zeros(1)})

    imported = _checkpoint_names_to_module_names(weights, _minimax_expert_conversions(), names)

    assert set(imported) == {
        "model.layers.0.mlp.experts.0.gate_proj.weight",
        "model.layers.0.mlp.experts.0.up_proj.weight",
        "model.layers.0.mlp.experts.0.down_proj.weight",
    }


def test_a_model_with_only_renames_keeps_module_names():
    """Only models that fuse tensors on load export checkpoint names; renames alone change nothing."""
    from transformers.core_model_loading import WeightRenaming

    conversions = [WeightRenaming(source_patterns=r"^model\.", target_patterns="model.language_model.")]
    weights = {"model.language_model.layers.0.mlp.gate_proj.weight": torch.zeros(2, 2)}
    model = _ExportModel(dict(weights), conversions)
    _extend_weight_conversions(model, QUARK_WEIGHT_CONVERSIONS)

    assert model._weight_conversions == list(QUARK_WEIGHT_CONVERSIONS)
    assert _checkpoint_names_to_module_names(weights, conversions, _import_names(weights)) is weights


def test_quantization_config_also_names_the_layers_as_the_checkpoint_does():
    """``exclude`` and ``layer_quant_config`` also list the tensor names, and import maps them back."""
    weights = {
        "model.language_model.layers.0.mlp.gate_up_proj.weight": torch.zeros(4, 2),
        "model.language_model.layers.0.self_attn.q_proj.weight": torch.zeros(2, 2),
        "model.language_model.layers.1.mlp.gate.weight": torch.zeros(2, 2),
        **_split_experts("model.language_model.layers.1.mlp.experts"),
        "model.vision_tower.layers.0.mlp.fc1.weight": torch.zeros(2, 2),
    }
    module_config = {
        "exclude": [
            "model.language_model.layers.0.mlp.gate_up_proj",
            "model.language_model.layers.1.mlp.experts.0.down_proj",
            "model.vision_tower.layers.0.mlp.fc1",
        ],
        "layer_quant_config": {
            "model.language_model.layers.*.mlp.experts.*.gate_proj": "experts",
            "model.language_model.layers.*.self_attn.q_proj": "attention",
            # A ``*`` inside a segment is left alone: the recorded patterns would match it as a character.
            "model.language_model.layers.1.mlp.experts*": "partial",
        },
    }
    model = _ExportModel(dict(weights), _minimax_expert_conversions())
    _extend_weight_conversions(model, QUARK_WEIGHT_CONVERSIONS)
    model.config = SimpleNamespace(quantization_config=copy.deepcopy(module_config))

    export_utils._use_checkpoint_layer_names(model)

    checkpoint_config = model.config.quantization_config
    assert checkpoint_config == {
        "exclude": [
            *module_config["exclude"],
            "language_model.model.layers.0.mlp.gate_proj",
            "language_model.model.layers.0.mlp.up_proj",
            "language_model.model.layers.1.block_sparse_moe.experts.0.w2",
        ],
        "layer_quant_config": {
            **module_config["layer_quant_config"],
            "language_model.model.layers.*.block_sparse_moe.experts.*.w1": "experts",
            "language_model.model.layers.*.self_attn.q_proj": "attention",
        },
    }
    export_utils._use_module_layer_names(checkpoint_config, _minimax_expert_conversions(), _import_names(weights))
    assert checkpoint_config == module_config


def test_wildcard_fused_linear_names_map_back_to_the_fused_linear():
    """A ``*`` in a fused dense linear's name is matched against the model's layers on import."""
    weights = {
        "model.language_model.layers.0.mlp.gate_up_proj.weight": torch.zeros(4, 2),
        "model.language_model.layers.1.mlp.gate.weight": torch.zeros(2, 2),
        **_split_experts("model.language_model.layers.1.mlp.experts"),
    }
    module_config = {"exclude": ["model.language_model.layers.*.mlp.gate_up_proj"]}
    model = _ExportModel(dict(weights), _minimax_expert_conversions())
    _extend_weight_conversions(model, QUARK_WEIGHT_CONVERSIONS)
    model.config = SimpleNamespace(quantization_config=copy.deepcopy(module_config))

    export_utils._use_checkpoint_layer_names(model)
    checkpoint_config = model.config.quantization_config
    assert checkpoint_config["exclude"] == [
        *module_config["exclude"],
        "language_model.model.layers.*.mlp.gate_proj",
        "language_model.model.layers.*.mlp.up_proj",
    ]
    export_utils._use_module_layer_names(checkpoint_config, _minimax_expert_conversions(), _import_names(weights))
    assert checkpoint_config == module_config

    # A config that names only the checkpoint parts still selects the fused linear.
    parts_only = {"exclude": ["*.mlp.gate_proj", "*.mlp.up_proj"]}
    export_utils._use_module_layer_names(parts_only, _minimax_expert_conversions(), _import_names(weights))
    assert parts_only == {"exclude": ["*.mlp.gate_up_proj"]}


def test_a_conversion_import_cannot_undo_keeps_module_names():
    from transformers.core_model_loading import Chunk, WeightConverter

    conversions = [
        *_mixtral_conversions(),
        WeightConverter(
            source_patterns=r"\.qkv.weight", target_patterns=[r"\.q.weight", r"\.k.weight"], operations=[Chunk(dim=0)]
        ),
    ]
    weights = _split_experts("model.layers.0.mlp.experts")
    model = _ExportModel(dict(weights), conversions)
    _extend_weight_conversions(model, QUARK_WEIGHT_CONVERSIONS)

    assert model._weight_conversions == list(QUARK_WEIGHT_CONVERSIONS)
    assert set(get_state_dict_for_export(model)) == set(weights)
    assert _checkpoint_names_to_module_names(weights, conversions, set()) is weights


def _typed_model(weights, model_type):
    model = _ExportModel(dict(weights), _minimax_expert_conversions())
    model.config = SimpleNamespace(model_type=model_type)
    return model


@pytest.mark.parametrize("model_type", sorted(MODULE_NAME_EXPORT_MODEL_TYPES))
def test_listed_model_types_keep_module_names(model_type):
    """Listed types keep module names on both export paths, as on main, even when the conversions could be undone."""
    weights = _split_experts("model.layers.0.mlp.experts")

    real = _typed_model(weights, model_type)
    _extend_weight_conversions(real, QUARK_WEIGHT_CONVERSIONS)
    fake = _typed_model(weights, model_type)
    _scope_fake_quantized_conversions(fake)

    assert set(get_state_dict_for_export(real)) == set(weights)
    assert set(get_state_dict_for_export(fake)) == set(weights)


@pytest.mark.parametrize("model_type", ["minimax_m3_vl", "qwen3_moe"])
def test_unlisted_model_types_still_export_checkpoint_names(model_type):
    model = _typed_model(_split_experts("model.layers.0.mlp.experts"), model_type)

    _extend_weight_conversions(model, QUARK_WEIGHT_CONVERSIONS)

    assert "model.layers.0.mlp.experts.0.w1.weight" in get_state_dict_for_export(model)


def test_listed_model_import_reads_no_checkpoint_names():
    """A listed model is loaded with the conversions of main, so ``_import_conversions`` returns none."""
    from transformers import MixtralConfig, MixtralForCausalLM
    from transformers.conversion_mapping import get_model_conversion_mapping

    config = MixtralConfig(
        hidden_size=16,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_local_experts=2,
        num_experts_per_tok=1,
        vocab_size=32,
    )
    model = MixtralForCausalLM(config)

    assert list(get_model_conversion_mapping(model))
    assert export_utils._import_conversions(model) == []


def test_functional_quantization_keeps_module_names():
    """Functional export writes a fused ``experts.{i}.gate_up_proj``, which has no checkpoint name."""
    model = _ExportModel(_split_experts("model.layers.0.mlp.experts"), _mixtral_conversions())
    model.functional_quantization_targets = torch.nn.ModuleDict()

    _extend_weight_conversions(model, QUARK_WEIGHT_CONVERSIONS)

    assert model._weight_conversions == list(QUARK_WEIGHT_CONVERSIONS)


def test_fp8_scale_converters_still_export_checkpoint_names():
    """With an FP8 quantizer, transformers 5.22 records a ``weight_scale_inv`` converter next to each fusion."""
    from transformers.core_model_loading import Concatenate, MergeModulelist, WeightConverter

    conversions = [
        *_minimax_expert_conversions(),
        WeightConverter(
            source_patterns=[r"\.experts.*.w1.weight_scale_inv", r"\.experts.*.w3.weight_scale_inv"],
            target_patterns=r"\.experts.gate_up_proj_scale_inv",
            operations=[MergeModulelist(dim=0), Concatenate(dim=1)],
        ),
        WeightConverter(
            source_patterns=r"\.experts.*.w2.weight_scale_inv",
            target_patterns=r"\.experts.down_proj_scale_inv",
            operations=[MergeModulelist(dim=0)],
        ),
        WeightConverter(
            source_patterns=[r"\.gate_proj.weight_scale_inv", r"\.up_proj.weight_scale_inv"],
            target_patterns=r"\.gate_up_proj.weight_scale_inv",
            operations=[Concatenate(dim=0)],
        ),
    ]

    assert export_utils._exports_checkpoint_names(conversions)
    assert export_utils._recorded_fused_linears(conversions) == [("gate_up_proj", ("gate_proj", "up_proj"))]


def test_a_segment_rename_outside_moe_blocks_is_kept():
    """Only a rename of the MoE block is narrowed; ``attention`` -> ``self_attn`` still applies everywhere."""
    from transformers.core_model_loading import WeightRenaming, revert_weight_conversion

    conversions = [
        WeightRenaming(source_patterns=r"\.attention\.", target_patterns=r"\.self_attn\."),
        *_mixtral_conversions(),
    ]
    weights = {
        "model.layers.0.self_attn.q_proj.weight": torch.zeros(2, 2),
        **_split_experts("model.layers.0.mlp.experts"),
    }
    model = _ExportModel(dict(weights), conversions)
    _extend_weight_conversions(model, QUARK_WEIGHT_CONVERSIONS)

    assert "model.layers.0.attention.q_proj.weight" in revert_weight_conversion(model, get_state_dict_for_export(model))


def test_scale_drop_keeps_fp8_scales_and_removes_the_rest():
    state_dict = {
        "fp8.weight": torch.zeros(2, 32, dtype=torch.float8_e4m3fn),
        "fp8.weight_scale_inv": torch.zeros(2, 1, dtype=torch.uint8),
        "bf16.weight": torch.zeros(2, 2, dtype=torch.bfloat16),
        "bf16.weight_scale_inv": torch.ones(2, 1),
        "packed.weight": torch.zeros(2, 2, dtype=torch.int8),
        "packed.weight_scale_inv": torch.ones(2, 1, dtype=torch.uint8),
    }

    _drop_scales_without_fp8_weights(state_dict)

    assert set(state_dict) == {"fp8.weight", "fp8.weight_scale_inv", "bf16.weight", "packed.weight"}
    assert state_dict["fp8.weight_scale_inv"].dtype == torch.uint8


def test_export_detaches_a_noop_quantizer_and_keeps_the_caller_state_dict(tmp_path: Path):
    """A no-op quantizer returns None and would make save_pretrained reload the live modules."""

    class _NoOpQuantizer(HfQuantizer):
        def __init__(self):
            super().__init__(SimpleNamespace(quant_method="mxfp8"), pre_quantized=True)

        def is_serializable(self):
            return True

        @property
        def is_trainable(self):
            return False

    live = {
        "block.weight": torch.zeros(2, 32, dtype=torch.float8_e4m3fn),
        "block.weight_scale_inv": torch.arange(2, dtype=torch.uint8),
        "vision.weight": torch.zeros(2, 2, dtype=torch.bfloat16),
        "vision.weight_scale_inv": torch.ones(2, 1),
    }
    passed = {key: value for key, value in live.items() if key != "vision.weight_scale_inv"}

    class _Config:
        _name_or_path = None
        quantization_config = {}

    class _Model:
        _keys_to_ignore_on_load_unexpected: list[str] = []

        def __init__(self):
            self.config = _Config()
            self.generation_config = None
            self.hf_quantizer = _NoOpQuantizer()

        def state_dict(self):
            return dict(live)

        def save_pretrained(self, export_dir, state_dict=None):
            quantizer = getattr(self, "hf_quantizer", None)
            self.quantizer_was_attached = quantizer is not None
            if quantizer is not None:
                state_dict, _metadata = quantizer.get_state_dict_and_metadata(self)
            if state_dict is None:
                state_dict = self.state_dict()
            Path(export_dir).mkdir(parents=True, exist_ok=True)
            save_file(state_dict, str(Path(export_dir) / "model.safetensors"))

    model = _Model()
    export_hf_model(model, tmp_path, dict(passed))

    assert model.quantizer_was_attached is False
    assert model.hf_quantizer is not None
    written = load_file(str(tmp_path / "model.safetensors"))
    assert set(written) == set(passed)
    assert torch.equal(written["block.weight_scale_inv"], passed["block.weight_scale_inv"])


def _minimax_expert_conversions(gate="w1", up="w3", down="w2"):
    from transformers.core_model_loading import Concatenate, MergeModulelist, WeightConverter, WeightRenaming

    return [
        WeightRenaming(source_patterns=r"^language_model\.model\.", target_patterns="model.language_model."),
        WeightRenaming(source_patterns=r"\.block_sparse_moe\.", target_patterns=r"\.mlp\."),
        WeightRenaming(
            source_patterns=r"\.e_score_correction_bias", target_patterns=r"\.gate\.e_score_correction_bias"
        ),
        WeightConverter(
            source_patterns=[rf"\.experts.*.{gate}.weight", rf"\.experts.*.{up}.weight"],
            target_patterns=r"\.experts.gate_up_proj",
            operations=[MergeModulelist(dim=0), Concatenate(dim=1)],
        ),
        WeightConverter(
            source_patterns=rf"\.experts.*.{down}.weight",
            target_patterns=r"\.experts.down_proj",
            operations=[MergeModulelist(dim=0)],
        ),
        WeightConverter(
            source_patterns=[r"\.gate_proj.weight", r"\.up_proj.weight"],
            target_patterns=r"\.gate_up_proj.weight",
            operations=[Concatenate(dim=0)],
        ),
    ]


def _filled(shape: tuple[int, ...], start: int, dtype: torch.dtype) -> torch.Tensor:
    count = 1
    for dim in shape:
        count *= dim
    return torch.arange(start, start + count, dtype=dtype).reshape(shape)


class _ExportModel(torch.nn.Module):
    """A module tree with one module per key prefix, so MoE blocks can be found from the model."""

    def __init__(
        self,
        weights: dict[str, torch.Tensor],
        conversions: list[object],
    ):
        super().__init__()
        for key, tensor in weights.items():
            *path, leaf = key.split(".")
            node: torch.nn.Module = self
            for part in path:
                if part not in node._modules:
                    node.add_module(part, torch.nn.Module())
                node = node._modules[part]
            node.register_buffer(leaf, tensor)
        self._weights = weights
        self._weight_conversions = conversions
        self.config = None

    def state_dict(self, *args, **kwargs) -> dict[str, torch.Tensor]:
        return dict(self._weights)


_SPLIT_NAMES = ("gate_proj", "up_proj", "down_proj")
_OFFICIAL = {"gate_proj": "w1", "up_proj": "w3", "down_proj": "w2"}
_EXPERTS = "model.language_model.layers.3.mlp.experts"


def _split_experts(
    prefix: str = _EXPERTS,
    indices: tuple[int, ...] = (0, 1),
    leaves: tuple[str, ...] = ("weight",),
    projections: tuple[str, ...] = _SPLIT_NAMES,
) -> dict[str, torch.Tensor]:
    return {
        f"{prefix}.{index}.{proj}.{leaf}": torch.full((2, 2), float(index))
        for index in indices
        for proj in projections
        for leaf in leaves
    }


def _export(weights: dict[str, torch.Tensor], conversions=None):
    if conversions is None:
        conversions = _minimax_expert_conversions()
    return get_state_dict_for_export(_ExportModel(dict(weights), conversions))


def test_export_restores_split_experts_to_w1_w3_w2():
    from transformers.core_model_loading import revert_weight_conversion

    shapes = {"gate_proj": (4, 6), "up_proj": (4, 6), "down_proj": (6, 4)}
    weights: dict[str, torch.Tensor] = {}
    renamed: dict[str, torch.Tensor] = {}
    expected: dict[str, torch.Tensor] = {}
    for index in range(2):
        for offset, (proj, name) in enumerate(_OFFICIAL.items()):
            for leaf, shape, dtype in (
                ("weight", shapes[proj], torch.float32),
                ("weight_scale", (shapes[proj][0], 2), torch.uint8),
            ):
                tensor = _filled(shape, 100 * index + 40 * offset, dtype)
                weights[f"{_EXPERTS}.{index}.{proj}.{leaf}"] = tensor
                renamed[f"{_EXPERTS}.{index}.{name}.{leaf}"] = tensor
                expected[f"language_model.model.layers.3.block_sparse_moe.experts.{index}.{name}.{leaf}"] = tensor
    weights["model.language_model.layers.3.mlp.shared_experts.gate_proj.weight"] = torch.zeros(2, 2)
    weights["model.language_model.layers.0.mlp.gate_proj.weight"] = torch.ones(2, 2)
    weights["model.vision_tower.layers.0.mlp.fc1.weight"] = torch.ones(3, 3)

    model = _ExportModel(weights, _minimax_expert_conversions())
    _extend_weight_conversions(model, QUARK_WEIGHT_CONVERSIONS)
    exported = get_state_dict_for_export(model)
    assert not any(f".{proj}." in key for key in exported if ".experts." in key for proj in _SPLIT_NAMES)
    # The keys are renamed in place: no second copy of an expert is built, and the tensors are the same objects.
    for key, tensor in renamed.items():
        assert exported[key] is tensor

    restored = revert_weight_conversion(model, exported)
    for key, value in expected.items():
        assert torch.equal(restored[key], value)
        assert restored[key].dtype == value.dtype
    assert "language_model.model.layers.3.block_sparse_moe.shared_experts.gate_proj.weight" in restored
    assert "language_model.model.layers.0.mlp.gate_proj.weight" in restored
    assert "model.vision_tower.layers.0.mlp.fc1.weight" in restored


def _gate_up_weights():
    """Fused dense and shared linears with every kind of quantizer tensor: 0-d, [1], per row, inverse, input."""
    shared = "model.language_model.layers.0.mlp.shared_experts"
    dense = "model.language_model.layers.1.mlp"
    unit = "model.language_model.layers.2.mlp.shared_experts"
    odd = "model.language_model.layers.3.mlp"
    weight = _filled((4, 6), 0, torch.float32)
    group_scale = _filled((4, 2), 0, torch.uint8)
    weights = {
        f"{shared}.gate_up_proj.weight": weight,
        f"{shared}.gate_up_proj.weight_quantizer.scale": torch.tensor(3.0),
        f"{shared}.gate_up_proj.weight_quantizer.zero_point": torch.tensor(0),
        f"{shared}.gate_up_proj.input_quantizer.scale": torch.tensor(1.5),
        f"{dense}.gate_up_proj.weight": weight,
        f"{dense}.gate_up_proj.weight_quantizer.scale": group_scale,
        # The inverse quantizer of a layer kept prequantized holds a block scale per row as well.
        f"{dense}.gate_up_proj._weight_quantizer_inv.scale": group_scale,
        f"{unit}.gate_up_proj.weight": weight,
        f"{unit}.gate_up_proj.weight_quantizer.scale": torch.ones(1),
        f"{odd}.gate_up_proj.weight": _filled((3, 6), 50, torch.float32),
        # MoE layers: the block is recognised by its experts, as in the real model, where every expert has all
        # three projections.
        **_split_experts(f"{shared.removesuffix('.shared_experts')}.experts", indices=(0,)),
        **_split_experts(f"{unit.removesuffix('.shared_experts')}.experts", indices=(0,)),
    }
    return weights, weight


def test_fused_dense_quantizer_tensors_stay_on_the_fused_linear():
    """The weight is written as its parts; any scale stays under the fused name that ``from_pretrained`` loads."""
    from transformers.core_model_loading import revert_weight_conversion

    weights, weight = _gate_up_weights()
    model = _ExportModel(weights, _minimax_expert_conversions())
    _extend_weight_conversions(model, QUARK_WEIGHT_CONVERSIONS)
    restored = revert_weight_conversion(model, get_state_dict_for_export(model))

    shared = "language_model.model.layers.0.block_sparse_moe.shared_experts"
    dense = "language_model.model.layers.1.mlp"
    unit = "language_model.model.layers.2.block_sparse_moe.shared_experts"
    odd = "language_model.model.layers.3.mlp"
    assert torch.equal(restored[f"{shared}.gate_proj.weight"], weight[:2])
    assert torch.equal(restored[f"{shared}.up_proj.weight"], weight[2:])
    assert torch.equal(restored[f"{shared}.gate_up_proj.weight_scale"], torch.tensor(3.0))
    assert torch.equal(restored[f"{shared}.gate_up_proj.weight_zero_point"], torch.tensor(0))
    assert torch.equal(restored[f"{shared}.gate_up_proj.input_scale"], torch.tensor(1.5))
    module_dense = "model.language_model.layers.1.mlp"
    assert torch.equal(
        restored[f"{dense}.gate_up_proj.weight_scale"], weights[f"{module_dense}.gate_up_proj.weight_quantizer.scale"]
    )
    assert torch.equal(
        restored[f"{dense}.gate_up_proj._weight_quantizer_inv.scale"],
        weights[f"{module_dense}.gate_up_proj._weight_quantizer_inv.scale"],
    )
    assert torch.equal(restored[f"{unit}.gate_up_proj.weight_scale"], torch.ones(1))
    assert torch.equal(
        restored[f"{odd}.gate_proj.weight"], weights["model.language_model.layers.3.mlp.gate_up_proj.weight"][:2]
    )
    assert not any(".gate_proj." in key and "scale" in key for key in restored)
    assert not any(".up_proj." in key and "scale" in key for key in restored)
    assert not any("_quark_fused" in key for key in restored)


def test_fused_quantizer_tensors_are_not_cut_by_a_converter_that_matches_a_name_prefix():
    """Older transformers match ``\\.gate_up_proj.weight`` without checking where the name ends."""
    from transformers.core_model_loading import WeightConverter, WeightRenaming, revert_weight_conversion

    weights, _ = _gate_up_weights()
    conversions = _minimax_expert_conversions()
    model = _ExportModel(weights, conversions)
    _extend_weight_conversions(model, QUARK_WEIGHT_CONVERSIONS)
    state_dict = get_state_dict_for_export(model)

    # What ``save_pretrained`` hands to the converters: no key that a ``\.gate_up_proj.weight`` prefix match reaches
    # except the weight itself.
    prefix_match = re.compile(r"\.gate_up_proj.weight")
    assert [key for key in state_dict if prefix_match.search(key)] == [
        key for key in state_dict if key.endswith(".gate_up_proj.weight")
    ]
    assert any(isinstance(conversion, WeightConverter) for conversion in model._weight_conversions)
    assert any(isinstance(conversion, WeightRenaming) for conversion in model._weight_conversions)
    assert revert_weight_conversion(model, state_dict)


def test_split_fused_linear_quantizers_copies_per_tensor_scales_and_cuts_the_others():
    """Without the export-only renamings (``fake_quantized`` export): 0-d and [1] scales are copied, others chunked."""
    weights, weight = _gate_up_weights()
    state_dict = dict(weights)

    export_utils._split_fused_linear_quantizers(state_dict, _minimax_expert_conversions())

    shared = "model.language_model.layers.0.mlp.shared_experts"
    dense = "model.language_model.layers.1.mlp"
    unit = "model.language_model.layers.2.mlp.shared_experts"
    group_scale = weights[f"{dense}.gate_up_proj.weight_quantizer.scale"]
    for part in ("gate_proj", "up_proj"):
        assert torch.equal(state_dict[f"{shared}.{part}.weight_quantizer.scale"], torch.tensor(3.0))
        assert torch.equal(state_dict[f"{shared}.{part}.input_quantizer.scale"], torch.tensor(1.5))
        assert torch.equal(state_dict[f"{unit}.{part}.weight_quantizer.scale"], torch.ones(1))
    assert torch.equal(state_dict[f"{dense}.gate_proj.weight_quantizer.scale"], group_scale[:2])
    assert torch.equal(state_dict[f"{dense}.up_proj.weight_quantizer.scale"], group_scale[2:])
    assert torch.equal(state_dict[f"{dense}.gate_proj._weight_quantizer_inv.scale"], group_scale[:2])
    assert torch.equal(state_dict[f"{dense}.up_proj._weight_quantizer_inv.scale"], group_scale[2:])
    assert not any(".gate_up_proj." in key and "_quantizer" in key for key in state_dict)
    assert torch.equal(state_dict[f"{shared}.gate_up_proj.weight"], weight)


def test_int8_experts_restore_to_official_names():
    """Per-tensor INT8 experts are renamed, then the MoE rename writes checkpoint names."""
    from transformers.core_model_loading import revert_weight_conversion

    prefix = "model.language_model.layers.3.mlp.experts"
    weights: dict[str, torch.Tensor] = {}
    for index in range(2):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            weights[f"{prefix}.{index}.{proj}.weight"] = torch.zeros(4, 4, dtype=torch.int8)
            weights[f"{prefix}.{index}.{proj}.weight_quantizer.scale"] = torch.tensor(0.1)
            weights[f"{prefix}.{index}.{proj}.weight_quantizer.zero_point"] = torch.tensor(0)
    model = _ExportModel(weights, _minimax_expert_conversions())
    _extend_weight_conversions(model, QUARK_WEIGHT_CONVERSIONS)
    restored = revert_weight_conversion(model, get_state_dict_for_export(model))

    official = "language_model.model.layers.3.block_sparse_moe.experts"
    for index in range(2):
        for proj in ("w1", "w3", "w2"):
            assert f"{official}.{index}.{proj}.weight" in restored
            assert f"{official}.{index}.{proj}.weight_scale" in restored
            assert f"{official}.{index}.{proj}.weight_zero_point" in restored
    assert not any("gate_proj" in key or "gate_up_proj" in key or ".mlp.experts." in key for key in restored)


def _missing_projection():
    weights = _split_experts()
    del weights[f"{_EXPERTS}.1.up_proj.weight"], weights[f"{_EXPERTS}.1.down_proj.weight"]
    return weights, None


def _different_tensors_per_projection():
    """Only ``gate_proj`` of expert 0 and 1 carries a scale; each projection keeps its own tensors on rename."""
    weights = _split_experts()
    weights[f"{_EXPERTS}.0.gate_proj.weight_scale"] = torch.ones(1)
    weights[f"{_EXPERTS}.1.gate_proj.weight_scale"] = torch.ones(1)
    return weights, None


def _official_key_exists():
    weights = _split_experts(indices=(0,))
    weights[f"{_EXPERTS}.0.w1.weight"] = torch.full((2, 2), 7.0)
    return weights, None


def _unrecognised_fusion():
    """Only the fusion Quark can read back is renamed; a different ``Concatenate`` dim is left alone."""
    from transformers.core_model_loading import Concatenate, MergeModulelist, WeightConverter

    conversion = WeightConverter(
        source_patterns=[r"\.experts.*.w1.weight", r"\.experts.*.w3.weight"],
        target_patterns=r"\.experts.gate_up_proj",
        operations=[MergeModulelist(dim=0), Concatenate(dim=2)],
    )
    return _split_experts(), [conversion]


@pytest.mark.parametrize("build", [_missing_projection, _official_key_exists])
def test_expert_block_that_cannot_take_checkpoint_names_raises(build):
    """A projection without a weight, or a checkpoint key that already exists, raises instead of writing a mix."""
    weights, conversions = build()

    with pytest.raises(ValueError, match="Cannot export"):
        _export(weights, conversions)


def test_packed_expert_weights_raise_with_the_key_they_are_stored_under():
    """compressed-tensors experts keep ``weight_packed`` and no ``weight``: the error names that key."""
    weights = {
        f"{_EXPERTS}.{index}.{proj}.{leaf}": torch.zeros(2, 2)
        for index in (0, 1)
        for proj in _SPLIT_NAMES
        for leaf in ("weight_packed", "weight_scale")
    }

    with pytest.raises(ValueError, match="no 'weight' tensor .*weight_packed") as info:
        _export(weights)

    assert "Exclude" not in str(info.value)


def test_projections_with_different_tensors_are_each_renamed_with_their_own():
    """Expert 0's ``gate_proj`` has a scale that ``up_proj`` lacks: each keeps its own tensors under the checkpoint name."""
    weights, conversions = _different_tensors_per_projection()

    exported = _export(weights, conversions)

    assert set(exported) == {f"{_EXPERTS}.{index}.{name}.weight" for index in (0, 1) for name in ("w1", "w3", "w2")} | {
        f"{_EXPERTS}.{index}.w1.weight_scale" for index in (0, 1)
    }
    assert exported[f"{_EXPERTS}.0.w3.weight"] is weights[f"{_EXPERTS}.0.up_proj.weight"]
    assert exported[f"{_EXPERTS}.1.w1.weight_scale"] is weights[f"{_EXPERTS}.1.gate_proj.weight_scale"]


def test_expert_block_without_a_recorded_fusion_is_left_unchanged():
    """Without a fusion Quark can read back there are no names to write, so the keys stay as they are."""
    weights, conversions = _unrecognised_fusion()

    exported = _export(weights, conversions)

    assert set(exported) == set(weights)
    assert all(exported[key] is tensor for key, tensor in weights.items())


def test_split_experts_stay_split_without_a_recorded_fusion():
    weights = _split_experts(indices=(0, 2))

    assert set(_export(weights, [])) == set(weights)

    class _TransposedExperts(torch.nn.Module):
        is_transposed = True

    class _TransposedModel(_ExportModel):
        def get_submodule(self, name: str) -> torch.nn.Module:
            return _TransposedExperts()

    transposed = get_state_dict_for_export(_TransposedModel(dict(weights), _minimax_expert_conversions()))
    assert set(transposed) == set(weights)


def test_down_proj_keeps_its_name_when_the_load_mapping_does_not_read_w2():
    """Without a recorded ``w2`` converter the checkpoint already stores ``down_proj`` under that name."""
    from transformers.core_model_loading import WeightConverter

    conversions = [
        conversion
        for conversion in _minimax_expert_conversions()
        if not (isinstance(conversion, WeightConverter) and "w2" in str(conversion.source_patterns))
    ]

    exported = _export(_split_experts(), conversions)

    assert {f"{_EXPERTS}.{index}.{name}.weight" for index in range(2) for name in ("w1", "w3", "down_proj")} == set(
        exported
    )


@pytest.mark.parametrize("names", [("fc1", "fc3", "fc2"), _SPLIT_NAMES])
def test_expert_names_are_read_from_the_recorded_conversion(names):
    """The checkpoint names come from the load mapping, so a model need not call them ``w1`` / ``w3`` / ``w2``.

    A checkpoint that already stores the module names needs no rename.
    """
    weights = _split_experts()
    official = dict(zip(_SPLIT_NAMES, names, strict=True))

    exported = _export(weights, _minimax_expert_conversions(*names))

    assert len(exported) == len(weights)
    for key, tensor in weights.items():
        proj = next(proj for proj in _SPLIT_NAMES if f".{proj}." in key)
        assert exported[key.replace(proj, official[proj])] is tensor


def test_no_minimax_name_is_needed_to_restore_checkpoint_names():
    """Container, block, expert and fused-linear names all come from the recorded conversions and the model."""
    from transformers.core_model_loading import (
        Concatenate,
        MergeModulelist,
        WeightConverter,
        WeightRenaming,
        revert_weight_conversion,
    )

    conversions = [
        WeightRenaming(source_patterns=r"\.moe\.", target_patterns=r"\.ffn\."),
        WeightConverter(
            source_patterns=[r"\.routed.*.a.weight", r"\.routed.*.c.weight"],
            target_patterns=r"\.routed.gate_up_proj",
            operations=[MergeModulelist(dim=0), Concatenate(dim=1)],
        ),
        WeightConverter(
            source_patterns=r"\.routed.*.b.weight",
            target_patterns=r"\.routed.down_proj",
            operations=[MergeModulelist(dim=0)],
        ),
        WeightConverter(
            source_patterns=[r"\.left.weight", r"\.right.weight"],
            target_patterns=r"\.left_right.weight",
            operations=[Concatenate(dim=0)],
        ),
    ]
    fused = _filled((4, 6), 0, torch.float32)
    scale = torch.tensor(3.0)
    weights = {
        **_split_experts("model.layers.0.ffn.routed"),
        "model.layers.0.ffn.router.weight": torch.zeros(2, 2),
        "model.layers.0.ffn.bias": torch.zeros(2),
        "model.layers.0.ffn.shared.left_right.weight": fused,
        "model.layers.0.ffn.shared.left_right.weight_quantizer.scale": scale,
        # A dense block has no experts, so its ``ffn`` keeps its name.
        "model.layers.1.ffn.proj.weight": torch.zeros(2, 2),
    }
    model = _ExportModel(weights, conversions)

    _extend_weight_conversions(model, QUARK_WEIGHT_CONVERSIONS)
    restored = revert_weight_conversion(model, get_state_dict_for_export(model))

    for index in range(2):
        for name in "abc":
            assert f"model.layers.0.moe.routed.{index}.{name}.weight" in restored
    assert "model.layers.0.moe.router.weight" in restored
    assert "model.layers.0.moe.bias" in restored
    assert torch.equal(restored["model.layers.0.moe.shared.left.weight"], fused[:2])
    assert torch.equal(restored["model.layers.0.moe.shared.right.weight"], fused[2:])
    assert torch.equal(restored["model.layers.0.moe.shared.left_right.weight_scale"], scale)
    assert not any(key.endswith((".left.weight_scale", ".right.weight_scale")) for key in restored)
    assert "model.layers.1.ffn.proj.weight" in restored


def _fused_dense_weights(**scales):
    """The state dict of a fused dense linear, with its quantizer tensors under the names given."""
    weights = {"model.language_model.layers.0.mlp.gate_up_proj.weight": torch.arange(16.0).reshape(4, 4)}
    for name, tensor in scales.items():
        weights[f"model.language_model.layers.0.mlp.gate_up_proj.{name}"] = tensor
    return weights


def _dense_fusion_conversions():
    from transformers.core_model_loading import Concatenate, WeightConverter, WeightRenaming

    return [
        WeightRenaming(source_patterns=r"^language_model\.model\.", target_patterns="model.language_model."),
        WeightConverter(
            source_patterns=[r"\.gate_proj.weight", r"\.up_proj.weight"],
            target_patterns=r"\.gate_up_proj.weight",
            operations=[Concatenate(dim=0)],
        ),
    ]


@pytest.mark.parametrize("fake_quantized", [False, True])
def test_flattened_fused_dense_scales_are_split_or_hidden_on_save(fake_quantized):
    """``QuantLinear.state_dict`` writes ``weight_scale``/``input_scale`` flat, without ``_quantizer``.

    A 0-d weight scale must not reach the converter's ``chunk``. Real export keeps it on the fused
    linear; fake export splits it onto the parts, copying the input scale.
    """
    from transformers.core_model_loading import revert_weight_conversion

    weights = _fused_dense_weights(weight_scale=torch.tensor(0.5), input_scale=torch.tensor([1.0, 2.0, 3.0, 4.0]))
    model = _ExportModel(dict(weights), _dense_fusion_conversions())
    if fake_quantized:
        _scope_fake_quantized_conversions(model)
    else:
        _extend_weight_conversions(model, QUARK_WEIGHT_CONVERSIONS)

    saved = revert_weight_conversion(model, get_state_dict_for_export(model))

    prefix = "language_model.model.layers.0.mlp."
    if fake_quantized:
        input_scale = weights["model.language_model.layers.0.mlp.gate_up_proj.input_scale"]
        assert torch.equal(saved[f"{prefix}gate_proj.input_scale"], input_scale)
        assert torch.equal(saved[f"{prefix}up_proj.input_scale"], input_scale)
        assert saved[f"{prefix}gate_proj.weight_scale"].ndim == 0
        assert saved[f"{prefix}up_proj.weight_scale"].ndim == 0
    else:
        assert saved[f"{prefix}gate_up_proj.weight_scale"].ndim == 0
        assert saved[f"{prefix}gate_up_proj.input_scale"].shape == (4,)
    assert f"{prefix}gate_proj.weight" in saved and f"{prefix}up_proj.weight" in saved


def test_awq_export_keeps_module_names_for_a_fused_dense_linear():
    """AWQ export uses module names for a fused dense linear, as on main.

    Extending the recorded conversions with the AWQ renames gives unprefixed keys on 5.16.1 and
    checkpoint names with unsplit scales on 5.22.2.
    """
    from transformers.core_model_loading import revert_weight_conversion

    weights = _fused_dense_weights(**{"weight_quantizer.scale": torch.ones(4, 1)})
    model = _ExportModel(dict(weights), _dense_fusion_conversions())
    _use_awq_weight_conversions(model)

    saved = revert_weight_conversion(model, get_state_dict_for_export(model))

    assert not any(key.startswith(".") for key in saved)
    assert "model.language_model.layers.0.mlp.gate_up_proj.qweight" in saved
    assert not any("mlp." in key and key.split("mlp.")[1].startswith(("gate_proj", "up_proj")) for key in saved)


def test_fp8_weight_scale_inv_of_a_fused_dense_linear_is_split_by_its_converter():
    """A loaded FP8 ``weight_scale_inv`` has its own recorded converter and is not kept on the fused linear."""
    from transformers.core_model_loading import Concatenate, WeightConverter, revert_weight_conversion

    from quark.torch.export.safetensors import _drop_scales_without_fp8_weights

    prefix = "model.language_model.layers.0.mlp.gate_up_proj"
    weights = {
        f"{prefix}.weight": torch.zeros(4, 4).to(torch.float8_e4m3fn),
        f"{prefix}.weight_scale_inv": torch.ones(2, 1),
    }
    conversions = [
        *_dense_fusion_conversions(),
        WeightConverter(
            source_patterns=[r"\.gate_proj.weight_scale_inv", r"\.up_proj.weight_scale_inv"],
            target_patterns=r"\.gate_up_proj.weight_scale_inv",
            operations=[Concatenate(dim=0)],
        ),
    ]
    model = _ExportModel(dict(weights), conversions)
    _extend_weight_conversions(model, QUARK_WEIGHT_CONVERSIONS)

    state_dict = get_state_dict_for_export(model)
    _drop_scales_without_fp8_weights(state_dict)
    saved = revert_weight_conversion(model, state_dict)

    for part in ("gate_proj", "up_proj"):
        assert saved[f"language_model.model.layers.0.mlp.{part}.weight_scale_inv"].shape == (1, 1)

    # The parts' rows are equal, and import has only the model's own conversions, without the
    # quantizer's scale converter. The scale was cut on export, so it is concatenated.
    imported = _checkpoint_names_to_module_names(saved, _dense_fusion_conversions(), _import_names(weights))
    assert imported[f"{prefix}.weight_scale_inv"].shape == (2, 1)


_FUSED = "model.language_model.layers.0.mlp.gate_up_proj"
_FILE_LEAF = {"weight_quantizer.scale": "weight_scale", "input_quantizer.scale": "input_scale"}


@pytest.mark.parametrize("transposed", [True, False])
def test_a_transposed_packed_fused_weight_keeps_the_fused_name(transposed):
    """A packed int4 weight is ``[in_features, out_features // 8]``, so cutting dim 0 would cut the input.

    Its weight stays on the fused linear with its scales. A weight stored as ``[out_features, ...]``
    is still written as its parts.
    """
    from transformers.core_model_loading import revert_weight_conversion

    out_features = 16
    weight = _filled((8, 2) if transposed else (out_features, 2), 1, torch.int32)
    weights = {
        f"{_FUSED}.weight": weight,
        f"{_FUSED}.weight_quantizer.scale": torch.arange(1.0, 33.0).reshape(2, out_features),
        f"{_FUSED}.weight_quantizer.zero_point": _filled((2, 2), 7, torch.int32),
    }
    model = _ExportModel({key: tensor.clone() for key, tensor in weights.items()}, _dense_fusion_conversions())
    model.get_submodule(_FUSED).out_features = out_features
    _extend_weight_conversions(model, QUARK_WEIGHT_CONVERSIONS)

    saved = revert_weight_conversion(model, get_state_dict_for_export(model))

    prefix = "language_model.model.layers.0.mlp."
    assert not any("_quark_fused" in key for key in saved)
    assert (f"{prefix}gate_up_proj.weight" in saved) == transposed
    assert (f"{prefix}gate_proj.weight" in saved) != transposed
    imported = _checkpoint_names_to_module_names(saved, _dense_fusion_conversions(), _import_names(weights))
    for key, tensor in weights.items():
        leaf = key.removeprefix(f"{_FUSED}.")
        assert torch.equal(imported[f"{_FUSED}.{_FILE_LEAF.get(leaf, leaf.replace('_quantizer.', '_'))}"], tensor), leaf


def _scale_companion(leaf: str) -> object:
    """The converter that an FP8 quantizer adds next to the fused dense linear's ``weight`` converter."""
    from transformers.core_model_loading import Concatenate, WeightConverter

    return WeightConverter(
        source_patterns=[rf"\.gate_proj.{leaf}", rf"\.up_proj.{leaf}"],
        target_patterns=rf"\.gate_up_proj.{leaf}",
        operations=[Concatenate(dim=0)],
    )


def _round_trip_cases() -> list:
    scales = {"0d": torch.tensor(0.5), "per_channel": torch.arange(1.0, 5.0).reshape(4, 1), "one": torch.tensor([0.5])}
    cases = []
    for path in ("real", "fake"):
        weight_scale, input_scale = (
            ("weight_quantizer.scale", "input_quantizer.scale") if path == "real" else ("weight_scale", "input_scale")
        )
        for companion in (None, "weight_scale_inv", "weight_scale"):
            for shape, scale in scales.items():
                weights = {
                    f"{_FUSED}.weight": torch.arange(8.0).reshape(4, 2),
                    f"{_FUSED}.{weight_scale}": scale,
                    f"{_FUSED}.{input_scale}": torch.tensor(2.0),
                }
                cases.append(pytest.param(path, companion, weights, id=f"quark-{path}-{companion}-{shape}"))
        for leaf, scale in (
            ("weight_scale_inv", torch.tensor([[0.5], [0.7]])),
            ("weight_scale_inv", torch.tensor([[0.5], [0.5]])),
            ("weight_scale", torch.arange(1.0, 5.0).reshape(4, 1)),
            ("weight_scale", torch.tensor([0.5, 0.7])),
            ("weight_scale", torch.tensor([0.5, 0.5])),
        ):
            rows = scale.shape[0] * (2 if scale.ndim == 2 and leaf == "weight_scale_inv" else 1)
            weights = {f"{_FUSED}.weight": torch.zeros(rows, 2).to(torch.float8_e4m3fn), f"{_FUSED}.{leaf}": scale}
            case_id = f"fp8_source-{path}-{leaf}-{'x'.join(map(str, scale.shape))}-{scale.flatten().tolist()}"
            cases.append(pytest.param(path, leaf, weights, id=case_id))
    return cases


@pytest.mark.parametrize("path, companion, weights", _round_trip_cases())
def test_fused_dense_linear_round_trips(path, companion, weights):
    """Every tensor of a fused dense linear comes back unchanged through export and import.

    Covers Quark's own scales (real and fake export, 0-d / per-channel / ``[1]``), an FP8 quantizer's
    scale converter recorded next to them, and an FP8 source layer kept as it is. Import has only
    the model's own conversions, as in ``import_model_from_safetensors``.
    """
    from transformers.core_model_loading import revert_weight_conversion

    from quark.torch.export.safetensors import _drop_scales_without_fp8_weights

    recorded = [*_dense_fusion_conversions(), *([_scale_companion(companion)] if companion else [])]
    model = _ExportModel({key: tensor.clone() for key, tensor in weights.items()}, recorded)
    if path == "real":
        _extend_weight_conversions(model, QUARK_WEIGHT_CONVERSIONS)
    else:
        _scope_fake_quantized_conversions(model)

    state_dict = get_state_dict_for_export(model)
    _drop_scales_without_fp8_weights(state_dict)
    saved = revert_weight_conversion(model, state_dict)
    assert not any("_quark_fused" in key for key in saved)

    imported = _checkpoint_names_to_module_names(saved, _dense_fusion_conversions(), _import_names(weights))
    for key, tensor in weights.items():
        leaf = key.removeprefix(f"{_FUSED}.")
        restored = imported[f"{_FUSED}.{_FILE_LEAF.get(leaf, leaf) if path == 'real' else leaf}"]
        assert restored.shape == tensor.shape, leaf
        assert torch.equal(restored.float(), tensor.float()), leaf
