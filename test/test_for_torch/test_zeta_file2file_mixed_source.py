#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# ruff: noqa: E402 -- Check optional dependencies before importing Quark.

import json
from types import SimpleNamespace

import pytest
import torch

safetensors_torch = pytest.importorskip("safetensors.torch")
pytest.importorskip("transformers")
load_file, save_file = safetensors_torch.load_file, safetensors_torch.save_file

from quark.common.utils.testing_utils import torch_device
from quark.experimental.torch.mix_precision.config import MixPrecisionConfig
from quark.experimental.torch.mix_precision.quantizer import (
    MixPrecisionQuantizer,
    _resolve_source_weight_bitwidths_by_layer,
)
from quark.torch.export.api import import_model_from_safetensors
from quark.torch.quantization.config.config import QConfig
from quark.torch.quantization.config.template import FP8Scheme, MXFP4_FP8Scheme, MXFP4Scheme, PTPCFP8Scheme
from quark.torch.quantization.file2file_quantization import (
    _build_exclude_aware_quant_config,
    _load_safetensor_with_recover,
    quantize_model_per_safetensor,
)
from quark.torch.quantization.file2file_utils import read_checkpoint_inventory


def _write_source_shards(path, weights, companions, layout):
    weight_shard = "weights/model.safetensors" if layout == "nested" else "weights.safetensors"
    shards = {weight_shard: dict(weights)}
    scale_shard = weight_shard if layout == "local" else "metadata/scales.safetensors"
    shards.setdefault(scale_shard, {}).update(companions)
    for filename, tensors in shards.items():
        target = path / filename
        target.parent.mkdir(exist_ok=True)
        save_file(tensors, str(target))
    return {key: filename for filename, tensors in shards.items() for key in tensors}


@pytest.mark.parametrize("layout", ["local", "split", "nested"])
@pytest.mark.parametrize("preserve", [False, True])
def test_mxfp8_source_recovery(tmp_path, layout, preserve):
    """Apply E8M0 scales before conversion; preserve excluded source values exactly."""
    name = "model.layers.0.q_proj.weight"
    weight = torch.ones((2, 64), dtype=torch.float8_e4m3fn)
    scale = torch.tensor([[126, 128], [128, 126]], dtype=torch.uint8)
    weight_map = _write_source_shards(tmp_path, {name: weight}, {name + "_scale_inv": scale}, layout)
    config = QConfig(
        global_quant_config=MXFP4Scheme().config, exclude=[name.removesuffix(".weight")] if preserve else []
    )
    recovered = {}
    for shard in sorted(set(weight_map.values())):
        tensors = _load_safetensor_with_recover(
            str(tmp_path / shard),
            config,
            torch_device,
            preserve,
            model_dtype=torch.bfloat16,
            hf_model_config={"quantization_config": {"quant_method": "mxfp8", "weight_block_size": [1, 32]}},
            weight_map=weight_map,
        )
        assert recovered.keys().isdisjoint(tensors)
        recovered.update(tensors)
    if preserve:
        assert recovered[name].dtype == weight.dtype
        torch.testing.assert_close(recovered[name].float().cpu(), weight.float(), rtol=0, atol=0)
        torch.testing.assert_close(recovered[name + "_scale"].cpu(), scale, rtol=0, atol=0)
        assert name + "_scale_inv" not in recovered
    else:
        assert recovered[name].dtype == torch.bfloat16
        expected = torch.pow(2.0, scale.float() - 127).repeat_interleave(32, dim=-1)
        torch.testing.assert_close(recovered[name].float().cpu(), expected, rtol=0, atol=0)
        assert set(recovered) == {name}


def _write_mixed_source(tmp_path):
    dense, expert = "model.layers.0.self_attn.q_proj", "model.layers.0.block_sparse_moe.experts.0.w1"
    save_file(
        {
            dense + ".weight": torch.ones((2, 32), dtype=torch.float8_e4m3fn),
            dense + ".weight_scale_inv": torch.full((2, 1), 128, dtype=torch.uint8),
            expert + ".weight_packed": torch.full((2, 16), 0x22, dtype=torch.uint8),
            expert + ".weight_scale": torch.ones((2, 2), dtype=torch.float8_e4m3fn),
            expert + ".weight_global_scale": torch.tensor(4.0),
            expert + ".input_global_scale": torch.tensor(8.0),
        },
        str(tmp_path / "model.safetensors"),
    )
    source = {
        "quantization_config": {
            "quant_method": "mxfp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [1, 32],
            "group_size": 16,
            "moe_quant_algo": "NVFP4",
            "moe_quant_format": "nvfp4-pack-quantized",
        }
    }
    (tmp_path / "config.json").write_text(json.dumps(source))
    config = QConfig(global_quant_config=MXFP4Scheme().config, exclude=[dense, expert])
    return source, config, dense, expert


def test_mixed_source_preserved_config(tmp_path):
    """Retained layers must describe their own payload, rather than the root default."""
    source, config, dense, expert = _write_mixed_source(tmp_path)
    retained = _build_exclude_aware_quant_config(str(tmp_path), config, source, True)
    assert retained.exclude == []
    assert retained.layer_quant_config[dense].weight.scale_type.value == "float8_e8m0fnu"
    assert retained.layer_quant_config[dense].weight.scale_format == "e8m0"
    assert retained.layer_quant_config[dense].weight.group_size is None
    assert retained.layer_quant_config[dense].input_tensors.scale_type.value == "float8_e8m0fnu"
    assert isinstance(retained.layer_quant_config[expert].weight, list)
    assert retained.layer_quant_config[expert].weight[0].group_size == 16


def test_explicit_file2file_search_uses_checkpoint_names(tmp_path, monkeypatch):
    source, _, dense, expert = _write_mixed_source(tmp_path)
    source.update(
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=1,
        num_experts=1,
        num_experts_per_tok=1,
        moe_intermediate_size=2,
    )
    (tmp_path / "config.json").write_text(json.dumps(source))
    quantizer = MixPrecisionQuantizer(MixPrecisionConfig(file2file_quantization=True))

    def load_structure(_path):
        raise AssertionError("File-to-file search must use the physical checkpoint names")

    monkeypatch.setattr(quantizer, "_load_search_model", load_structure)
    model, metadata, metadata_source = quantizer._load_search_metadata(str(tmp_path))
    assert metadata_source == "checkpoint"
    assert model is metadata
    assert dense in metadata.partition_layers["self_attn"]
    assert expert in metadata.partition_layers["routed_moe"]
    assert _resolve_source_weight_bitwidths_by_layer(model, str(tmp_path), metadata.partition_layers) == {
        dense: 8,
        expert: 4,
    }


def test_nvfp4_inventory_with_explicit_shape(tmp_path):
    _, _, _, expert = _write_mixed_source(tmp_path)
    path = tmp_path / "model.safetensors"
    tensors = load_file(str(path))
    tensors[expert + ".weight_shape"] = torch.tensor([2, 32])
    save_file(tensors, str(path))
    tensor = read_checkpoint_inventory(str(tmp_path))[expert + ".weight_packed"]
    assert tensor.logical_shape == (2, 32)
    assert tensor.quantization_mode == "nvfp4"


def test_mixed_source_search_bitwidths(tmp_path):
    source, _, dense, expert = _write_mixed_source(tmp_path)
    model = SimpleNamespace(config=source)
    assert _resolve_source_weight_bitwidths_by_layer(
        model, str(tmp_path), {"self_attn": {dense}, "routed_moe": {expert}}
    ) == {dense: 8, expert: 4}


def test_mixed_source_export_keeps_native_layers(tmp_path):
    source_path, output_path = tmp_path / "source", tmp_path / "output"
    source_path.mkdir()
    source, config, dense, expert = _write_mixed_source(source_path)
    quantize_model_per_safetensor(
        str(source_path),
        config,
        str(output_path),
        keep_excluded_layers_as_original_model_state=True,
        device=torch_device,
    )
    exported = load_file(str(output_path / "model.safetensors"))
    assert exported[dense + ".weight"].dtype == torch.float8_e4m3fn
    assert exported[expert + ".weight"].dtype == torch.uint8
    assert exported[expert + ".weight_scale_2"].item() == 0.25
    assert exported[expert + ".input_scale_2"].item() == 0.125
    index = json.loads((output_path / "model.safetensors.index.json").read_text())
    assert set(index["weight_map"]) == set(exported)
    assert read_checkpoint_inventory(str(output_path))[expert + ".weight"].logical_shape == (2, 32)

    model = torch.nn.Module()
    for name in (dense, expert):
        parent = model
        *parent_names, layer_name = name.split(".")
        for parent_name in parent_names:
            if not hasattr(parent, parent_name):
                parent.add_module(parent_name, torch.nn.Module())
            parent = getattr(parent, parent_name)
        parent.add_module(layer_name, torch.nn.Linear(32, 2, bias=False, dtype=torch.bfloat16, device=torch_device))
    imported = import_model_from_safetensors(model, str(output_path))
    for name, expected in ((dense, 2.0), (expert, 0.25)):
        layer = imported.get_submodule(name)
        recovered = layer.weight_quantizer(layer.weight).float().cpu()
        torch.testing.assert_close(recovered, torch.full((2, 32), expected), rtol=0, atol=0)


@pytest.mark.parametrize("scheme", [MXFP4Scheme, MXFP4_FP8Scheme, PTPCFP8Scheme, FP8Scheme])
def test_mixed_source_requantization_matches_float_source(tmp_path, scheme):
    """Recovery must feed correctly scaled weights into each requested export scheme."""
    mixed_path, float_path = tmp_path / "mixed", tmp_path / "float"
    mixed_path.mkdir()
    float_path.mkdir()
    _, _, dense, expert = _write_mixed_source(mixed_path)
    save_file(
        {
            dense + ".weight": torch.full((2, 32), 2.0, dtype=torch.bfloat16),
            expert + ".weight": torch.full((2, 32), 0.25, dtype=torch.bfloat16),
        },
        str(float_path / "model.safetensors"),
    )
    (float_path / "config.json").write_text("{}")
    config = QConfig(global_quant_config=scheme().config)
    outputs = []
    for source in (mixed_path, float_path):
        output = tmp_path / (source.name + "_output")
        quantize_model_per_safetensor(str(source), config, str(output), device=torch_device)
        outputs.append(load_file(str(output / "model.safetensors")))
    assert outputs[0].keys() == outputs[1].keys()
    for name in outputs[0]:
        assert outputs[0][name].dtype == outputs[1][name].dtype
        torch.testing.assert_close(outputs[0][name].float(), outputs[1][name].float(), rtol=0, atol=0)


@pytest.mark.parametrize("global_scale", [0.0, float("nan")])
def test_nvfp4_invalid_global_scale(tmp_path, global_scale):
    source, config, dense, expert = _write_mixed_source(tmp_path)
    path = tmp_path / "model.safetensors"
    tensors = load_file(str(path))
    tensors[expert + ".weight_global_scale"] = torch.tensor(global_scale)
    save_file(tensors, str(path))
    with pytest.raises(ValueError, match="global scale"):
        _load_safetensor_with_recover(
            str(path), config, torch_device, True, model_dtype=torch.bfloat16, hf_model_config=source
        )


@pytest.mark.parametrize("layout", ["local", "split", "nested"])
@pytest.mark.parametrize("preserve", [False, True])
def test_nvfp4_source_recovery(tmp_path, layout, preserve):
    """NVFP4 global scales are reciprocals of Quark's scale-of-scales."""
    name = "model.layers.0.experts.0.w1.weight"
    packed = torch.full((2, 16), 0x22, dtype=torch.uint8)
    scale = torch.ones((2, 2), dtype=torch.float8_e4m3fn)
    companions = {
        name + "_scale": scale,
        name + "_global_scale": torch.tensor(4.0),
        name.removesuffix(".weight") + ".input_global_scale": torch.tensor(8.0),
    }
    weight_map = _write_source_shards(tmp_path, {name + "_packed": packed}, companions, layout)
    hf_config = {
        "quantization_config": {
            "quant_method": "mxfp8",
            "weight_block_size": [1, 32],
            "moe_quant_algo": "NVFP4",
            "moe_quant_format": "nvfp4-pack-quantized",
            "group_size": 16,
        }
    }
    (tmp_path / "config.json").write_text(json.dumps(hf_config))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    inventory = read_checkpoint_inventory(str(tmp_path))
    assert inventory[name + "_packed"].logical_shape == (2, 32)
    config = QConfig(
        global_quant_config=MXFP4Scheme().config, exclude=[name.removesuffix(".weight")] if preserve else []
    )
    recovered = {}
    for shard in sorted(set(weight_map.values())):
        tensors = _load_safetensor_with_recover(
            str(tmp_path / shard),
            config,
            torch_device,
            preserve,
            model_dtype=torch.bfloat16,
            hf_model_config=hf_config,
            weight_map=weight_map,
        )
        assert recovered.keys().isdisjoint(tensors)
        recovered.update(tensors)
    if preserve:
        torch.testing.assert_close(recovered[name].cpu(), packed, rtol=0, atol=0)
        torch.testing.assert_close(recovered[name + "_scale"].float().cpu(), scale.float(), rtol=0, atol=0)
        assert recovered[name + "_scale_2"].item() == 0.25
        assert recovered[name.removesuffix(".weight") + ".input_scale_2"].item() == 0.125
    else:
        assert recovered[name].shape == (2, 32)
        torch.testing.assert_close(recovered[name].float().cpu(), torch.full((2, 32), 0.25), rtol=0, atol=0)
        assert set(recovered) == {name}
