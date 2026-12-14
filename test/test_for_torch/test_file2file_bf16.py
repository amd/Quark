#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""File-to-file ``bf16`` scheme: selected weights are written as their dequantized bfloat16 value.

Layer selection is the same as for quantization: weights matched by ``exclude`` are not touched
(and keep their source format with ``keep_excluded_layers_as_original_model_state``); every other
Linear weight is recovered from its source format and written as bfloat16 without a scale.
"""

import glob
import json
import os
import tempfile

import pytest
import torch
from safetensors.torch import load_file, save_file

from quark.common.utils.testing_utils import require_torch_cuda, torch_device
from quark.torch import LLMTemplate
from quark.torch.quantization.config.type import Dtype
from quark.torch.quantization.file2file_quantization import quantize_model_per_safetensor

LAYER = "model.layers.0"
SHARD = "model-00001-of-00001.safetensors"


def _write_checkpoint(model_dir: str, tensors: dict[str, torch.Tensor], quantization_config: dict | None) -> None:
    os.makedirs(model_dir)
    save_file(tensors, os.path.join(model_dir, SHARD))
    with open(os.path.join(model_dir, "model.safetensors.index.json"), "w") as index_file:
        json.dump({"metadata": {}, "weight_map": dict.fromkeys(tensors, SHARD)}, index_file)
    config: dict = {"model_type": "llama", "torch_dtype": "bfloat16"}
    if quantization_config is not None:
        config["quantization_config"] = quantization_config
    with open(os.path.join(model_dir, "config.json"), "w") as config_file:
        json.dump(config, config_file)


def _run(
    model_dir: str, output_dir: str, layer_config: dict | None = None, keep_excluded: bool = False, **template_kwargs
) -> None:
    """Run file-to-file. ``keep_excluded`` is only meaningful for pre-quantized sources."""
    template_kwargs.setdefault("scheme", "bf16")
    quant_config = LLMTemplate.get("llama").get_config(layer_config=layer_config, **template_kwargs)
    quantize_model_per_safetensor(
        model_dir,
        quant_config,
        output_dir,
        keep_excluded_layers_as_original_model_state=keep_excluded,
        device=torch_device,
    )


def _load_output(output_dir: str) -> tuple[dict[str, torch.Tensor], dict]:
    tensors: dict[str, torch.Tensor] = {}
    for path in glob.glob(os.path.join(output_dir, "*.safetensors")):
        tensors.update(load_file(path))
    with open(os.path.join(output_dir, "config.json")) as config_file:
        return tensors, json.load(config_file)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_bf16_float_source_without_quantized_layers(dtype):
    """A floating-point source: selected Linear weights become bfloat16 and no quantization_config is written."""
    source = {
        f"{LAYER}.self_attn.q_proj.weight": torch.randn(64, 64).to(dtype),
        f"{LAYER}.mlp.up_proj.weight": torch.randn(64, 64),
        f"{LAYER}.input_layernorm.weight": torch.randn(64),
    }
    with tempfile.TemporaryDirectory() as tmp_dir:
        model_dir, output_dir = os.path.join(tmp_dir, "model"), os.path.join(tmp_dir, "out")
        _write_checkpoint(model_dir, source, quantization_config=None)
        _run(model_dir, output_dir, exclude_layers=["*mlp*"])
        output, config = _load_output(output_dir)

    q_proj = f"{LAYER}.self_attn.q_proj.weight"
    assert output[q_proj].dtype == torch.bfloat16
    assert torch.equal(output[q_proj], source[q_proj].to(torch.bfloat16))
    for name in (f"{LAYER}.mlp.up_proj.weight", f"{LAYER}.input_layernorm.weight"):
        assert torch.equal(output[name], source[name]) and output[name].dtype == torch.float32
    assert set(output) == set(source)
    assert "quantization_config" not in config


@require_torch_cuda
def test_bf16_fp8_source_keeps_excluded_layers():
    """An FP8 source: selected layers are dequantized; excluded layers and config.json keep the source format."""
    weight_scale = torch.tensor([[0.25]])
    source = {
        f"{LAYER}.self_attn.q_proj.weight": (torch.randn(128, 128) * 4).to(torch.float8_e4m3fn),
        f"{LAYER}.self_attn.q_proj.weight_scale_inv": weight_scale,
        f"{LAYER}.mlp.up_proj.weight": (torch.randn(128, 128) * 4).to(torch.float8_e4m3fn),
        f"{LAYER}.mlp.up_proj.weight_scale_inv": weight_scale.clone(),
    }
    experts = [f"{LAYER}.moe.experts.{index}.up_proj" for index in range(2)]
    for expert in experts:
        source[f"{expert}.weight"] = (torch.randn(128, 128) * 4).to(torch.float8_e4m3fn)
        source[f"{expert}.weight_scale_inv"] = weight_scale.clone()
    fp8_config = {"quant_method": "fp8", "fmt": "e4m3", "activation_scheme": "dynamic", "weight_block_size": [128, 128]}
    with tempfile.TemporaryDirectory() as tmp_dir:
        model_dir, output_dir = os.path.join(tmp_dir, "model"), os.path.join(tmp_dir, "out")
        _write_checkpoint(model_dir, source, fp8_config)
        _run(model_dir, output_dir, keep_excluded=True, exclude_layers=["*mlp*"])
        output, config = _load_output(output_dir)

    q_proj = f"{LAYER}.self_attn.q_proj"
    expected = (source[f"{q_proj}.weight"].double() * 0.25).to(torch.bfloat16)
    assert output[f"{q_proj}.weight"].dtype == torch.bfloat16
    assert torch.equal(output[f"{q_proj}.weight"], expected)
    assert not [name for name in output if name.startswith(q_proj) and name != f"{q_proj}.weight"]

    up_proj = f"{LAYER}.mlp.up_proj"
    for name in (f"{up_proj}.weight", f"{up_proj}.weight_scale_inv"):
        assert output[name].dtype == source[name].dtype
        assert torch.equal(output[name].view(torch.uint8), source[name].view(torch.uint8))
    expert_weights = {f"{expert}.weight" for expert in experts}
    assert set(output) == {f"{q_proj}.weight", f"{up_proj}.weight", f"{up_proj}.weight_scale_inv"} | expert_weights

    # All experts of the MoE block are bfloat16, so the fused experts module is skipped as a whole.
    skipped = sorted([q_proj, *experts, f"{LAYER}.moe.experts"])
    assert config["quantization_config"] == {**fp8_config, "modules_to_not_convert": skipped}


@require_torch_cuda
def test_bf16_fp8_source_without_quantized_layers_left():
    """Dequantizing every quantized layer of a source drops quantization_config."""
    source = {
        f"{LAYER}.self_attn.q_proj.weight": (torch.randn(128, 128) * 4).to(torch.float8_e4m3fn),
        f"{LAYER}.self_attn.q_proj.weight_scale_inv": torch.tensor([[0.5]]),
    }
    fp8_config = {"quant_method": "fp8", "fmt": "e4m3", "activation_scheme": "dynamic", "weight_block_size": [128, 128]}
    with tempfile.TemporaryDirectory() as tmp_dir:
        model_dir, output_dir = os.path.join(tmp_dir, "model"), os.path.join(tmp_dir, "out")
        _write_checkpoint(model_dir, source, fp8_config)
        _run(model_dir, output_dir, keep_excluded=True, exclude_layers=[])
        output, config = _load_output(output_dir)

    assert set(output) == {f"{LAYER}.self_attn.q_proj.weight"}
    assert "quantization_config" not in config


def test_bf16_layer_scheme_next_to_quantization():
    """``bf16`` as a per-layer scheme: that layer is bfloat16, the others are quantized as usual."""
    source = {f"{LAYER}.self_attn.{name}.weight": torch.randn(64, 64) for name in ("q_proj", "o_proj")}
    with tempfile.TemporaryDirectory() as tmp_dir:
        model_dir, output_dir = os.path.join(tmp_dir, "model"), os.path.join(tmp_dir, "out")
        _write_checkpoint(model_dir, source, quantization_config=None)
        _run(model_dir, output_dir, scheme="mxfp4", layer_config={"*o_proj": "bf16"}, exclude_layers=[])
        output, config = _load_output(output_dir)

    o_proj = f"{LAYER}.self_attn.o_proj"
    assert torch.equal(output[f"{o_proj}.weight"], source[f"{o_proj}.weight"].to(torch.bfloat16))
    assert f"{o_proj}.weight_scale" not in output
    assert f"{LAYER}.self_attn.q_proj.weight_scale" in output
    quantization_config = config["quantization_config"]
    assert o_proj in quantization_config["exclude"]
    assert quantization_config["global_quant_config"]["weight"]["dtype"] == Dtype.fp4.value
    assert not quantization_config["layer_quant_config"]


@pytest.mark.parametrize("split_activation_scales", [False, True])
def test_bf16_static_fp8_source_drops_activation_scales(split_activation_scales):
    """BF16 modules drop static activation scales, including companions stored in another shard."""
    attention = [f"{LAYER}.self_attn.{name}_proj" for name in ("q", "k", "v", "o")]
    mlp = f"{LAYER}.mlp.up_proj"
    source = {}
    for module in [*attention, mlp]:
        source[f"{module}.weight"] = torch.full((64, 64), 16.0).to(torch.float8_e4m3fn)
        source[f"{module}.weight_scale"] = torch.tensor([0.01])
        source[f"{module}.input_scale"] = torch.tensor([0.125])
        source[f"{module}.input_global_scale"] = torch.tensor([0.5])
    quant_args = {"num_bits": 8, "type": "float", "strategy": "tensor", "group_size": None, "symmetric": True}
    source_config = {
        "quant_method": "compressed-tensors",
        "format": "float-quantized",
        "quantization_status": "compressed",
        "config_groups": {
            "group_0": {
                "targets": ["Linear"],
                "weights": quant_args,
                "input_activations": {**quant_args, "dynamic": False},
            }
        },
        "ignore": [],
    }
    with tempfile.TemporaryDirectory() as tmp_dir:
        model_dir, output_dir = os.path.join(tmp_dir, "model"), os.path.join(tmp_dir, "out")
        _write_checkpoint(model_dir, source, source_config)
        if split_activation_scales:
            activation_scales = {name: value for name, value in source.items() if ".input_" in name}
            weights = {name: value for name, value in source.items() if name not in activation_scales}
            scale_shard = "activation-scales.safetensors"
            save_file(weights, os.path.join(model_dir, SHARD))
            save_file(activation_scales, os.path.join(model_dir, scale_shard))
            weight_map = {**dict.fromkeys(weights, SHARD), **dict.fromkeys(activation_scales, scale_shard)}
            with open(os.path.join(model_dir, "model.safetensors.index.json"), "w") as index_file:
                json.dump({"metadata": {}, "weight_map": weight_map}, index_file)
        _run(model_dir, output_dir, keep_excluded=True, exclude_layers=["*mlp*"])
        output, config = _load_output(output_dir)
        with open(os.path.join(output_dir, "model.safetensors.index.json")) as index_file:
            output_map = json.load(index_file)["weight_map"]

    for module in attention:
        weight_name = f"{module}.weight"
        expected = (source[weight_name].float() * source[f"{module}.weight_scale"]).to(torch.bfloat16)
        assert output[weight_name].dtype == torch.bfloat16
        assert torch.equal(output[weight_name], expected)
    for name, tensor in source.items():
        if name.startswith(f"{mlp}."):
            assert output[name].dtype == tensor.dtype
            assert torch.equal(output[name].view(torch.uint8), tensor.view(torch.uint8))
    expected_names = {f"{module}.weight" for module in attention} | {
        name for name in source if name.startswith(f"{mlp}.")
    }
    assert set(output) == set(output_map) == expected_names
    assert config["quantization_config"] == {**source_config, "ignore": sorted(attention)}


@pytest.mark.parametrize(
    ("dtype", "source_config"),
    [
        (torch.int8, None),
        (torch.float8_e4m3fn, None),
        (torch.float8_e4m3fn, {"quant_method": "modelopt"}),
        (torch.float8_e5m2, {"quant_method": "modelopt"}),
    ],
)
def test_bf16_rejects_unrecovered_quantized_weight(dtype, source_config):
    """A quantized weight that file-to-file cannot recover is not silently cast to bfloat16."""
    source = {f"{LAYER}.self_attn.q_proj.weight": torch.full((64, 64), 16.0).to(dtype)}
    if source_config is not None:
        source[f"{LAYER}.self_attn.q_proj.weight_scale"] = torch.tensor([0.01])
    with tempfile.TemporaryDirectory() as tmp_dir:
        model_dir = os.path.join(tmp_dir, "model")
        _write_checkpoint(model_dir, source, quantization_config=source_config)
        with pytest.raises(ValueError, match="Cannot write .* as bfloat16"):
            _run(model_dir, os.path.join(tmp_dir, "out"), exclude_layers=[])
