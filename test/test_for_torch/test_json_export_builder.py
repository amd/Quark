#
# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

import quark.torch.kernel
from quark.common.utils.import_utils import (
    is_gguf_available_and_minimum_version,
    is_safetensors_available,
    is_transformers_available,
)
from quark.common.utils.testing_utils import skip_if_no_gpu, torch_device
from quark.torch import ModelQuantizer, export_gguf, save_params
from quark.torch.export.gguf_export.gguf_model_writer import LlamaModelWriter

if is_safetensors_available():
    from safetensors.torch import load_file

if is_gguf_available_and_minimum_version():
    from gguf import GGUFReader

if is_transformers_available():
    from transformers import LlamaConfig, LlamaForCausalLM

from quark.torch.algorithm.svdquant.svdquant import ErrorCorrectedModule, LowRankCorrectionModule
from quark.torch.export.config.config import JsonExporterConfig
from quark.torch.export.json_export.builder import native_model_info_builder
from quark.torch.export.json_export.builder.native_model_info_builder import NativeModelInfoBuilder
from quark.torch.export.nn.modules import realquantizer
from quark.torch.quantization import GgufSpec, QConfig, QLayerConfig
from quark.torch.quantization.config.type import Dtype
from quark.torch.quantization.constants import GGUF_DTYPES


def test_native_model_info_builder_buffer_export():
    layer = nn.Linear(8, 8, bias=False)
    correction = LowRankCorrectionModule(8, 8, rank=2)
    sf = torch.ones(8) * 2.0
    ecm = ErrorCorrectedModule(correction, layer, smooth_factor=sf)

    class WrapperModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.ecm = ecm

    model = WrapperModel()
    config = JsonExporterConfig()
    builder = NativeModelInfoBuilder(model, config)
    param_dict: dict[str, torch.Tensor] = {}
    builder.build_model_info(param_dict, compressed=False, reorder=False)

    assert "ecm.smooth_factor" in param_dict
    assert torch.allclose(param_dict["ecm.smooth_factor"], sf)


def _quantized_gguf_linears(dtype: Dtype, shapes: list[tuple[int, int]], with_importance: bool) -> nn.Sequential:
    """
    Build linears of the given ``(out_features, in_features)`` shapes quantized to a GGUF format, each with its own
    importance vector if requested, so that a weight encoded with the importance of another one would show.
    """
    generator = torch.Generator().manual_seed(0)
    model = nn.Sequential(*[nn.Linear(in_features, out_features, bias=False) for out_features, in_features in shapes])
    for linear in model:
        linear.weight.data = torch.randn(linear.weight.shape, generator=generator)
    config = QConfig(global_quant_config=QLayerConfig(weight=GgufSpec(dtype=dtype).to_quantization_spec()))
    model = ModelQuantizer(config).quantize_model(model.to(torch_device))
    if with_importance:
        for linear in model:
            observer = linear.weight_quantizer.observer
            observer.importance = (torch.rand(linear.weight.shape[-1], generator=generator) + 0.1).to(torch_device)
    return model


@pytest.mark.parametrize("with_importance", [False, True])
def test_gguf_weights_of_the_same_format_are_encoded_in_one_call_with_unchanged_blocks(with_importance: bool) -> None:
    """
    Verify that the GGUF weights sharing a format, a shape and the importance handling, such as the experts of a
    mixture of experts layer, are encoded together by one call of the real quantizer, up to
    ``GGUF_ENCODING_ELEMENTS_PER_CALL`` elements per call, and that the blocks are those of encoding each weight alone.

    :param bool with_importance: Whether the weights are encoded with their own importance vector.
    """
    model = _quantized_gguf_linears(Dtype.gguf_q4_k, [(16, 256)] * 5 + [(8, 256)], with_importance)
    expected_blocks = [NativeModelInfoBuilder.to_gguf_blocks(linear).cpu() for linear in model]

    # Two of the five weights of the first group fit in one call.
    with (
        patch.object(native_model_info_builder, "GGUF_ENCODING_ELEMENTS_PER_CALL", 2 * 16 * 256),
        patch.object(
            quark.torch.kernel, "non_scaled_real_quantize", wraps=quark.torch.kernel.non_scaled_real_quantize
        ) as encoder,
    ):
        parameters: dict[str, torch.Tensor] = {}
        NativeModelInfoBuilder(model, JsonExporterConfig()).build_model_info(parameters)

    # 2 + 2 + 1 weights of the first group, and the weight of the second one.
    assert encoder.call_count == 4
    for linear_index, blocks in enumerate(expected_blocks):
        exported_blocks = parameters[f"{linear_index}.weight"]
        assert exported_blocks.device.type == "cpu"
        assert torch.equal(exported_blocks, blocks)
    # Encoding a weight in a group also leaves its quantization spec as encoding it alone does.
    assert all(linear.weight_qspec.is_dynamic is False for linear in model)
    # Every exported tensor owns its storage, as safetensors requires.
    data_pointers = {tensor.untyped_storage().data_ptr() for tensor in parameters.values()}
    assert len(data_pointers) == len(parameters)


@pytest.mark.parametrize("with_importance", [False, True])
def test_large_gguf_weight_is_encoded_in_chunks_of_rows_with_unchanged_blocks(with_importance: bool) -> None:
    """
    Verify that a weight with more than ``GGUF_ENCODING_ELEMENTS_PER_CALL`` elements is encoded in chunks of rows,
    which bounds the memory of the encoder, and that the blocks are those of encoding the weight in one call.

    :param bool with_importance: Whether the weight is encoded with an importance vector.
    """
    model = _quantized_gguf_linears(Dtype.gguf_q4_k, [(40, 256)], with_importance)
    expected_blocks = NativeModelInfoBuilder.to_gguf_blocks(model[0])

    with (
        patch.object(realquantizer, "GGUF_ENCODING_ELEMENTS_PER_CALL", 3 * 256),
        patch.object(
            quark.torch.kernel, "non_scaled_real_quantize", wraps=quark.torch.kernel.non_scaled_real_quantize
        ) as encoder,
    ):
        chunked_blocks = NativeModelInfoBuilder.to_gguf_blocks(model[0])

    assert encoder.call_count == 14  # ceil(40 / 3) chunks of 3 rows.
    assert chunked_blocks.shape == expected_blocks.shape
    assert torch.equal(chunked_blocks, expected_blocks)


def test_gguf_weight_with_one_importance_vector_per_matrix_is_encoded_in_chunks_of_matrices() -> None:
    """
    Verify that the chunks of a weight holding several matrices, such as fused experts, are encoded with the importance
    vector of their own matrices, and give the blocks of encoding the whole weight.
    """
    model = _quantized_gguf_linears(Dtype.gguf_q4_k, [(10, 256)], with_importance=True)
    linear = model[0]
    generator = torch.Generator().manual_seed(1)
    linear.weight.data = torch.randn((4, 10, 256), generator=generator).to(torch_device)
    linear.weight_quantizer.observer.importance = (torch.rand((4, 256), generator=generator) + 0.1).to(torch_device)
    expected_blocks = NativeModelInfoBuilder.to_gguf_blocks(linear)

    # Two of the four matrices fit in one call.
    with patch.object(realquantizer, "GGUF_ENCODING_ELEMENTS_PER_CALL", 2 * 10 * 256):
        chunked_blocks = NativeModelInfoBuilder.to_gguf_blocks(linear)

    assert torch.equal(chunked_blocks, expected_blocks)


@pytest.mark.parametrize("importance_kind", ["none", "shared", "per_matrix"])
def test_gguf_stacked_weight_with_matrices_above_the_limit_is_encoded_in_calls_within_the_budget(
    importance_kind: str,
) -> None:
    """
    Verify that a stacked weight ``(E, R, K)`` whose single matrix has more than ``GGUF_ENCODING_ELEMENTS_PER_CALL``
    elements is encoded in chunks of rows inside each matrix, that every call of the encoder stays within the budget,
    and that each chunk gets the importance vector of its own matrix, so the blocks are those of one call.

    :param str importance_kind: No importance, one ``(K,)`` vector shared by all the matrices, or one per matrix.
    """
    model = _quantized_gguf_linears(Dtype.gguf_q4_k, [(10, 256)], with_importance=importance_kind != "none")
    linear = model[0]
    generator = torch.Generator().manual_seed(3)
    linear.weight.data = torch.randn((3, 10, 256), generator=generator).to(torch_device)
    if importance_kind == "per_matrix":
        linear.weight_quantizer.observer.importance = (torch.rand((3, 256), generator=generator) + 0.1).to(torch_device)
    expected_blocks = NativeModelInfoBuilder.to_gguf_blocks(linear)

    budget = 4 * 256  # Less than one matrix (10 * 256), so every matrix is split into chunks of 4 rows at most.
    with (
        patch.object(realquantizer, "GGUF_ENCODING_ELEMENTS_PER_CALL", budget),
        patch.object(
            quark.torch.kernel, "non_scaled_real_quantize", wraps=quark.torch.kernel.non_scaled_real_quantize
        ) as encoder,
    ):
        chunked_blocks = NativeModelInfoBuilder.to_gguf_blocks(linear)

    assert encoder.call_count == 3 * 3  # ceil(10 / 4) chunks for each of the 3 matrices.
    for call in encoder.call_args_list:
        assert call.args[0].numel() <= budget
        importance = call.args[5]
        assert importance is None or importance.shape == (256,)
    assert chunked_blocks.shape == expected_blocks.shape
    assert torch.equal(chunked_blocks, expected_blocks)


def test_gguf_stacked_expert_weights_with_importance_per_module_are_encoded_in_one_call_with_unchanged_blocks() -> None:
    """
    Verify that the GGUF weights of several modules holding stacked experts, each a 3-D ``(E, R, K)`` weight with a
    1-D importance vector ``(K,)``, are encoded together by one call of the real quantizer, and that the blocks are
    those of encoding each module alone. The importance vectors must be expanded to the expert dimension before they
    are stacked, because the GGUF encoder rejects a stacked ``(B, K)`` importance for ``(B, E, R, K)`` weights.
    """
    model = _quantized_gguf_linears(Dtype.gguf_q4_k, [(10, 256)] * 3, with_importance=True)
    generator = torch.Generator().manual_seed(2)
    for linear in model:
        linear.weight.data = torch.randn((2, 4, 256), generator=generator).to(torch_device)
    expected_blocks = [NativeModelInfoBuilder.to_gguf_blocks(linear) for linear in model]

    with patch.object(
        quark.torch.kernel, "non_scaled_real_quantize", wraps=quark.torch.kernel.non_scaled_real_quantize
    ) as encoder:
        blocks = NativeModelInfoBuilder.batch_to_gguf_blocks(list(model))

    assert encoder.call_count == 1
    assert len(blocks) == len(expected_blocks)
    for module_blocks, expected in zip(blocks, expected_blocks, strict=True):
        assert torch.equal(module_blocks, expected)


@skip_if_no_gpu
@pytest.mark.parametrize("chunked", [False, True])
@pytest.mark.parametrize("dtype", GGUF_DTYPES, ids=lambda dtype: dtype.value)
def test_gguf_weight_on_the_cpu_is_encoded_on_the_gpu_with_unchanged_blocks(dtype: Dtype, chunked: bool) -> None:
    """
    Verify that a GGUF weight on the CPU is encoded on the GPU, one chunk at a time on the chunked path, and that the
    blocks come back on the CPU and are byte-identical to those of encoding on the CPU.

    :param Dtype dtype: GGUF format of the weight.
    :param bool chunked: Whether the weight is larger than ``GGUF_ENCODING_ELEMENTS_PER_CALL`` elements.
    """
    generator = torch.Generator().manual_seed(4)
    weight = torch.randn((8, 512), generator=generator)
    real_quantizer = realquantizer.get_real_quantizer(
        qspec=GgufSpec(dtype=dtype).to_quantization_spec(),
        quantizer=None,
        reorder=False,
        real_quantized=True,
        float_dtype=weight.dtype,
        device=weight.device,
    )
    real_quantizer.importance = torch.rand(512, generator=generator) + 0.1
    budget = 3 * 512 if chunked else weight.numel()
    with (
        patch.object(realquantizer, "GGUF_ENCODING_ELEMENTS_PER_CALL", budget),
        patch.dict("os.environ", {"QUARK_GGUF_DISABLE_GPU_ENCODING": "1"}),
    ):
        cpu_blocks = real_quantizer.to_real_quantize_params(weight)

    with (
        patch.object(realquantizer, "GGUF_ENCODING_ELEMENTS_PER_CALL", budget),
        patch.object(
            quark.torch.kernel, "non_scaled_real_quantize", wraps=quark.torch.kernel.non_scaled_real_quantize
        ) as encoder,
    ):
        gpu_blocks = real_quantizer.to_real_quantize_params(weight)

    assert encoder.call_count == (3 if chunked else 1)  # ceil(8 / 3) chunks of 3 rows, or one call.
    for call in encoder.call_args_list:
        assert call.args[0].device.type == "cuda"
        assert call.args[0].numel() <= budget
        assert call.args[5].device.type == "cuda"
    assert gpu_blocks.device.type == "cpu"
    assert torch.equal(gpu_blocks, cpu_blocks)


@pytest.mark.parametrize("with_importance", [False, True])
def test_compressed_export_of_gguf_weights_holds_the_gguf_blocks_on_every_export(with_importance: bool) -> None:
    """Build the model info with ``compressed=True`` twice: both must hold the GGUF blocks and leave the weight alone.

    Encoding the weights first sets the ``is_dynamic`` field of their quantization spec, which must not send them
    through the scaled real quantization of the compressed export (a GGUF fake quantizer has no scale).

    :param bool with_importance: Whether the weights are encoded with their own importance vector.
    """
    model = _quantized_gguf_linears(Dtype.gguf_q4_k, [(16, 256), (8, 256)], with_importance)
    model = ModelQuantizer.freeze(model)
    float_weights = [linear.weight.detach().clone() for linear in model]
    expected_blocks = [NativeModelInfoBuilder.to_gguf_blocks(linear).cpu() for linear in model]

    for _ in range(2):
        parameters: dict[str, torch.Tensor] = {}
        NativeModelInfoBuilder(model, JsonExporterConfig()).build_model_info(parameters, compressed=True)
        for index, (float_weight, blocks) in enumerate(zip(float_weights, expected_blocks, strict=True)):
            assert torch.equal(model[index].weight.detach(), float_weight)
            assert torch.equal(parameters[f"{index}.weight"], blocks)


class ModuleWithDirectParameter(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.log_decay = nn.Parameter(torch.arange(4, dtype=torch.float32))
        self.projection = nn.Linear(4, 4, bias=False)


class LeafWithDirectParameter(nn.Linear):
    def __init__(self) -> None:
        super().__init__(4, 4, bias=True)
        self.extra = nn.Parameter(torch.ones(2))
        self.extra_alias = self.extra
        self.register_parameter("unused", None)


@pytest.mark.parametrize("module_class", [ModuleWithDirectParameter, LeafWithDirectParameter])
def test_native_builder_saves_direct_parameters(module_class: type[nn.Module]) -> None:
    """Preserve direct parameters on leaf and container modules, including aliased parameter names.

    :param type[nn.Module] module_class: Module with direct parameters outside weight and bias.
    """
    with torch.device(torch_device):
        model = nn.Sequential(module_class())
    parameters: dict[str, torch.Tensor] = {}
    information = NativeModelInfoBuilder(model, JsonExporterConfig()).build_model_info(parameters)
    expected_names = set(model.state_dict())
    assert set(parameters) == expected_names
    for parameter_name, parameter in model.named_parameters(remove_duplicate=False):
        assert torch.equal(parameters[parameter_name], parameter)
        assert not parameters[parameter_name].requires_grad
    if isinstance(model[0], LeafWithDirectParameter):
        assert information["structure"]["0"]["extra"] == "0.extra"
        assert information["structure"]["0"]["extra_alias"] == "0.extra_alias"
        assert "unused" not in information["structure"]["0"]
    else:
        assert information["structure"]["0"]["log_decay"] == "0.log_decay"
        assert information["structure"]["0"]["projection"]["weight"] == "0.projection.weight"


@pytest.mark.parametrize("parameter_name", ["name", "weight_quant", "input_quant", "output_quant", "bias_quant"])
def test_direct_parameter_metadata_collisions_are_rejected(parameter_name: str) -> None:
    """Reject parameter names that would silently overwrite JSON structure metadata.

    :param str parameter_name: A name reserved by the export schema.
    """
    with torch.device(torch_device):
        module = nn.Module()
        module.register_parameter(parameter_name, nn.Parameter(torch.ones(1)))
    with pytest.raises(ValueError, match="conflicts with a reserved export metadata field"):
        NativeModelInfoBuilder(nn.Sequential(module), JsonExporterConfig()).build_model_info({})


@pytest.mark.skipif(not is_safetensors_available(), reason="safetensors is not installed.")
@pytest.mark.parametrize("module_class", [ModuleWithDirectParameter, LeafWithDirectParameter])
def test_direct_parameters_survive_json_and_safetensors_export(tmp_path: Path, module_class: type[nn.Module]) -> None:
    """Serialize direct parameters with valid JSON references and preserve ordinary weights and biases.

    :param pathlib.Path tmp_path: Temporary export directory.
    :param type[nn.Module] module_class: Module with direct parameters outside weight and bias.
    """
    with torch.device(torch_device):
        model = nn.Sequential(module_class())
    save_params(model, model_type="direct", export_dir=tmp_path, compressed=False)
    exported_parameters = load_file(str(tmp_path / "direct.safetensors"))
    with (tmp_path / "direct.json").open() as json_file:
        information = json.load(json_file)
    assert set(exported_parameters) == set(model.state_dict())
    for parameter_name, parameter in model.named_parameters(remove_duplicate=False):
        assert torch.equal(exported_parameters[parameter_name], parameter.detach().cpu())
    direct_name = "extra" if isinstance(model[0], LeafWithDirectParameter) else "log_decay"
    assert information["structure"]["0"][direct_name] == f"0.{direct_name}"


@pytest.mark.skipif(
    not is_transformers_available() or not is_gguf_available_and_minimum_version(),
    reason="GGUF export requires transformers and gguf.",
)
def test_llama_writer_handles_exported_direct_parameters(tmp_path: Path) -> None:
    """The Llama writer must retain its existing handling of rotary tensors when newly collected parameters appear.

    :param pathlib.Path tmp_path: Temporary export directory.
    """
    configuration = LlamaConfig(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        architectures=["LlamaForCausalLM"],
    )
    with torch.device(torch_device):
        model = LlamaForCausalLM(configuration).eval()
        rotary_embedding = nn.Module()
        rotary_embedding.inv_freq = nn.Parameter(torch.arange(4, dtype=torch.float32), requires_grad=False)
    model.model.layers[0].self_attn.rotary_emb = rotary_embedding
    parameters: dict[str, torch.Tensor] = {}
    NativeModelInfoBuilder(model, JsonExporterConfig()).build_model_info(parameters)
    assert "model.layers.0.self_attn.rotary_emb.inv_freq" in parameters
    with patch.object(LlamaModelWriter, "set_vocab"):
        export_gguf(model, tmp_path, model_type="llama", tokenizer_path=tmp_path)
    tensor_names = {tensor.name for tensor in GGUFReader(tmp_path / "llama.gguf").tensors}
    assert "token_embd.weight" in tensor_names
    assert "blk.0.attn_q.weight" in tensor_names
    assert "output.weight" in tensor_names
    assert not any("inv_freq" in tensor_name for tensor_name in tensor_names)
