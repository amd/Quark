#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import copy
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from quark.common.utils.import_utils import is_accelerate_available
from quark.common.utils.testing_utils import capture_quark_logs, torch_device
from quark.torch import ModelQuantizer, load_params, save_params
from quark.torch.quantization import GgufSpec, Int8PerTensorSpec, QConfig, QLayerConfig, Uint4PerChannelSpec
from quark.torch.quantization.config.type import Dtype
from quark.torch.quantization.constants import MODEL_LEVEL_GGUF_DTYPES
from quark.torch.quantization.nn.modules.quantize_embed import (
    QuantEmbedding,
    QuantEmbeddingBag,
    _resolve_quantize_in_forward,
)

if is_accelerate_available():
    from accelerate.hooks import AlignDevicesHook, add_hook_to_module

WEIGHT_SPEC = Uint4PerChannelSpec(ch_axis=0, is_dynamic=False).to_quantization_spec()
OUTPUT_SPEC = Int8PerTensorSpec(symmetric=True, is_dynamic=True).to_quantization_spec()


@pytest.fixture(params=[False, True], ids=["embedding", "embedding_bag"])
def embedding_pair(request):
    """Provide both embedding variants with non-grid-aligned weights and duplicate lookup indices."""
    with torch.device(torch_device):
        if request.param:
            embedding = nn.EmbeddingBag(8, 16, mode="sum", padding_idx=-1, include_last_offset=True)
            quantized_class = QuantEmbeddingBag
        else:
            embedding = nn.Embedding(8, 16, padding_idx=-1)
            quantized_class = QuantEmbedding
        embedding.weight = nn.Parameter((torch.arange(128, dtype=torch.float32).reshape(8, 16) - 64) / 13)
        indices = torch.tensor([[0, 0, 3], [1, 2, 7]])
    return embedding, quantized_class, indices


@pytest.mark.parametrize("quantize_embeddings_in_forward", [False, True], ids=["default", "enabled"])
def test_model_quantizer_selects_embedding_behaviour_from_the_configuration(
    embedding_pair, quantize_embeddings_in_forward: bool
) -> None:
    """The default keeps the legacy behaviour (weight baked at replacement, no quantizer call in ``forward``); the
    ``QConfig`` switch selects the forward behaviour for an integer dtype.

    :param bool quantize_embeddings_in_forward: Value of ``QConfig.quantize_embeddings_in_forward``.
    """
    embedding, quantized_class, indices = embedding_pair
    original_weight = embedding.weight
    original_values = embedding.weight.detach().clone()
    configuration = QConfig(
        global_quant_config=QLayerConfig(),
        layer_type_quant_config={type(embedding): QLayerConfig(weight=WEIGHT_SPEC)},
        quantize_embeddings_in_forward=quantize_embeddings_in_forward,
    )
    quantized_model = ModelQuantizer(configuration).quantize_model(nn.ModuleDict({"embedding": embedding}), [])
    quantized_embedding = quantized_model["embedding"]

    assert isinstance(quantized_embedding, quantized_class)
    assert quantized_embedding.quantize_in_forward == quantize_embeddings_in_forward
    expected_weight = quantized_embedding.get_quant_weight(original_values).detach().clone()
    assert not torch.equal(expected_weight, original_values)
    with patch.object(
        quantized_embedding.weight_quantizer, "forward", wraps=quantized_embedding.weight_quantizer.forward
    ) as weight_quantizer:
        quantized_embedding(indices)
    if quantize_embeddings_in_forward:
        assert quantized_embedding.weight is original_weight
        assert torch.equal(quantized_embedding.weight, original_values)
        weight_quantizer.assert_called_once()
    else:
        torch.testing.assert_close(quantized_embedding.weight, expected_weight, rtol=0, atol=0)
        weight_quantizer.assert_not_called()


def test_legacy_embedding_keeps_input_and_bias_quantizers(embedding_pair) -> None:
    """The legacy behaviour must not drop the input and bias quantizers configured for the layer."""
    embedding, quantized_class, _ = embedding_pair
    configuration = QLayerConfig(input_tensors=OUTPUT_SPEC, bias=OUTPUT_SPEC, weight=WEIGHT_SPEC)
    quantized_embedding = quantized_class.from_float(embedding, configuration)
    assert not quantized_embedding.quantize_in_forward
    assert quantized_embedding.input_quantizer is not None
    assert quantized_embedding.bias_quantizer is not None


@pytest.mark.parametrize("dtype", MODEL_LEVEL_GGUF_DTYPES)
def test_gguf_weight_always_selects_the_forward_behaviour(dtype: Dtype) -> None:
    """A GGUF encoder is not idempotent, so a GGUF weight must never be baked at replacement, whatever the switch.

    :param Dtype dtype: GGUF dtype of the weight.
    """
    weight_spec = GgufSpec(dtype=dtype).to_quantization_spec()
    assert _resolve_quantize_in_forward(QLayerConfig(weight=weight_spec), quantize_in_forward=False)
    assert _resolve_quantize_in_forward(QLayerConfig(weight=[WEIGHT_SPEC, weight_spec]), quantize_in_forward=False)


def test_non_gguf_weight_selects_the_forward_behaviour_only_when_enabled() -> None:
    assert not _resolve_quantize_in_forward(QLayerConfig(weight=WEIGHT_SPEC), quantize_in_forward=False)
    assert not _resolve_quantize_in_forward(QLayerConfig(weight=[WEIGHT_SPEC]), quantize_in_forward=False)
    assert not _resolve_quantize_in_forward(QLayerConfig(), quantize_in_forward=False)
    assert _resolve_quantize_in_forward(QLayerConfig(weight=WEIGHT_SPEC), quantize_in_forward=True)
    assert _resolve_quantize_in_forward(QLayerConfig(), quantize_in_forward=True)


def test_from_float_keeps_the_floating_point_weight_of_a_gguf_embedding(embedding_pair) -> None:
    """With a GGUF weight spec ``from_float`` must keep the original weight, without enabling the switch."""
    embedding, quantized_class, _ = embedding_pair
    original_values = embedding.weight.detach().clone()
    gguf_spec = GgufSpec(dtype=Dtype.gguf_iq2_s).to_quantization_spec()
    quantized_embedding = quantized_class.from_float(embedding, QLayerConfig(weight=gguf_spec))
    assert quantized_embedding.quantize_in_forward
    assert quantized_embedding.weight is embedding.weight
    assert torch.equal(quantized_embedding.weight, original_values)


@pytest.mark.parametrize("max_norm", [None, 1.0], ids=["no_max_norm", "max_norm"])
@pytest.mark.parametrize("dtype", [Dtype.gguf_q4_k, Dtype.gguf_q8_0])
@pytest.mark.parametrize("bag", [False, True], ids=["embedding", "embedding_bag"])
def test_gguf_forward_quantizes_only_the_looked_up_rows(bag: bool, dtype: Dtype, max_norm: float | None) -> None:
    """GGUF blocks are row-local, so ``forward`` must encode only the looked-up rows and still return exactly the
    rows of the quantized table, padding index and ``max_norm`` included.

    :param bool bag: Whether to test ``QuantEmbeddingBag`` instead of ``QuantEmbedding``.
    :param Dtype dtype: GGUF dtype of the weight.
    :param float | None max_norm: ``max_norm`` of the embedding.
    """
    weight = torch.randn(64, 256, generator=torch.Generator().manual_seed(0)).to(torch_device)
    with torch.device(torch_device):
        if bag:
            embedding = nn.EmbeddingBag(64, 256, mode="sum", padding_idx=5, max_norm=max_norm, _weight=weight)
        else:
            embedding = nn.Embedding(64, 256, padding_idx=5, max_norm=max_norm, _weight=weight)
        indices = torch.tensor([[0, 5, 3], [3, 9, 63]])
    quantized_class = QuantEmbeddingBag if bag else QuantEmbedding
    quantized_embedding = quantized_class.from_float(
        embedding, QLayerConfig(weight=GgufSpec(dtype=dtype).to_quantization_spec())
    )
    quantized_table = quantized_embedding.get_quant_weight(embedding.weight.detach())

    with patch.object(
        quantized_embedding.weight_quantizer, "forward", wraps=quantized_embedding.weight_quantizer.forward
    ) as weight_quantizer:
        actual = quantized_embedding(indices)

    weight_quantizer.assert_called_once()
    expected_rows = len(set(indices.flatten().tolist())) if bag else indices.numel()
    assert weight_quantizer.call_args.args[0].shape == (expected_rows, 256)
    if bag:
        expected = F.embedding_bag(indices, quantized_table, mode="sum", padding_idx=5, max_norm=max_norm)
    else:
        expected = F.embedding(indices, quantized_table, max_norm=max_norm)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_replacement_keeps_original_parameter_until_freeze(embedding_pair) -> None:
    """Replacement must preserve the original Parameter and freeze must perform one weight quantization."""
    embedding, quantized_class, indices = embedding_pair
    original_weight = embedding.weight
    original_values = embedding.weight.detach().clone()
    model = nn.ModuleDict({"embedding": embedding})
    configuration = QConfig(
        global_quant_config=QLayerConfig(),
        layer_type_quant_config={type(embedding): QLayerConfig(weight=WEIGHT_SPEC)},
        quantize_embeddings_in_forward=True,
    )
    quantizer = ModelQuantizer(configuration)
    quantized_model = quantizer.quantize_model(model, [])
    quantized_embedding = quantized_model["embedding"]

    assert isinstance(quantized_embedding, quantized_class)
    assert quantized_embedding.weight is original_weight
    assert torch.equal(quantized_embedding.weight, original_values)
    expected_weight = quantized_embedding.get_quant_weight(original_values).detach().clone()
    assert not torch.equal(expected_weight, original_values)
    expected_output = quantized_embedding(indices).detach().clone()

    quantizer.freeze(quantized_model.eval())

    torch.testing.assert_close(quantized_embedding.weight, expected_weight, rtol=0, atol=0)
    torch.testing.assert_close(quantized_embedding(indices), expected_output, rtol=0, atol=0)


def test_forward_applies_weight_and_output_quantizers(embedding_pair) -> None:
    """Forward must use both quantizers, without overwriting the original weight."""
    embedding, quantized_class, indices = embedding_pair
    original_values = embedding.weight.detach().clone()
    quantized_embedding = quantized_class.from_float(
        embedding, QLayerConfig(weight=WEIGHT_SPEC, output_tensors=OUTPUT_SPEC), quantize_in_forward=True
    )
    with (
        patch.object(
            quantized_embedding.weight_quantizer, "forward", wraps=quantized_embedding.weight_quantizer.forward
        ) as weight_quantizer,
        patch.object(
            quantized_embedding.output_quantizer, "forward", wraps=quantized_embedding.output_quantizer.forward
        ) as output_quantizer,
    ):
        actual = quantized_embedding(indices)
    weight_quantizer.assert_called_once()
    output_quantizer.assert_called_once()
    quantized_weight = quantized_embedding.get_quant_weight(embedding.weight)
    if isinstance(embedding, nn.EmbeddingBag):
        expected = F.embedding_bag(indices, quantized_weight, mode="sum", padding_idx=embedding.padding_idx)
    else:
        expected = F.embedding(indices, quantized_weight, padding_idx=embedding.padding_idx)
    expected = quantized_embedding.get_quant_output(expected)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.equal(embedding.weight, original_values)


def test_input_and_bias_specs_are_ignored_without_mutating_configuration(embedding_pair) -> None:
    """Integer indices and absent bias must not receive quantizers or mutate a shared layer config."""
    embedding, quantized_class, indices = embedding_pair
    configuration = QLayerConfig(input_tensors=OUTPUT_SPEC, bias=OUTPUT_SPEC, weight=WEIGHT_SPEC)
    with capture_quark_logs() as captured_logs:
        quantized_embedding = quantized_class.from_float(embedding, configuration, quantize_in_forward=True)
    assert "Ignoring input and bias quantization" in captured_logs.getvalue()
    assert configuration.input_tensors is OUTPUT_SPEC
    assert configuration.bias is OUTPUT_SPEC
    assert quantized_embedding.input_quantizer is None
    assert quantized_embedding.bias_quantizer is None
    assert quantized_embedding.weight_quantizer is not None
    assert quantized_embedding(indices).dtype == embedding.weight.dtype


def test_from_float_preserves_device_attributes_and_unquantized_output(embedding_pair) -> None:
    """With no quantizers, replacing either embedding variant must preserve its lookup behavior."""
    embedding, quantized_class, indices = embedding_pair
    quantized_embedding = quantized_class.from_float(
        embedding, QLayerConfig(), device=torch.device(torch_device), quantize_in_forward=True
    )
    assert quantized_embedding.weight is embedding.weight
    assert quantized_embedding.device.type == embedding.weight.device.type
    assert quantized_embedding.padding_idx == 7
    assert quantized_embedding.norm_type == embedding.norm_type
    assert quantized_embedding.scale_grad_by_freq == embedding.scale_grad_by_freq
    assert quantized_embedding.sparse == embedding.sparse
    if isinstance(embedding, nn.EmbeddingBag):
        assert quantized_embedding.mode == embedding.mode
        assert quantized_embedding.include_last_offset == embedding.include_last_offset
    torch.testing.assert_close(quantized_embedding(indices), embedding(indices), rtol=0, atol=0)


def test_from_float_reloads_supplied_weight(embedding_pair) -> None:
    """Reload must use the supplied decoded weight, without modifying the source module."""
    embedding, quantized_class, indices = embedding_pair
    original_values = embedding.weight.detach().clone()
    embedding.weight.requires_grad_(False)
    supplied_weight = original_values + 1
    quantized_embedding = quantized_class.from_float(
        embedding, QLayerConfig(), reload=True, weight_tensor=supplied_weight, quantize_in_forward=True
    )
    assert torch.equal(quantized_embedding.weight, supplied_weight)
    assert torch.equal(embedding.weight, original_values)
    assert not quantized_embedding.weight.requires_grad
    assert quantized_embedding(indices).numel() > 0


@pytest.mark.parametrize("compressed", [False, True], ids=["qdq", "compressed"])
@pytest.mark.parametrize("quantize_embeddings_in_forward", [False, True], ids=["default", "enabled"])
def test_save_and_load_keep_the_embedding_behaviour(
    embedding_pair, tmp_path: Path, quantize_embeddings_in_forward: bool, compressed: bool
) -> None:
    """``load_params`` must rebuild an embedding with the behaviour it had when exported: the forward behaviour applies
    the output quantizer, the legacy one (and exports without the flag) does not.

    :param bool quantize_embeddings_in_forward: Value of ``QConfig.quantize_embeddings_in_forward``.
    :param bool compressed: Whether ``save_params`` exports the compressed (real quantized) model or the QDQ model.
    """
    embedding, quantized_class, indices = embedding_pair
    float_model = nn.ModuleDict({"embedding": copy.deepcopy(embedding)})
    configuration = QConfig(
        global_quant_config=QLayerConfig(),
        layer_type_quant_config={type(embedding): QLayerConfig(weight=WEIGHT_SPEC, output_tensors=OUTPUT_SPEC)},
        quantize_embeddings_in_forward=quantize_embeddings_in_forward,
    )
    quantizer = ModelQuantizer(configuration)
    quantized_model = quantizer.quantize_model(nn.ModuleDict({"embedding": embedding}), [])
    quantized_model["embedding"](indices)
    quantized_model = quantizer.freeze(quantized_model)
    expected = quantized_model["embedding"](indices)

    save_params(quantized_model, model_type="embedding", export_dir=tmp_path, compressed=compressed)
    reloaded_model = load_params(
        float_model,
        json_path=tmp_path / "embedding.json",
        safetensors_path=tmp_path / "embedding.safetensors",
        compressed=compressed,
    )

    reloaded_embedding = reloaded_model["embedding"]
    assert isinstance(reloaded_embedding, quantized_class)
    assert reloaded_embedding.quantize_in_forward == quantize_embeddings_in_forward
    torch.testing.assert_close(reloaded_embedding(indices), expected, rtol=0, atol=0)


def test_constructor_validates_padding_index(embedding_pair) -> None:
    """Forwarding constructor arguments must retain PyTorch's padding-index validation."""
    _, quantized_class, _ = embedding_pair
    with pytest.raises(AssertionError, match="[Pp]adding_idx must be within num_embeddings"):
        quantized_class(8, 16, padding_idx=8, device=torch.device(torch_device), quantize_in_forward=True)


@pytest.mark.parametrize("quantize_weight", [False, True])
def test_max_norm_renormalizes_the_lookup_weight(embedding_pair, quantize_weight: bool) -> None:
    """Renormalization affects the stored weight only when no weight quantizer is active.

    :param bool quantize_weight: Whether to fake-quantize the lookup weight.
    """
    embedding, quantized_class, indices = embedding_pair
    embedding.max_norm = 0.5
    original_values = embedding.weight.detach().clone()
    configuration = QLayerConfig(weight=WEIGHT_SPEC if quantize_weight else None)
    quantized_embedding = quantized_class.from_float(embedding, configuration, quantize_in_forward=True)
    lookup_weight = quantized_embedding.get_quant_weight(original_values).detach().clone()
    if isinstance(embedding, nn.EmbeddingBag):
        expected = F.embedding_bag(indices, lookup_weight, mode="sum", padding_idx=7, max_norm=0.5)
    else:
        expected = F.embedding(indices, lookup_weight, padding_idx=7, max_norm=0.5)
    torch.testing.assert_close(quantized_embedding(indices), expected, rtol=0, atol=0)
    assert torch.equal(embedding.weight, original_values) == quantize_weight


@pytest.mark.skipif(not is_accelerate_available(), reason="accelerate is not installed.")
@pytest.mark.parametrize("offload", [False, True])
def test_from_float_preserves_accelerate_hook(embedding_pair, offload: bool) -> None:
    """Replacing an accelerate-managed embedding must retain device alignment and offloading.

    :param bool offload: Whether accelerate offloads the source weight to the meta device.
    """
    embedding, quantized_class, indices = embedding_pair
    add_hook_to_module(embedding, AlignDevicesHook(execution_device=torch.device(torch_device), offload=offload))
    quantized_embedding = quantized_class.from_float(
        embedding, QLayerConfig(weight=WEIGHT_SPEC), quantize_in_forward=True
    )
    assert isinstance(quantized_embedding._hf_hook, AlignDevicesHook)
    assert quantized_embedding._hf_hook is not embedding._hf_hook
    assert quantized_embedding._hf_hook.execution_device == embedding._hf_hook.execution_device
    assert quantized_embedding.weight_quantizer.scale.device.type == torch.device(torch_device).type
    assert quantized_embedding(indices).numel() > 0
