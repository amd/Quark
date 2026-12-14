#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""GGUF file export of models quantized to the GGUF block formats: tensor types and blocks."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import torch

from quark.common.utils.import_utils import is_gguf_available_and_minimum_version
from quark.common.utils.testing_utils import TEST_WITH_SLOW, torch_device
from quark.torch import ModelQuantizer, export_gguf
from quark.torch.algorithm.imatrix import ImatrixApplyConfig, ImatrixConfig
from quark.torch.export.gguf_export.utils import permute
from quark.torch.export.json_export.builder.native_model_info_builder import NativeModelInfoBuilder
from quark.torch.kernel.hw_emulation.gguf_formats import get_gguf_format
from quark.torch.quantization import GgufSpec, QConfig, QLayerConfig, Uint4PerGroupSpec
from quark.torch.quantization.config.type import Dtype
from quark.torch.quantization.constants import GGUF_DTYPES, MODEL_LEVEL_GGUF_DTYPES
from quark.torch.quantization.inverse_quantizer import InverseWeightQuantizer

if is_gguf_available_and_minimum_version():
    import gguf
    from gguf.quants import dequantize

    from quark.torch.export.gguf_export.gguf_model_writer import GGUF_DTYPE_TO_GGML_TYPE, LlamaModelWriter, ModelWriter

pytestmark = pytest.mark.skipif(not is_gguf_available_and_minimum_version(), reason="gguf is not installed")
transformers = pytest.importorskip("transformers")

NUM_ATTENTION_HEADS = 4
NUM_KEY_VALUE_HEADS = 2
LINEAR_SUFFIXES = {
    "self_attn.q_proj": "attn_q",
    "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_output",
    "mlp.gate_proj": "ffn_gate",
    "mlp.up_proj": "ffn_up",
    "mlp.down_proj": "ffn_down",
}
# Every fake quantization re-encodes the weight, which is slow with the IQ2 encoders: the decode check runs on layer 0
# only, on the q projection (permuted) and the ffn_down projection (not permuted).
DECODED_LAYER_INDEX = 0
DECODED_GGUF_ROLES = {"attn_q", "ffn_down"}
# The export path does not depend on the IQ2 variant, so the default run encodes gguf_iq2_s only: the slower variants
# run with QUARK_TEST_WITH_SLOW=1.
SLOW_GGUF_DTYPES = {Dtype.gguf_iq2_xs, Dtype.gguf_iq2_xxs}
# The GGUF dtypes the installed `gguf` package can write: the releases up to 0.19.0 lack the GGML type `Q2_0`.
EXPORTABLE_GGUF_DTYPES = [
    dtype
    for dtype in MODEL_LEVEL_GGUF_DTYPES
    if is_gguf_available_and_minimum_version() and dtype in GGUF_DTYPE_TO_GGML_TYPE
]


@pytest.fixture(autouse=True)
def _restore_the_random_state() -> Iterator[None]:
    """The tests seed and draw from the global random generators: restore them so that later tests are unaffected."""
    with torch.random.fork_rng():
        yield


def _float_llama(tie_word_embeddings: bool = False, intermediate_size: int = 256) -> "transformers.LlamaForCausalLM":
    """
    A small one-layer Llama, always initialized the same way, whose input features are multiples of the largest GGUF
    block size (256) unless ``intermediate_size`` is not.

    :param bool tie_word_embeddings: Whether ``lm_head`` shares its weight with the embedding.
    :param int intermediate_size: Width of the MLP, the input features of ``down_proj``. Defaults to ``256``.
    """
    torch.manual_seed(0)
    model_config = transformers.LlamaConfig(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=intermediate_size,
        num_hidden_layers=1,
        num_attention_heads=NUM_ATTENTION_HEADS,
        num_key_value_heads=NUM_KEY_VALUE_HEADS,
        architectures=["LlamaForCausalLM"],
        tie_word_embeddings=tie_word_embeddings,
    )
    return transformers.LlamaForCausalLM(model_config).eval()


def _quantized_llama(
    dtype: Dtype,
    tmp_path: Path,
    embedding_dtype: Dtype | None = None,
    tie_word_embeddings: bool = False,
    use_imatrix: bool = True,
    intermediate_size: int = 256,
) -> "transformers.LlamaForCausalLM":
    """
    The Llama of :py:func:`_float_llama` with its linears quantized to ``dtype``, by default with the importance matrix
    that ``[imatrix, imatrix_apply]`` collects on random tokens. ``lm_head`` stays in floating point, and so does the
    embedding unless ``embedding_dtype`` is given.
    """
    model = _float_llama(tie_word_embeddings=tie_word_embeddings, intermediate_size=intermediate_size)
    model_config = model.config
    imatrix_path = str(tmp_path / "imatrix.safetensors")
    # A plain config rather than the `llama` template: the template's `exclude` list is shared with the configs it
    # builds, which other tests may extend.
    layer_quant_config = {}
    if embedding_dtype is not None:
        layer_quant_config["*embed_tokens"] = QLayerConfig(
            weight=GgufSpec(dtype=embedding_dtype).to_quantization_spec()
        )
    quantization_config = QConfig(
        global_quant_config=QLayerConfig(weight=GgufSpec(dtype=dtype).to_quantization_spec()),
        layer_quant_config=layer_quant_config,
        exclude=["lm_head"],
    )
    if use_imatrix:
        quantization_config.algo_config = [
            ImatrixConfig(model_decoder_layers="model.layers", output_path=imatrix_path),
            ImatrixApplyConfig(imatrix_path=imatrix_path, require_all=True),
        ]
    calibration_data = [torch.randint(0, model_config.vocab_size, (2, 32)) for _ in range(2)]
    return ModelQuantizer(quantization_config).quantize_model(model, calibration_data)


def _export(
    model: "transformers.LlamaForCausalLM", output_dir: Path
) -> tuple["gguf.GGUFReader", dict[torch.nn.Module, torch.Tensor]]:
    """
    Export ``model`` to GGUF and read the file back, together with the GGUF blocks that the export encoded for each
    quantized module. The vocabulary is irrelevant here and is not written.
    """
    encoded_blocks_by_module: dict[torch.nn.Module, torch.Tensor] = {}
    original_to_gguf_blocks = NativeModelInfoBuilder.to_gguf_blocks

    def record_to_gguf_blocks(quant_module: torch.nn.Module, *arguments: Any) -> torch.Tensor:
        encoded_blocks = original_to_gguf_blocks(quant_module, *arguments)
        encoded_blocks_by_module[quant_module] = encoded_blocks
        return encoded_blocks

    # Weights of the same format and shape are encoded together, in one call: record each module's share of it.
    original_batch_to_gguf_blocks = NativeModelInfoBuilder.batch_to_gguf_blocks

    def record_batch_to_gguf_blocks(quant_modules: list[torch.nn.Module], *arguments: Any) -> list[torch.Tensor]:
        encoded_blocks_of_modules = original_batch_to_gguf_blocks(quant_modules, *arguments)
        for quant_module, encoded_blocks in zip(quant_modules, encoded_blocks_of_modules, strict=True):
            encoded_blocks_by_module[quant_module] = encoded_blocks
        return encoded_blocks_of_modules

    # `test_gguf_export_api.py` replaces `LlamaModelWriter.get_tensors` by a mock when it is imported: read the
    # exported tensors whichever test module was imported first.
    with (
        patch.object(LlamaModelWriter, "set_vocab", lambda self: None),
        patch.object(LlamaModelWriter, "get_tensors", ModelWriter.get_tensors),
        patch.object(NativeModelInfoBuilder, "to_gguf_blocks", record_to_gguf_blocks),
        patch.object(NativeModelInfoBuilder, "batch_to_gguf_blocks", record_batch_to_gguf_blocks),
    ):
        export_gguf(model, output_dir=output_dir, model_type="llama", tokenizer_path=output_dir)
    return gguf.GGUFReader(str(output_dir / "llama.gguf")), encoded_blocks_by_module


@pytest.mark.parametrize("dtype", [Dtype.gguf_q2_0, Dtype.gguf_q2_0_imatrix])
def test_missing_q2_0_type_fails_before_encoding(dtype: Dtype, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject an unsupported GGUF block type before building or encoding the export."""
    model = _quantized_llama(dtype, tmp_path)
    monkeypatch.delitem(GGUF_DTYPE_TO_GGML_TYPE, dtype, raising=False)
    with (
        patch.object(NativeModelInfoBuilder, "build_model_info") as build_model_info,
        pytest.raises(ValueError, match=rf"{dtype.value} requires gguf-py from llama.cpp a946eb541a6d"),
    ):
        export_gguf(model, output_dir=tmp_path, model_type="llama", tokenizer_path=tmp_path)
    build_model_info.assert_not_called()


LINEAR_DTYPE_PARAMS = [
    pytest.param(
        dtype,
        id=dtype.value,
        marks=pytest.mark.skipif(
            dtype in SLOW_GGUF_DTYPES and not TEST_WITH_SLOW, reason="Slow test; set QUARK_TEST_WITH_SLOW=1 to enable."
        ),
    )
    for dtype in EXPORTABLE_GGUF_DTYPES
]


@pytest.mark.parametrize("dtype", LINEAR_DTYPE_PARAMS)
def test_linears_are_written_as_the_blocks_of_the_model(dtype: Dtype, tmp_path: Path) -> None:
    """
    Verify that every quantized linear is written with its GGUF type and exactly the blocks that
    ``NativeModelInfoBuilder.to_gguf_blocks`` encodes for it during the export (q/k rows permuted for llama.cpp's rope
    layout). Verify that the blocks of the q and ffn_down projections of layer 0 decode, with ``gguf``'s own decoder, to
    the fake-quantized weight the model evaluates with: q covers the permuted path and ffn_down the unpermuted one, and
    the k permutation, with its own head count, is covered by the byte comparison. The decode check covers only this
    subset because each fake quantization re-encodes the weight, which is slow with the IQ2 encoders.

    :param Dtype dtype: GGUF format of the linears.
    """
    model = _quantized_llama(dtype, tmp_path)
    reader, encoded_blocks_by_module = _export(model, tmp_path)
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    # `gguf_q2_0_imatrix` is another encoder of the `Q2_0` blocks.
    expected_type = gguf.GGMLQuantizationType[dtype.value.removeprefix("gguf_").removesuffix("_imatrix").upper()]

    for layer_index in range(model.config.num_hidden_layers):
        for module_suffix, gguf_role in LINEAR_SUFFIXES.items():
            module = model.get_submodule(f"model.layers.{layer_index}.{module_suffix}")
            tensor = tensors[f"blk.{layer_index}.{gguf_role}.weight"]
            assert tensor.tensor_type == expected_type

            expected_blocks = encoded_blocks_by_module[module].cpu()
            if gguf_role == "attn_q":
                expected_blocks = permute(expected_blocks, NUM_ATTENTION_HEADS, NUM_ATTENTION_HEADS)
            if gguf_role == "attn_k":
                expected_blocks = permute(expected_blocks, NUM_ATTENTION_HEADS, NUM_KEY_VALUE_HEADS)
            written_blocks = torch.from_numpy(tensor.data.copy()).reshape(expected_blocks.shape)
            assert torch.equal(written_blocks, expected_blocks), tensor.name

            if layer_index != DECODED_LAYER_INDEX or gguf_role not in DECODED_GGUF_ROLES:
                continue
            fake_quantized = module._weight_quantizer(module.weight).detach().cpu()
            if gguf_role == "attn_q":
                fake_quantized = permute(fake_quantized, NUM_ATTENTION_HEADS, NUM_ATTENTION_HEADS)
            decoded = torch.from_numpy(dequantize(tensor.data, expected_type)).reshape(fake_quantized.shape)
            torch.testing.assert_close(decoded, fake_quantized, rtol=0, atol=0)

    # The embedding and lm_head are not quantized.
    assert tensors["token_embd.weight"].tensor_type in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16)
    assert tensors["output.weight"].tensor_type in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16)


# The formats llama.cpp also quantizes without an importance matrix, its default (e.g. `llama-quantize ... Q4_K_M`).
UNWEIGHTED_DTYPE_PARAMS = [
    pytest.param(dtype, id=dtype.value)
    for dtype in EXPORTABLE_GGUF_DTYPES
    if not get_gguf_format(dtype.value.removeprefix("gguf_")).requires_importance
]
# A width that is a multiple of the 32-wide blocks but not of the 256-wide ones (K-quants, IQ4_XS, IQ2).
NARROW_BLOCK_INTERMEDIATE_SIZE = 288


@pytest.mark.parametrize("dtype", UNWEIGHTED_DTYPE_PARAMS)
def test_linears_without_imatrix_are_written_as_unweighted_blocks(dtype: Dtype, tmp_path: Path) -> None:
    """
    Verify the export without an importance matrix: every quantized linear is written with its GGUF type and one
    unweighted encode of its float weight (q/k rows permuted for llama.cpp's rope layout), and the ``ffn_down`` blocks
    decode, with ``gguf``'s own decoder, to the fake-quantized weight the model evaluates with. The formats with 32-wide
    blocks get an MLP width that is not a multiple of 256, so that ``ffn_down`` rows hold a number of blocks no 256-wide
    format could encode.

    :param Dtype dtype: GGUF format of the linears.
    """
    block_size = dtype.to_block_size()
    intermediate_size = NARROW_BLOCK_INTERMEDIATE_SIZE if block_size == 32 else 256
    assert intermediate_size % block_size == 0
    model = _quantized_llama(dtype, tmp_path, use_imatrix=False, intermediate_size=intermediate_size)
    reader, _ = _export(model, tmp_path)
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    expected_type = GGUF_DTYPE_TO_GGML_TYPE[dtype]
    gguf_format = get_gguf_format(dtype.value.removeprefix("gguf_"))

    for module_suffix, gguf_role in LINEAR_SUFFIXES.items():
        module = model.get_submodule(f"model.layers.0.{module_suffix}")
        assert module._weight_quantizer.observer.importance is None
        tensor = tensors[f"blk.0.{gguf_role}.weight"]
        assert tensor.tensor_type == expected_type

        float_weight = module.weight.detach().cpu()
        expected_blocks = gguf_format.quantize(float_weight).reshape(float_weight.shape[0], -1)
        if gguf_role == "attn_q":
            expected_blocks = permute(expected_blocks, NUM_ATTENTION_HEADS, NUM_ATTENTION_HEADS)
        if gguf_role == "attn_k":
            expected_blocks = permute(expected_blocks, NUM_ATTENTION_HEADS, NUM_KEY_VALUE_HEADS)
        written_blocks = torch.from_numpy(tensor.data.copy()).reshape(expected_blocks.shape)
        assert torch.equal(written_blocks, expected_blocks), tensor.name

    down_projection = model.get_submodule("model.layers.0.mlp.down_proj")
    assert down_projection.in_features == intermediate_size
    fake_quantized = down_projection._weight_quantizer(down_projection.weight).detach().cpu()
    tensor = tensors["blk.0.ffn_down.weight"]
    decoded = torch.from_numpy(dequantize(tensor.data, expected_type)).reshape(fake_quantized.shape)
    torch.testing.assert_close(decoded, fake_quantized, rtol=0, atol=0)


class _Third(InverseWeightQuantizer):
    """A pre-quantized source storing three times the weight."""

    def dequantize(self, quantized_weight: torch.Tensor) -> torch.Tensor:
        return quantized_weight / 3


def test_pre_quantized_weight_is_dequantized_before_encoding() -> None:
    """
    Verify that the weight of a pre-quantized layer is dequantized before it is encoded, as its forward does, rather
    than encoding the stored (pre-quantized) values.
    """
    model = torch.nn.Sequential(torch.nn.Linear(256, 16, bias=False))
    config = QConfig(global_quant_config=QLayerConfig(weight=GgufSpec(dtype=Dtype.gguf_iq2_s).to_quantization_spec()))
    model = ModelQuantizer(config).quantize_model(model)
    float_weight = model[0].weight.detach().clone()
    model[0].weight.data = float_weight * 3
    model[0]._weight_quantizer_inv = _Third()

    gguf_format = get_gguf_format("iq2_s")
    expected = gguf_format.quantize(model[0]._weight_quantizer_inv.dequantize(model[0].weight.detach()))
    assert torch.equal(NativeModelInfoBuilder.to_gguf_blocks(model[0]), expected.reshape(16, -1))


def test_gguf_blocks_are_stored_on_cpu_when_the_module_is_on_the_accelerator() -> None:
    """
    Verify that the GGUF blocks of a layer stored in the parameter dict are on CPU while the layer's weight is on the
    accelerator, holding the same values as the blocks encoded on that device, so that encoded layers do not accumulate
    on the accelerator until the export is written.
    """
    model = torch.nn.Sequential(torch.nn.Linear(256, 16, bias=False)).to(torch_device)
    config = QConfig(global_quant_config=QLayerConfig(weight=GgufSpec(dtype=Dtype.gguf_iq2_s).to_quantization_spec()))
    model = ModelQuantizer(config).quantize_model(model)
    module = model[0]
    encoded_blocks = NativeModelInfoBuilder.to_gguf_blocks(module)
    assert encoded_blocks.device == module.weight.device

    param_dict: dict[str, torch.Tensor] = {}
    NativeModelInfoBuilder._module_to_dict(module, "linear", param_dict)

    cpu_blocks = encoded_blocks.cpu()
    assert param_dict["linear.weight"].device == cpu_blocks.device
    assert torch.equal(param_dict["linear.weight"], cpu_blocks)


def test_every_gguf_dtype_maps_to_the_ggml_type_of_the_same_format() -> None:
    """
    Verify that the writer maps every GGUF dtype to the GGML type of the same format, so that a dtype added to
    `GGUF_DTYPES` cannot be exported without its GGML type.
    """
    assert sorted(GGUF_DTYPE_TO_GGML_TYPE, key=GGUF_DTYPES.index) == EXPORTABLE_GGUF_DTYPES
    assert set(GGUF_DTYPES) - set(GGUF_DTYPE_TO_GGML_TYPE) <= {Dtype.gguf_q2_0, Dtype.gguf_q2_0_imatrix}
    for dtype, ggml_type in GGUF_DTYPE_TO_GGML_TYPE.items():
        # `gguf_q2_0_imatrix` is another encoder of the `Q2_0` blocks.
        assert dtype.value.removesuffix("_imatrix") == f"gguf_{ggml_type.name.lower()}"


# Non-idempotent formats, so that encoding an already quantized weight would show.
@pytest.mark.parametrize("embedding_dtype", [Dtype.gguf_q5_k, Dtype.gguf_iq4_xs])
def test_embedding_is_written_as_one_encode_of_its_float_weight(embedding_dtype: Dtype, tmp_path: Path) -> None:
    """
    Verify that a GGUF embedding is written as ``token_embd.weight`` of its GGML type, holding one unweighted encode of
    its floating-point weight, like llama.cpp's ``token_embd``, rather than an encode of an already quantized weight.

    :param Dtype embedding_dtype: GGUF format of the embedding.
    """
    model = _quantized_llama(Dtype.gguf_iq2_s, tmp_path, embedding_dtype=embedding_dtype)
    reader, _ = _export(model, tmp_path)
    tensor = {tensor.name: tensor for tensor in reader.tensors}["token_embd.weight"]
    assert tensor.tensor_type == GGUF_DTYPE_TO_GGML_TYPE[embedding_dtype]
    float_weight = _float_llama().model.embed_tokens.weight.detach()
    expected = get_gguf_format(embedding_dtype.value.removeprefix("gguf_")).quantize(float_weight)
    assert torch.equal(torch.from_numpy(tensor.data.copy()).reshape(expected.shape), expected)


@pytest.mark.parametrize("tie_word_embeddings", [True, False], ids=["tied", "untied"])
def test_output_weight_is_written_only_for_untied_embeddings(tie_word_embeddings: bool, tmp_path: Path) -> None:
    """
    Verify that ``output.weight`` is written only when the embeddings are untied: a tied model has no ``lm_head.weight``
    and its file holds ``token_embd.weight`` alone, which llama.cpp also uses as the output.

    :param bool tie_word_embeddings: Whether the model ties ``lm_head`` to the embedding.
    """
    model = _quantized_llama(Dtype.gguf_iq2_s, tmp_path, tie_word_embeddings=tie_word_embeddings)
    reader, _ = _export(model, tmp_path)
    tensor_names = {tensor.name for tensor in reader.tensors}
    assert "token_embd.weight" in tensor_names
    if tie_word_embeddings:
        assert "output.weight" not in tensor_names
    else:
        assert "output.weight" in tensor_names


def test_tied_output_quantized_alone_keeps_its_output_weight(tmp_path: Path) -> None:
    """
    Verify that an output projection tied to a float embedding and quantized alone (uint4 per group, written as Q4_1)
    keeps its own ``output.weight``, with its scale and zero point, instead of being dropped: llama.cpp would otherwise
    compute the output from the float ``token_embd.weight``, and its logits would differ from the quantized model's.
    """
    model = _float_llama(tie_word_embeddings=True)
    lm_head_spec = Uint4PerGroupSpec(ch_axis=1, is_dynamic=False, group_size=32).to_quantization_spec()
    quantization_config = QConfig(
        global_quant_config=QLayerConfig(), layer_quant_config={"lm_head": QLayerConfig(weight=lm_head_spec)}
    )
    calibration_data = [torch.randint(0, model.config.vocab_size, (2, 32))]
    model = ModelQuantizer(quantization_config).quantize_model(model, calibration_data)

    reader, _ = _export(model, tmp_path)
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    assert tensors["token_embd.weight"].tensor_type in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16)
    assert tensors["output.weight"].tensor_type == gguf.GGMLQuantizationType.Q4_1

    hidden_states = torch.randn(4, model.config.hidden_size)
    with torch.no_grad():
        logits = model.lm_head(hidden_states)
    decoded_output = torch.from_numpy(dequantize(tensors["output.weight"].data, gguf.GGMLQuantizationType.Q4_1))
    decoded_output = decoded_output.reshape(model.lm_head.weight.shape)
    torch.testing.assert_close(logits, hidden_states @ decoded_output.T, rtol=1e-3, atol=1e-3)


def test_tied_float_output_with_a_quantized_embedding_keeps_its_output_weight(tmp_path: Path) -> None:
    """
    Verify that an output projection tied to an embedding that is quantized to a GGUF format, but is not quantized
    itself, keeps its own floating-point ``output.weight``: the quantized ``token_embd.weight`` is not what the
    quantized model computes the logits with.
    """
    model = _float_llama(tie_word_embeddings=True)
    embedding_spec = GgufSpec(dtype=Dtype.gguf_q5_k).to_quantization_spec()
    quantization_config = QConfig(
        global_quant_config=QLayerConfig(), layer_quant_config={"*embed_tokens": QLayerConfig(weight=embedding_spec)}
    )
    model = ModelQuantizer(quantization_config).quantize_model(model, [torch.randint(0, 256, (2, 32))])

    reader, _ = _export(model, tmp_path)
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    assert tensors["token_embd.weight"].tensor_type == gguf.GGMLQuantizationType.Q5_K
    assert tensors["output.weight"].tensor_type in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16)

    hidden_states = torch.randn(4, model.config.hidden_size)
    with torch.no_grad():
        logits = model.lm_head(hidden_states)
    output_weight = torch.from_numpy(tensors["output.weight"].data.copy()).reshape(model.lm_head.weight.shape)
    torch.testing.assert_close(logits, hidden_states @ output_weight.T, rtol=1e-5, atol=1e-5)


# Non-idempotent formats, so that encoding an already quantized weight would show.
@pytest.mark.parametrize("dtype", [Dtype.gguf_iq2_s, Dtype.gguf_q5_k])
def test_tied_output_computes_with_the_exported_token_embedding(dtype: Dtype, tmp_path: Path) -> None:
    """
    Verify end to end that a GGUF ``lm_head`` tied to the embedding computes with the weight the GGUF file holds: the
    file stores the shared weight once, as ``token_embd.weight`` (one unweighted encode of the float weight, like
    llama.cpp's), and ``lm_head`` takes no imatrix entry, so ``require_all`` does not ask for one (the collector records
    the decoder layers only). An imatrix that has an entry for it is covered by ``test_gguf_model_quantization.py``.

    :param Dtype dtype: GGUF format of every linear, the embedding and the tied ``lm_head``.
    """
    model = _float_llama(tie_word_embeddings=True)
    float_weight = model.model.embed_tokens.weight.detach().clone()
    imatrix_path = str(tmp_path / "imatrix.safetensors")
    gguf_config = QLayerConfig(weight=GgufSpec(dtype=dtype).to_quantization_spec())
    quantization_config = QConfig(
        global_quant_config=gguf_config,
        layer_quant_config={"*embed_tokens": gguf_config},
        algo_config=[
            ImatrixConfig(model_decoder_layers="model.layers", output_path=imatrix_path),
            ImatrixApplyConfig(imatrix_path=imatrix_path, require_all=True),
        ],
    )
    calibration_data = [torch.randint(0, model.config.vocab_size, (2, 32)) for _ in range(2)]
    model = ModelQuantizer(quantization_config).quantize_model(model, calibration_data)
    assert model.lm_head.weight is model.model.embed_tokens.weight
    assert model.lm_head._weight_quantizer.observer.importance is None

    reader, _ = _export(model, tmp_path)
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    assert "output.weight" not in tensors
    gguf_format = get_gguf_format(dtype.value.removeprefix("gguf_"))
    expected_blocks = gguf_format.quantize(float_weight)
    exported_blocks = torch.from_numpy(tensors["token_embd.weight"].data.copy()).reshape(expected_blocks.shape)
    assert torch.equal(exported_blocks, expected_blocks)

    token_embedding = gguf_format.dequantize(exported_blocks).reshape(float_weight.shape)
    hidden_states = torch.randn(4, float_weight.shape[1], device=model.lm_head.weight.device)
    with torch.no_grad():
        logits = model.lm_head(hidden_states)
    torch.testing.assert_close(logits, hidden_states @ token_embedding.to(hidden_states.device).T, rtol=0, atol=0)
