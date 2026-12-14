#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""
Export of GGUF-quantized weights whose tensor rules rearrange them (Qwen3.5-like models): the rules that move whole
GGUF blocks are applied to the blocks, the rules that would cut blocks apart are applied to the floating point weight
before it is encoded. Either way the file must hold what llama.cpp gets by rearranging the float weight and encoding it.
"""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import torch

from quark.common.utils.import_utils import is_gguf_available_and_minimum_version
from quark.common.utils.testing_utils import torch_device
from quark.torch import LLMTemplate, ModelQuantizer, export_gguf
from quark.torch.export.api import GgufExporter
from quark.torch.export.config.config import JsonExporterConfig
from quark.torch.export.gguf_export.architecture_config import ArchitectureConfig
from quark.torch.export.json_export.builder.native_model_info_builder import NativeModelInfoBuilder
from quark.torch.kernel.hw_emulation.gguf_formats import get_gguf_format
from quark.torch.quantization import GgufSpec, QConfig, QLayerConfig
from quark.torch.quantization.config.type import Dtype
from quark.torch.quantization.inverse_quantizer import InverseWeightQuantizer
from quark.torch.quantization.nn.modules.quantize_fused_experts import QuantBatchedExpertLinear
from quark.torch.quantization.nn.modules.quantize_linear import QuantLinear
from quark.torch.quantization.tensor_quantize import NonScaledFakeQuantize

# The GGUF writers need `gguf` when their classes are defined (`gguf.MODEL_ARCH`), so without a usable `gguf` the
# module is skipped here, before they are imported, instead of failing collection.
if not is_gguf_available_and_minimum_version():
    pytest.skip("gguf is not installed", allow_module_level=True)

import gguf  # noqa: E402

from quark.torch.export.gguf_export import fake_quant_layout  # noqa: E402
from quark.torch.export.gguf_export.config_driven_model_writer import (  # noqa: E402
    ARCHITECTURE_CONFIGS,
    ConfigDrivenModelWriter,
    register_architecture_config,
)
from quark.torch.export.gguf_export.fake_quant_layout import (  # noqa: E402
    ColumnOrderedGgufFakeQuantize,
    align_gguf_fake_quantization,
)
from quark.torch.export.gguf_export.gguf_model_writer import (  # noqa: E402
    LlamaModelWriter,
    ModelWriter,
    QuantizedTensorModelWriter,
)

transformers = pytest.importorskip("transformers")
safetensors_torch = pytest.importorskip("safetensors.torch")

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
QWEN35_CONFIG_PATH = REPOSITORY_ROOT / "examples/torch/language_modeling/llm_ptq/gguf/architectures/qwen35.json"
REARRANGING_ARCHITECTURE = "TinyRearrangingForCausalLM"

# Sizes of the tiny models: every width is a multiple of 256, the block size of Q4_K.
VOCAB_SIZE = 64
HIDDEN_SIZE = 256
HEAD_DIMENSION = 64
NUM_KEY_HEADS = 2
VALUE_HEADS_PER_KEY_HEAD = 2

# The rules that reorder the columns of an out projection by value head (Qwen3.5 ``linear_attn.out_proj``): reshape to
# the heads, swap (key head, value head of it), reshape back. Sizes are hparams of the model configuration.
OUT_PROJECTION_RULES = [
    {
        "operation": "reshape",
        "pattern": r"^model\.layers\.(?P<bid>[0-9]+)\.self_attn\.o_proj\.weight$",
        "shape": [-1, "key_heads", "value_per_key", "head_size"],
    },
    {
        "operation": "transpose",
        "pattern": r"^model\.layers\.(?P<bid>[0-9]+)\.self_attn\.o_proj\.weight$",
        "dims": [0, 2, 1, 3],
    },
    {
        "operation": "reshape",
        "pattern": r"^model\.layers\.(?P<bid>[0-9]+)\.self_attn\.o_proj\.weight$",
        "shape": [-1, "key_heads * value_per_key * head_size"],
    },
]
HEAD_HYPERPARAMETERS = {
    "key_heads": NUM_KEY_HEADS,
    "value_per_key": VALUE_HEADS_PER_KEY_HEAD,
    "head_size": HEAD_DIMENSION,
}


@pytest.fixture(autouse=True)
def _restore_the_registered_architectures_and_the_rng() -> Iterator[None]:
    """
    Registering a configuration changes process-wide registries, and tests seed the global RNG with
    ``torch.manual_seed``: restore both so that other tests are unaffected. ``torch.manual_seed`` also seeds the
    accelerator generators, so they are forked too.
    """
    configs_before = dict(ARCHITECTURE_CONFIGS)
    writers_before = dict(ModelWriter._model_classes)
    devices = range(torch.cuda.device_count()) if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices):
        yield
    ARCHITECTURE_CONFIGS.clear()
    ARCHITECTURE_CONFIGS.update(configs_before)
    ModelWriter._model_classes.clear()
    ModelWriter._model_classes.update(writers_before)


def _description(architecture: str, rules: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "gguf_architecture": "LLAMA",
        "architectures": [architecture],
        "vocabulary": {"type": "bpe", "pre_tokenizer": "qwen35"},
        "tensor_rules": rules,
    }


def _register(architecture: str, rules: list[dict[str, Any]]) -> None:
    register_architecture_config(ArchitectureConfig.from_dict(_description(architecture, rules)))


def _rules_writer(rules: list[dict[str, Any]]) -> ConfigDrivenModelWriter:
    """A writer that only applies ``rules``, on tensors named ``w``, without any file."""
    writer = ConfigDrivenModelWriter.__new__(ConfigDrivenModelWriter)
    writer.architecture_config = ArchitectureConfig.from_dict(_description("RulesForCausalLM", rules))
    writer.hparams = dict(HEAD_HYPERPARAMETERS)
    writer._held_experts = {}
    writer.pre_encoded_rules = {}
    return writer


def _transform(writer: ConfigDrivenModelWriter, tensor: torch.Tensor, format_type: Any = None) -> torch.Tensor:
    """What the rules of ``writer`` make of the tensor ``w``, which is stored in the GGUF format ``format_type``."""
    writer._current_raw_dtype = format_type
    outputs = list(writer.transform_tensor("w", tensor))
    assert [name for name, _ in outputs] == ["w"]
    return outputs[0][1]


def _encode(format_name: str, weight: torch.Tensor) -> torch.Tensor:
    return get_gguf_format(format_name).quantize(weight)


# --- (1) rearranging GGUF blocks -----------------------------------------------------------------------------------


def test_moving_whole_rows_of_blocks_equals_encoding_the_rearranged_weight() -> None:
    """
    Verify that reshape, transpose and reshape that only move whole rows (the heads of the rows of Qwen3.5
    ``in_proj_qkv``) give, on the ``Q4_0`` blocks, the bytes of encoding the rearranged weight: every block is encoded
    on its own, so moving it is the same as moving its values.
    """
    torch.manual_seed(0)
    weight = torch.randn(8, 64, device=torch_device)
    rules = [
        {"operation": "reshape", "pattern": "w", "shape": [2, 2, 2, 64]},
        {"operation": "transpose", "pattern": "w", "dims": [1, 0, 2, 3]},
        {"operation": "reshape", "pattern": "w", "shape": [-1, 64]},
    ]
    expected = _encode("q4_0", weight.reshape(2, 2, 2, 64).transpose(0, 1).reshape(-1, 64))

    rearranged = _transform(_rules_writer(rules), _encode("q4_0", weight), gguf.GGMLQuantizationType.Q4_0)

    assert rearranged.dtype == torch.uint8
    assert torch.equal(rearranged, expected)


@pytest.mark.parametrize("head_dimension", [32, 64])
def test_moving_whole_blocks_of_columns_equals_encoding_the_rearranged_weight(head_dimension: int) -> None:
    """
    Verify that the reordering of the columns by value head, when the heads are made of whole 32-value ``Q4_0``
    blocks, gives on the blocks the bytes of encoding the rearranged weight.

    :param int head_dimension: The values of a head, one or two blocks.
    """
    torch.manual_seed(1)
    rules = [
        {"operation": "reshape", "pattern": "w", "shape": [-1, 2, 3, head_dimension]},
        {"operation": "transpose", "pattern": "w", "dims": [0, 2, 1, 3]},
        {"operation": "reshape", "pattern": "w", "shape": [-1, 6 * head_dimension]},
    ]
    weight = torch.randn(5, 6 * head_dimension, device=torch_device)
    expected = _encode("q4_0", weight.reshape(5, 2, 3, head_dimension).transpose(1, 2).reshape(5, -1))

    rearranged = _transform(_rules_writer(rules), _encode("q4_0", weight), gguf.GGMLQuantizationType.Q4_0)

    assert torch.equal(rearranged, expected)


def test_reshape_with_an_inferred_size_splits_rows_into_whole_blocks() -> None:
    """Verify that ``reshape`` to ``(-1, 128)`` of rows of 256 values, an inferred size, moves whole blocks only."""
    torch.manual_seed(2)
    weight = torch.randn(4, 256, device=torch_device)
    rules = [{"operation": "reshape", "pattern": "w", "shape": [-1, 128]}]

    rearranged = _transform(_rules_writer(rules), _encode("q4_0", weight), gguf.GGMLQuantizationType.Q4_0)

    assert torch.equal(rearranged, _encode("q4_0", weight.reshape(8, 128)))


@pytest.mark.parametrize(
    "shape, axis",
    [((4, 1, 64), 1), ((4, 1, 64), -2), ((1, 4, 64), 0), ((1, 4, 1, 64), None), ((1, 4, 64), None)],
)
def test_squeeze_of_blocks_equals_encoding_the_squeezed_weight(shape: tuple[int, ...], axis: int | None) -> None:
    """
    Verify ``squeeze`` of one axis (also a negative one) or of all the axes of size one on the blocks.

    :param tuple shape: The shape of the weight.
    :param int | None axis: The axis of the rule, ``None`` for every axis of size one.
    """
    torch.manual_seed(3)
    weight = torch.randn(*shape, device=torch_device)
    rule = {"operation": "squeeze", "pattern": "w"}
    if axis is not None:
        rule["axis"] = axis

    squeezed = _transform(_rules_writer([rule]), _encode("q4_0", weight), gguf.GGMLQuantizationType.Q4_0)

    expected = weight.squeeze() if axis is None else weight.squeeze(axis)
    assert torch.equal(squeezed, _encode("q4_0", expected))


@pytest.mark.parametrize(
    "rule, shape, message",
    [
        ({"operation": "reshape", "shape": [-1, 2, 2, 16]}, (4, 64), "cut its 32-value blocks apart"),
        ({"operation": "reshape", "shape": [8, 16]}, (4, 32), "cut its 32-value blocks apart"),
        ({"operation": "transpose", "dims": [1, 0]}, (32, 64), "move values across blocks"),
        ({"operation": "transpose", "dims": [0, 2, 1]}, (2, 32, 64), "move values across blocks"),
        ({"operation": "elementwise", "function": "neg_exp"}, (4, 64), "cannot be reshaped, transposed or changed"),
    ],
)
def test_a_rule_that_cuts_blocks_apart_is_refused(rule: dict[str, Any], shape: tuple[int, ...], message: str) -> None:
    """
    Verify that a rule that would cut GGUF blocks apart, or change the values of blocks, raises a ``ValueError`` that
    says so: such a rule has to be applied before the weight is encoded.

    :param dict rule: The rule, without its pattern.
    :param tuple shape: The shape of the float weight.
    :param str message: A part of the expected error message.
    """
    blocks = _encode("q4_0", torch.randn(*shape, device=torch_device))

    with pytest.raises(ValueError, match=message):
        _transform(_rules_writer([{"pattern": "w", **rule}]), blocks, gguf.GGMLQuantizationType.Q4_0)


def test_blocks_of_an_unknown_format_are_refused() -> None:
    """Verify that without the GGUF format of the tensor (``None``) a rule cannot be applied to ``uint8`` blocks."""
    rules = [{"operation": "reshape", "pattern": "w", "shape": [-1, 32]}]

    with pytest.raises(ValueError, match="cannot be reshaped, transposed or changed"):
        _transform(_rules_writer(rules), torch.zeros(2, 18, dtype=torch.uint8))


def test_a_rule_the_exporter_applied_before_encoding_leaves_the_blocks_alone() -> None:
    """Verify that a rule listed in ``pre_encoded_rules`` of the tensor is skipped, so it is not applied twice."""
    rules = [{"operation": "reshape", "pattern": "w", "shape": [-1, 32]}]
    blocks = _encode("q4_0", torch.randn(2, 64, device=torch_device))
    writer = _rules_writer(rules)
    writer.pre_encoded_rules = {"w": (0,)}

    assert torch.equal(_transform(writer, blocks, gguf.GGMLQuantizationType.Q4_0), blocks)


@pytest.mark.parametrize("float_part_first", [False, True], ids=["blocks_first", "floats_first"])
def test_joining_quantized_blocks_with_floats_gives_one_float32_tensor(float_part_first: bool) -> None:
    """
    Verify that a ``concat`` of a part stored as GGUF blocks and a part stored as floats (a quantized
    ``input_mix_weight_down`` stacked with the float ``block_inject_weight``) decodes the blocks and gives the float32
    join of the decoded blocks and the floats, in the order of the parts whichever arrives first, and that the tensor is then written without a
    GGUF block type (a merged tensor has a single type).
    """
    torch.manual_seed(0)
    blocks = _encode("q4_0", torch.randn(4, 64, device=torch_device)).cpu()
    decoded = torch.from_numpy(gguf.quants.dequantize(blocks.numpy(), gguf.GGMLQuantizationType.Q4_0))
    floats = torch.randn(2, 64, dtype=torch.bfloat16)
    rule = {"operation": "concat", "parts": ["a", "b"], "replacement": "joined", "axis": 0}
    writer = _rules_writer([rule])
    parts = {"a": (blocks, gguf.GGMLQuantizationType.Q4_0), "b": (floats, None)}
    order = ["b", "a"] if float_part_first else ["a", "b"]

    outputs = []
    for name in order:
        tensor, format_type = parts[name]
        writer._current_raw_dtype = format_type
        outputs.extend(writer.transform_tensor(name, tensor))

    assert [name for name, _ in outputs] == ["joined"]
    joined = outputs[0][1]
    expected = [decoded, floats.to(torch.float32)]
    assert joined.dtype == torch.float32
    assert torch.equal(joined, torch.cat(expected, dim=0))
    assert writer._current_raw_dtype is None


def test_joining_blocks_of_different_formats_decodes_them_even_if_their_rows_are_equally_long() -> None:
    """
    Verify that a ``concat`` of Q4_0 and IQ4_NL blocks (both 18 bytes per 32 values, so ``torch.cat`` accepts them)
    gives the float32 join of the decoded parts instead of blocks that are read in the format of the last part.
    """
    torch.manual_seed(0)
    formats = (gguf.GGMLQuantizationType.Q4_0, gguf.GGMLQuantizationType.IQ4_NL)
    blocks = [_encode(name, torch.randn(2, 64, device=torch_device)).cpu() for name in ("q4_0", "iq4_nl")]
    assert blocks[0].shape == blocks[1].shape
    rule = {"operation": "concat", "parts": ["a", "b"], "replacement": "joined", "axis": 0}
    writer = _rules_writer([rule])
    outputs = []
    for name, part, format_type in zip(("a", "b"), blocks, formats, strict=True):
        writer._current_raw_dtype = format_type
        outputs.extend(writer.transform_tensor(name, part))

    decoded = [
        torch.from_numpy(gguf.quants.dequantize(part.numpy(), format_type))
        for part, format_type in zip(blocks, formats, strict=True)
    ]
    assert outputs[0][1].dtype == torch.float32
    assert torch.equal(outputs[0][1], torch.cat(decoded, dim=0))
    assert writer._current_raw_dtype is None


def test_joining_only_quantized_blocks_keeps_their_format() -> None:
    """Verify that a join of parts that are all GGUF blocks stays blocks of that format and is not decoded."""
    torch.manual_seed(0)
    blocks = [_encode("q4_0", torch.randn(2, 64, device=torch_device)).cpu() for _ in range(2)]
    rule = {"operation": "concat", "parts": ["a", "b"], "replacement": "joined", "axis": 0}
    writer = _rules_writer([rule])
    outputs = []
    for name, part in zip(("a", "b"), blocks, strict=True):
        writer._current_raw_dtype = gguf.GGMLQuantizationType.Q4_0
        outputs.extend(writer.transform_tensor(name, part))

    assert outputs[0][1].dtype == torch.uint8
    assert torch.equal(outputs[0][1], torch.cat(blocks, dim=0))
    assert writer._current_raw_dtype == gguf.GGMLQuantizationType.Q4_0


def test_the_shape_of_a_quantized_tensor_is_given_in_elements_not_bytes(tmp_path: Path) -> None:
    """
    Verify that ``tensor_shape`` of a tensor stored as GGUF blocks gives the row length in elements (IQ4_NL: 160
    elements are 5 blocks of 18 bytes, i.e. 90 bytes in the file), and the stored shape of a float tensor.
    """
    block_size, type_size = gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType.IQ4_NL]
    elements = 160
    row_bytes = elements // block_size * type_size
    assert row_bytes == 90
    checkpoint_path = tmp_path / "model.safetensors"
    safetensors_torch.save_file(
        {
            "ple.ngram_embedding.weight": torch.zeros(4, row_bytes, dtype=torch.uint8),
            "ple.float_embedding.weight": torch.zeros(4, elements),
        },
        str(checkpoint_path),
    )
    writer = ConfigDrivenModelWriter.__new__(ConfigDrivenModelWriter)
    writer.safetensor_path = checkpoint_path
    writer._model_json = {
        "structure": {
            "ngram": {"weight": "ple.ngram_embedding.weight", "weight_quant": {"dtype": Dtype.gguf_iq4_nl.value}},
        }
    }

    assert writer._tensor_shape("ngram_embedding.weight") == [4, elements]
    assert writer._tensor_shape("float_embedding.weight") == [4, elements]


# --- (2) planning the rules that have to be applied before encoding ------------------------------------------------


def _planner(architecture: str = REARRANGING_ARCHITECTURE) -> ConfigDrivenModelWriter:
    planner = ConfigDrivenModelWriter.for_model_config({"architectures": [architecture], **HEAD_HYPERPARAMETERS})
    assert planner is not None
    return planner


def _tiled_columns(num_key_heads: int = NUM_KEY_HEADS) -> list[int]:
    """For each column after the out projection rules, the column of the original weight (explicit loops)."""
    columns = []
    for value_head in range(VALUE_HEADS_PER_KEY_HEAD):
        for key_head in range(num_key_heads):
            original_head = key_head * VALUE_HEADS_PER_KEY_HEAD + value_head
            columns.extend(original_head * HEAD_DIMENSION + channel for channel in range(HEAD_DIMENSION))
    return columns


def test_a_planner_exists_only_for_an_architecture_of_a_configuration() -> None:
    """Verify that ``for_model_config`` gives ``None`` without architectures, for an unknown one and for a writer in code."""
    _register(REARRANGING_ARCHITECTURE, OUT_PROJECTION_RULES)

    assert ConfigDrivenModelWriter.for_model_config({}) is None
    assert ConfigDrivenModelWriter.for_model_config({"architectures": ["UnknownForCausalLM"]}) is None
    assert ConfigDrivenModelWriter.for_model_config({"architectures": ["LlamaForCausalLM"]}) is None
    planner = ConfigDrivenModelWriter.for_model_config(
        {"architectures": [REARRANGING_ARCHITECTURE], "text_config": {"key_heads": 3}}
    )
    assert planner is not None
    assert planner.hparams["key_heads"] == 3


@pytest.mark.parametrize(
    "name, block_size, expected",
    [
        ("model.layers.0.self_attn.o_proj.weight", 256, (0, 1, 2)),
        ("model.language_model.layers.3.self_attn.o_proj.weight", 256, (0, 1, 2)),
        ("model.layers.0.self_attn.o_proj.weight", 64, ()),
        ("model.layers.0.self_attn.o_proj.weight", 32, ()),
        ("model.layers.0.self_attn.q_proj.weight", 256, ()),
    ],
)
def test_rules_that_cut_blocks_apart_are_planned_before_encoding(
    name: str, block_size: int, expected: tuple[int, ...]
) -> None:
    """
    Verify that the heads of 64 values cut the 256-value blocks (the rules go before encoding) and not the blocks of 32
    or 64 values (the blocks are rearranged after encoding), that ``language_model.`` is ignored in the name and that a
    weight without rules has none.

    :param str name: The name of the weight.
    :param int block_size: The values of a block of its GGUF format.
    :param tuple expected: The indices of the rules to apply before encoding.
    """
    _register(REARRANGING_ARCHITECTURE, OUT_PROJECTION_RULES)

    assert _planner().pre_encoding_rules(name, (HIDDEN_SIZE, 4 * HEAD_DIMENSION), block_size) == expected


def test_rules_after_a_rename_split_or_join_are_not_planned() -> None:
    """
    Verify that only the rules that match the weight before any rule renames, splits or joins it are considered: the
    rules after such a rule work on other tensors, which the export transforms after encoding.
    """
    cutting = {"operation": "reshape", "shape": [-1, 16]}
    rules = [
        {"operation": "rename", "pattern": "renamed", "replacement": "other"},
        {"operation": "reshape", "pattern": "renamed", "shape": [-1, 16]},
        {"operation": "concat", "parts": ["joined", "joined_too"], "replacement": "both"},
        {"pattern": "joined", **cutting},
        {"operation": "split", "pattern": "divided", "sizes": [1, 1], "outputs": ["a", "b"], "axis": 0},
        {"pattern": "divided", **cutting},
        {"pattern": "plain", **cutting},
    ]
    _register("TinyStoppingForCausalLM", rules)
    planner = _planner("TinyStoppingForCausalLM")

    for name in ("renamed", "joined", "divided"):
        assert planner.pre_encoding_rules(name, (4, 64), 32) == ()
    assert planner.pre_encoding_rules("plain", (4, 64), 32) == (6,)


def test_pre_encoding_rules_give_the_rearranged_weight_and_the_order_of_its_columns() -> None:
    """
    Verify that applying the planned rules to the float weight gives the weight with its columns reordered by value
    head, and the original column of each column, with which the importance vector of the weight follows.
    """
    _register(REARRANGING_ARCHITECTURE, OUT_PROJECTION_RULES)
    torch.manual_seed(4)
    weight = torch.randn(5, 4 * HEAD_DIMENSION)

    rearranged, columns = _planner().apply_pre_encoding_rules(
        "model.layers.0.self_attn.o_proj.weight", weight, (0, 1, 2)
    )

    assert columns.tolist() == _tiled_columns()
    assert torch.equal(rearranged, weight[:, _tiled_columns()])
    assert rearranged.is_contiguous()
    # The order is independent storage: a view of the table of positions of the whole weight would be `rows` times
    # larger and stay alive as long as the order is kept (4 MiB instead of 4 KiB for a [1024, 512] weight).
    assert columns.untyped_storage().nbytes() == columns.numel() * columns.element_size()


def test_the_order_of_the_columns_does_not_keep_the_table_of_positions_alive() -> None:
    """Verify that the order that a large weight gives is as large as its columns, not as the weight."""
    _register(REARRANGING_ARCHITECTURE, OUT_PROJECTION_RULES)
    weight = torch.zeros(64, 4 * HEAD_DIMENSION)

    _, columns = _planner().apply_pre_encoding_rules("model.layers.0.self_attn.o_proj.weight", weight, (0, 1, 2))

    assert columns.untyped_storage().nbytes() == weight.shape[-1] * columns.element_size()


def test_pre_encoding_rules_that_do_not_keep_the_weight_in_place_are_refused() -> None:
    """Verify that rules that change the shape of the weight, or move values across its rows, raise a ``ValueError``."""
    rules = [
        {"operation": "reshape", "pattern": "reshaped", "shape": [-1, 128]},
        {"operation": "transpose", "pattern": "transposed", "dims": [1, 0]},
    ]
    _register("TinyRefusedForCausalLM", rules)
    planner = _planner("TinyRefusedForCausalLM")

    with pytest.raises(ValueError, match="change the shape"):
        planner.apply_pre_encoding_rules("reshaped", torch.zeros(4, 256), (0,))
    with pytest.raises(ValueError, match="across rows"):
        planner.apply_pre_encoding_rules("transposed", torch.zeros(8, 8), (1,))


# --- (3) the exporter applies them -----------------------------------------------------------------------------------


def _llama(
    architecture: str | None, num_hidden_layers: int = 1, num_attention_heads: int = 4
) -> "transformers.LlamaForCausalLM":
    torch.manual_seed(0)
    model_config = transformers.LlamaConfig(
        vocab_size=VOCAB_SIZE,
        hidden_size=HIDDEN_SIZE,
        intermediate_size=256,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=2,
        head_dim=HEAD_DIMENSION,
        architectures=None if architecture is None else [architecture],
    )
    return transformers.LlamaForCausalLM(model_config).eval()


def _quantize(model: torch.nn.Module, dtype: Dtype) -> torch.nn.Module:
    """Quantize every linear but ``lm_head`` to a GGUF block format."""
    quantization_config = QConfig(
        global_quant_config=QLayerConfig(weight=GgufSpec(dtype=dtype).to_quantization_spec()), exclude=["lm_head"]
    )
    calibration_data = [torch.randint(0, VOCAB_SIZE, (2, 16))]
    return ModelQuantizer(quantization_config).quantize_model(model.to(torch_device), calibration_data)


def _exporter(model: torch.nn.Module, output_dir: Path) -> GgufExporter:
    return GgufExporter(model, output_dir, "llama", output_dir)


def _export(model: torch.nn.Module, output_dir: Path, model_type: str, **options: Any) -> "gguf.GGUFReader":
    """Export ``model`` to GGUF without a vocabulary, which is irrelevant here, and read the file back."""
    with (
        patch.object(LlamaModelWriter, "set_vocab", lambda self: None),
        patch.object(ConfigDrivenModelWriter, "set_vocab", lambda self: None),
        patch.object(LlamaModelWriter, "get_tensors", ModelWriter.get_tensors),
    ):
        export_gguf(model, output_dir=output_dir, model_type=model_type, tokenizer_path=output_dir, **options)
    return gguf.GGUFReader(str(output_dir / f"{model_type}.gguf"))


def _rearrange(model: torch.nn.Module) -> tuple[dict[str, tuple[int, ...]], dict[Any, torch.Tensor], Any]:
    """Rearrange all the modules of a model with the hook of the exporter, as one encoding call would."""
    applied, prepare = _exporter(model, Path(".").resolve())._pre_encoding_hook()
    logical_weights, restore = prepare(list(model.modules()))
    return applied, logical_weights, restore


def test_the_exporter_rearranges_the_weights_that_cut_blocks_and_restores_them() -> None:
    """
    Verify that ``GgufExporter._pre_encoding_hook`` reorders the columns of the ``Q4_K`` weight whose rules cut
    its blocks, together with the importance vector of its quantizer, leaves the weights that have no rule alone, never
    touches a stored weight (it returns the rearranged weights instead), and that the function it returns puts back
    the importance vector.
    """
    _register(REARRANGING_ARCHITECTURE, OUT_PROJECTION_RULES)
    model = _quantize(_llama(REARRANGING_ARCHITECTURE), Dtype.gguf_q4_k)
    # A key of the Hugging Face configuration, which the rules of the configuration use for their sizes.
    model.config.key_heads, model.config.value_per_key, model.config.head_size = 2, 2, HEAD_DIMENSION
    output_projection = model.model.layers[0].self_attn.o_proj
    query_projection = model.model.layers[0].self_attn.q_proj
    original_weight = output_projection.weight.data.clone()
    original_query = query_projection.weight.data.clone()
    importance = torch.arange(1.0, 1.0 + 4 * HEAD_DIMENSION, device=torch_device)
    output_projection._weight_quantizer.observer.importance = importance

    applied, logical_weights, restore = _rearrange(model)

    assert applied == {"model.layers.0.self_attn.o_proj.weight": (0, 1, 2)}
    assert list(logical_weights) == [output_projection]
    assert torch.equal(logical_weights[output_projection], original_weight[:, _tiled_columns()])
    assert torch.equal(output_projection._weight_quantizer.observer.importance, importance[_tiled_columns()])
    assert torch.equal(output_projection.weight.data, original_weight)
    assert torch.equal(query_projection.weight.data, original_query)
    restore()
    assert torch.equal(output_projection.weight.data, original_weight)
    assert torch.equal(output_projection._weight_quantizer.observer.importance, importance)


def test_the_exporter_restores_the_importance_vectors_when_preparing_fails_halfway() -> None:
    """
    Verify that if rearranging a later module of a call fails, ``prepare`` puts back the importance vectors it already
    sliced for the earlier modules and re-raises, so the model is not left half rearranged (the caller never gets the
    restore function of a call that raised).
    """
    _register(REARRANGING_ARCHITECTURE, OUT_PROJECTION_RULES)
    model = _quantize(_llama(REARRANGING_ARCHITECTURE, num_hidden_layers=2), Dtype.gguf_q4_k)
    model.config.key_heads, model.config.value_per_key, model.config.head_size = 2, 2, HEAD_DIMENSION
    output_projections = [layer.self_attn.o_proj for layer in model.model.layers]
    importance = torch.arange(1.0, 1.0 + 4 * HEAD_DIMENSION, device=torch_device)
    for output_projection in output_projections:
        output_projection._weight_quantizer.observer.importance = importance
    original_weights = [output_projection.weight.data.clone() for output_projection in output_projections]
    apply_rules = ConfigDrivenModelWriter.apply_pre_encoding_rules
    calls: list[str] = []

    def fail_on_the_second_module(*arguments: Any, **keyword_arguments: Any) -> Any:
        calls.append("called")
        if len(calls) == 2:
            raise RuntimeError("rearranging failed")
        return apply_rules(*arguments, **keyword_arguments)

    with (
        patch.object(ConfigDrivenModelWriter, "apply_pre_encoding_rules", fail_on_the_second_module),
        pytest.raises(RuntimeError, match="rearranging failed"),
    ):
        _rearrange(model)

    assert len(calls) == 2
    for output_projection, original_weight in zip(output_projections, original_weights, strict=True):
        assert torch.equal(output_projection._weight_quantizer.observer.importance, importance)
        assert torch.equal(output_projection.weight.data, original_weight)


class _BlockScaled(InverseWeightQuantizer):
    """A pre-quantized source with one scale per 64 input channels, like the block scales of FP8 checkpoints."""

    def __init__(self, scale: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("scale", scale)

    def dequantize(self, quantized_weight: torch.Tensor) -> torch.Tensor:
        return quantized_weight * self.scale.repeat_interleave(HEAD_DIMENSION, dim=-1)


class _Halves(InverseWeightQuantizer):
    """A pre-quantized source storing one column per two input channels, like packed INT4: the stored weight is half
    as wide as ``in_features``."""

    def dequantize(self, quantized_weight: torch.Tensor) -> torch.Tensor:
        return quantized_weight.repeat_interleave(2, dim=-1)


@pytest.mark.parametrize("source", ["block-scaled", "packed"])
def test_rules_that_cut_blocks_apply_to_the_dequantized_weight_of_a_pre_quantized_layer(source: str) -> None:
    """
    Verify that for a pre-quantized layer (block-scaled values, or values packed two per column) whose rules cut the
    GGUF blocks, the encoded blocks are those of the rearranged dequantized weight (the rules are written for the
    logical weight, and the stored form would no longer line up with the scales or the packing), and that neither the
    stored weight nor the inverse quantizer is changed by the export of the blocks.
    """
    _register(REARRANGING_ARCHITECTURE, OUT_PROJECTION_RULES)
    model = _quantize(_llama(REARRANGING_ARCHITECTURE), Dtype.gguf_q4_k)
    model.config.key_heads, model.config.value_per_key, model.config.head_size = 2, 2, HEAD_DIMENSION
    output_projection = model.model.layers[0].self_attn.o_proj
    assert isinstance(output_projection, QuantLinear)
    generator = torch.Generator().manual_seed(0)
    if source == "block-scaled":
        stored = torch.randn(HIDDEN_SIZE, HIDDEN_SIZE, generator=generator)
        inverse_quantizer: InverseWeightQuantizer = _BlockScaled(
            torch.rand(HIDDEN_SIZE, HIDDEN_SIZE // HEAD_DIMENSION, generator=generator) + 0.5
        )
    else:
        stored = torch.randn(HIDDEN_SIZE, HIDDEN_SIZE // 2, generator=generator)
        inverse_quantizer = _Halves()
    output_projection.weight = torch.nn.Parameter(stored.to(torch_device), requires_grad=False)
    output_projection._weight_quantizer_inv = inverse_quantizer.to(torch_device)
    logical_weight = output_projection.get_dequantized_weight().detach().clone()
    assert logical_weight.shape == (HIDDEN_SIZE, HIDDEN_SIZE)
    state_before = {name: tensor.clone() for name, tensor in output_projection.state_dict().items()}
    _, prepare = _exporter(model, Path(".").resolve())._pre_encoding_hook()

    blocks = NativeModelInfoBuilder(model, JsonExporterConfig(), prepare_weights=prepare)._encode_gguf_weights()

    expected = _encode("q4_k", logical_weight[:, _tiled_columns()])
    assert torch.equal(blocks[output_projection], expected.cpu())
    # The blocks of the untouched weight differ, so the rules did apply.
    assert not torch.equal(blocks[output_projection], _encode("q4_k", logical_weight).cpu())
    state_after = output_projection.state_dict()
    assert state_after.keys() == state_before.keys()
    for name, tensor in state_before.items():
        assert torch.equal(state_after[name], tensor)
    assert torch.equal(output_projection.weight.data, stored.to(torch_device))


def test_the_encoder_restores_the_weights_after_each_call_not_at_the_end() -> None:
    """
    Verify that ``NativeModelInfoBuilder`` calls the ``prepare_weights`` function for the modules of each encoding call
    and the function it returns right after that call (so the changed copies of the weights do not pile up for the
    whole model), that the encoded blocks are those of the weights it returns, and that the stored weights are intact.
    """
    model = _quantize(_llama(None), Dtype.gguf_q4_0)
    linears = [
        module for module in model.modules() if hasattr(module, "_weight_quantizer") and module.weight.dim() == 2
    ]
    originals = {module: module.weight.data.clone() for module in linears}
    expected = NativeModelInfoBuilder(model, JsonExporterConfig())._encode_gguf_weights()
    events: list[str] = []

    def prepare(modules: list[torch.nn.Module]) -> Any:
        events.append("prepare")

        def restore() -> None:
            events.append("restore")

        return {module: module.weight.detach().flip(-1) for module in modules if module in originals}, restore

    blocks = NativeModelInfoBuilder(model, JsonExporterConfig(), prepare_weights=prepare)._encode_gguf_weights()

    assert events and events == ["prepare", "restore"] * (len(events) // 2)
    assert all(torch.equal(module.weight.data, originals[module]) for module in linears)
    assert any(not torch.equal(blocks[module], expected[module]) for module in linears)


def test_the_exporter_plans_nothing_without_a_configured_architecture() -> None:
    """
    Verify that a model without a configuration, a model of an architecture that has a writer in code (its
    architecture taken from its class when the configuration lacks it) and a model without GGUF weights get no rules.
    """
    for model in (torch.nn.Linear(4, 4), _llama(None), _llama("LlamaForCausalLM")):
        applied, logical_weights, restore = _rearrange(model)
        restore()
        assert applied == {}
        assert logical_weights == {}
    _register(REARRANGING_ARCHITECTURE, OUT_PROJECTION_RULES)
    applied, logical_weights, restore = _rearrange(_llama(REARRANGING_ARCHITECTURE))
    restore()
    assert applied == {}
    assert logical_weights == {}


@pytest.mark.parametrize(
    "dtype, format_name", [(Dtype.gguf_q4_0, "q4_0"), (Dtype.gguf_q4_k, "q4_k")], ids=["blocks-moved", "encoded-after"]
)
def test_export_writes_what_encoding_the_rearranged_float_weight_gives(
    tmp_path: Path, dtype: Dtype, format_name: str
) -> None:
    """
    Verify end to end that the out projection of a model, rearranged by its architecture configuration, is written as
    the encoding of the rearranged float weight: for ``Q4_0`` the heads are whole blocks and the encoded blocks are
    moved, for ``Q4_K`` they cut the blocks and the float weight is rearranged before encoding.

    :param Dtype dtype: The GGUF block format of the linears.
    :param str format_name: Its name for the encoder.
    """
    # The smallest configuration that a Llama-shaped model needs besides its tensor rules: its vocabulary is not written
    # (see `_export`), and the rotary dimension is not a key of the Hugging Face configuration.
    description = {
        "gguf_architecture": "LLAMA",
        "architectures": [REARRANGING_ARCHITECTURE],
        "vocabulary": {"type": "bpe", "pre_tokenizer": "qwen35"},
        "hyperparameters": [
            {"key": "vocab_size", "type": "uint32", "from": ["vocab_size"]},
            {"key": "rope.dimension_count", "type": "uint32", "expression": "hidden_size // num_attention_heads"},
        ],
        "skipped_tensor_suffixes": [".attention.masked_bias", ".attention.bias", ".rotary_emb.inv_freq"],
        "tensor_rules": OUT_PROJECTION_RULES,
    }
    config_path = tmp_path / "rearranging.json"
    config_path.write_text(json.dumps(description))
    model = _llama(REARRANGING_ARCHITECTURE)
    model.config.key_heads, model.config.value_per_key, model.config.head_size = 2, 2, HEAD_DIMENSION
    original_weight = model.model.layers[0].self_attn.o_proj.weight.detach().clone().to(torch_device)
    model = _quantize(model, dtype)

    reader = _export(model, tmp_path / "out", "llama", architecture_config=config_path)

    tensors = {tensor.name: tensor for tensor in reader.tensors}
    written = np.asarray(tensors["blk.0.attn_output.weight"].data)
    expected = _encode(format_name, original_weight[:, _tiled_columns()]).cpu().numpy()
    assert np.array_equal(written, expected)
    # The weights of the model are the float weights again after the export.
    assert torch.equal(model.model.layers[0].self_attn.o_proj.weight.data, original_weight)


def test_the_tensor_names_of_an_architecture_include_those_without_a_hugging_face_name() -> None:
    """Verify that ``_gguf_tensor_names`` lists the per-block and the global tensors of the architecture of the writer."""

    class TinyWriter(QuantizedTensorModelWriter):
        model_arch = gguf.MODEL_ARCH.LLAMA

        def set_vocab(self) -> None:
            pass

    writer = TinyWriter.__new__(TinyWriter)
    writer.block_count = 2

    names = writer._gguf_tensor_names()

    assert {"blk.0.attn_q", "blk.1.ffn_down", "output_norm", "token_embd"} <= names
    assert "blk.2.attn_q" not in names


# --- (4) splitting fused experts of a non-scaled quantizer ------------------------------------------------------------


@pytest.mark.parametrize("split_subprojections", [False, True])
def test_fused_experts_of_a_gguf_quantizer_are_split_without_a_scale(split_subprojections: bool) -> None:
    """
    Verify that ``to_quant_linears`` of fused experts with a GGUF block format, whose quantizer has no ``scale`` or zero
    point to slice, gives one linear per expert (or per sub projection) with the right weights and no scale.

    :param bool split_subprojections: Whether the gate and up projections are split into their own linears.
    """
    experts, out_features, in_features, sub_projections = 2, 4, 64, 2
    spec = GgufSpec(dtype=Dtype.gguf_q4_0).to_quantization_spec()
    fused = QuantBatchedExpertLinear(
        experts,
        out_features,
        in_features,
        torch_device,
        QLayerConfig(weight=spec),
        dtype=torch.float32,
        num_sub_projections=sub_projections,
        bias=True,
    )
    fused.weight.data.copy_(torch.randn(experts, out_features, in_features))
    fused.bias.data.copy_(torch.randn(experts, out_features))
    assert not hasattr(fused._weight_quantizer, "scale")

    children = fused.to_quant_linears(split_subprojections=split_subprojections, child_names=["gate_proj", "up_proj"])

    pieces = sub_projections if split_subprojections else 1
    piece_size = out_features // pieces
    assert len(children) == experts * pieces
    for expert in range(experts):
        for piece in range(pieces):
            child = children[expert * pieces + piece]
            rows = slice(piece * piece_size, (piece + 1) * piece_size)
            assert not hasattr(child._weight_quantizer, "scale")
            assert torch.equal(child.weight.data, fused.weight.data[expert][rows])
            assert torch.equal(child.bias.data, fused.bias.data[expert][rows])


# --- (6) Qwen3.5 end to end ------------------------------------------------------------------------------------------

QWEN35_NUM_KEY_HEADS = 2
QWEN35_NUM_VALUE_HEADS = 4
QWEN35_HEAD_DIMENSION = 64


def _requires_qwen35() -> None:
    """Skip when the installed packages cannot build or write a Qwen3.5 model."""
    if not hasattr(transformers, "Qwen3_5ForCausalLM"):
        pytest.skip("the installed transformers has no Qwen3_5ForCausalLM")
    if not hasattr(gguf.MODEL_TENSOR, "SSM_BETA_ALPHA_CAT"):
        pytest.skip("the installed gguf has no SSM_BETA_ALPHA_CAT, the merged tensor of Qwen3.5")


def _qwen35_text_model(mtp_num_hidden_layers: int = 0) -> "transformers.Qwen3_5ForCausalLM":
    """
    A random Qwen3.5 with a linear attention layer and a full attention layer, and more value heads than key heads.
    ``mtp_num_hidden_layers`` is what its configuration says of the MTP layer, which ``transformers`` never loads.
    """
    torch.manual_seed(0)
    text_config = transformers.Qwen3_5TextConfig(
        vocab_size=VOCAB_SIZE,
        hidden_size=HIDDEN_SIZE,
        intermediate_size=256,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=HEAD_DIMENSION,
        linear_num_key_heads=QWEN35_NUM_KEY_HEADS,
        linear_num_value_heads=QWEN35_NUM_VALUE_HEADS,
        linear_key_head_dim=QWEN35_HEAD_DIMENSION,
        linear_value_head_dim=QWEN35_HEAD_DIMENSION,
        linear_conv_kernel_dim=4,
        tie_word_embeddings=False,
        mtp_num_hidden_layers=mtp_num_hidden_layers,
    )
    return transformers.Qwen3_5ForCausalLM(text_config).eval()


def _llamacpp_reordered(weight: torch.Tensor, dimension: int, head_dimension: int) -> torch.Tensor:
    """
    Reorder the value heads of ``weight`` along ``dimension`` from grouped by key head to tiled, like
    ``_reorder_v_heads`` of llama.cpp's ``conversion/qwen.py``: head ``h`` of the tiled order is head
    ``(h % key heads) * value heads per key head + h // key heads`` of the grouped order.
    """
    value_heads_per_key_head = QWEN35_NUM_VALUE_HEADS // QWEN35_NUM_KEY_HEADS
    source_indices = []
    for tiled_head in range(QWEN35_NUM_VALUE_HEADS):
        grouped_head = (
            tiled_head % QWEN35_NUM_KEY_HEADS
        ) * value_heads_per_key_head + tiled_head // QWEN35_NUM_KEY_HEADS
        source_indices.extend(grouped_head * head_dimension + channel for channel in range(head_dimension))
    return weight.index_select(dimension, torch.tensor(source_indices, device=weight.device))


def _reference_tensors(floats: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The float tensors that llama.cpp quantizes, by GGUF name, after its conversion of the Hugging Face weights."""
    expected: dict[str, torch.Tensor] = {}
    # The token embedding is not here: the template does not quantize ``*embed_tokens``, which stays float unless the
    # user configures it.
    prefix = "model.layers"
    key_dimension = QWEN35_NUM_KEY_HEADS * QWEN35_HEAD_DIMENSION
    linear = f"{prefix}.0.linear_attn"
    qkv = floats[f"{linear}.in_proj_qkv.weight"]
    # Only the value rows of the fused query / key / value projection are reordered.
    reordered_qkv = torch.cat(
        [qkv[: 2 * key_dimension], _llamacpp_reordered(qkv[2 * key_dimension :], 0, QWEN35_HEAD_DIMENSION)]
    )
    reordered_z = _llamacpp_reordered(floats[f"{linear}.in_proj_z.weight"], 0, QWEN35_HEAD_DIMENSION)
    expected["blk.0.attn_qkv_gate.weight"] = torch.cat([reordered_qkv, reordered_z])
    beta = _llamacpp_reordered(floats[f"{linear}.in_proj_b.weight"], 0, 1)
    alpha = _llamacpp_reordered(floats[f"{linear}.in_proj_a.weight"], 0, 1)
    expected["blk.0.ssm_beta_alpha.weight"] = torch.cat([beta, alpha])
    expected["blk.0.ssm_out.weight"] = _llamacpp_reordered(
        floats[f"{linear}.out_proj.weight"], 1, QWEN35_HEAD_DIMENSION
    )
    for layer in range(2):
        for hugging_face_name, gguf_name in (("gate", "ffn_gate"), ("up", "ffn_up"), ("down", "ffn_down")):
            expected[f"blk.{layer}.{gguf_name}.weight"] = floats[
                f"{prefix}.{layer}.mlp.{hugging_face_name}_proj.weight"
            ]
    for hugging_face_name, gguf_name in (("q", "attn_q"), ("k", "attn_k"), ("v", "attn_v"), ("o", "attn_output")):
        expected[f"blk.1.{gguf_name}.weight"] = floats[f"{prefix}.1.self_attn.{hugging_face_name}_proj.weight"]
    return expected


@pytest.mark.parametrize(
    "scheme, format_name",
    [("gguf_q4_k", "q4_k"), ("gguf_q4_0", "q4_0")],
    ids=["q4_k-encoded-after", "q4_0-blocks-moved"],
)
def test_qwen35_quantized_export_equals_llamacpp_reordering_then_encoding(
    tmp_path: Path, scheme: str, format_name: str
) -> None:
    """
    Verify end to end that a tiny random Qwen3.5 (linear and full attention layers, more value heads than key heads),
    quantized with the ``qwen3_5`` template and exported with the ``qwen35.json`` configuration, holds in every
    quantized tensor the bytes that llama.cpp gets by reordering the value heads of the float weight, merging the
    projections that read the same input and encoding the result. The reference is computed here with the encoders of
    Quark. For ``Q4_K`` the heads cut the blocks of ``ssm_out`` (the weight is rearranged before encoding), for
    ``Q4_0`` they are whole blocks (the encoded blocks are moved).

    :param str scheme: The quantization scheme of the template.
    :param str format_name: The name of its GGUF format for the encoder.
    """
    _requires_qwen35()
    model = _qwen35_text_model()
    floats = {name: parameter.detach().clone().to(torch_device) for name, parameter in model.named_parameters()}
    model = ModelQuantizer(LLMTemplate.get("qwen3_5").get_config(scheme=scheme)).quantize_model(
        model.to(torch_device), [torch.randint(0, VOCAB_SIZE, (2, 16))]
    )

    reader = _export(model, tmp_path, "qwen35", architecture_config=QWEN35_CONFIG_PATH)

    expected = _reference_tensors(floats)
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    quantized = {name for name, tensor in tensors.items() if tensor.tensor_type != gguf.GGMLQuantizationType.F32}
    assert quantized == set(expected)
    for name, reference in expected.items():
        written = np.asarray(tensors[name].data)
        assert np.array_equal(written, _encode(format_name, reference).cpu().numpy()), name


def test_a_quantized_export_does_not_announce_an_mtp_layer_that_it_has_no_tensors_of(tmp_path: Path) -> None:
    """
    Verify that a quantized model whose configuration declares an MTP layer is written without an extra block: the
    model in memory has no ``mtp.*`` tensors (``transformers`` does not load them), so ``block_count`` stays the number
    of decoder layers and ``nextn_predict_layers`` is not written, or llama.cpp would look for a block that is not in
    the file. ``extra_block_prefix`` of ``qwen35.json`` is how the writer tells.
    """
    _requires_qwen35()
    model = _qwen35_text_model(mtp_num_hidden_layers=1)
    model = ModelQuantizer(LLMTemplate.get("qwen3_5").get_config(scheme="gguf_q4_0")).quantize_model(
        model.to(torch_device), [torch.randint(0, VOCAB_SIZE, (2, 16))]
    )

    reader = _export(model, tmp_path, "qwen35", architecture_config=QWEN35_CONFIG_PATH)

    assert reader.fields["qwen35.block_count"].contents() == 2
    assert "qwen35.nextn_predict_layers" not in reader.fields
    assert not any(tensor.name.startswith("blk.2.") for tensor in reader.tensors)


# --- (4) the fake quantization follows the column order of the exported file ----------------------------------------------


# Eight heads of 64 values: the out projection has 512 columns, two Q4_K blocks, so the value-head reorder moves values
# from one block to the other. With a single block it only permutes the sub-blocks inside it, which the encoding of the
# block does not see, and the aligned and the unaligned quantization would not differ.
WIDE_HEADS = 8
WIDE_KEY_HEADS = WIDE_HEADS // VALUE_HEADS_PER_KEY_HEAD


def _rearranging_model(tmp_path: Path, dtype: Dtype) -> tuple[torch.nn.Module, Path]:
    """A quantized model whose out projection is rearranged by a configuration written to ``tmp_path``."""
    description = {
        "gguf_architecture": "LLAMA",
        "architectures": [REARRANGING_ARCHITECTURE],
        "vocabulary": {"type": "bpe", "pre_tokenizer": "qwen35"},
        "hyperparameters": [
            {"key": "vocab_size", "type": "uint32", "from": ["vocab_size"]},
            {"key": "rope.dimension_count", "type": "uint32", "expression": "hidden_size // num_attention_heads"},
        ],
        "skipped_tensor_suffixes": [".attention.masked_bias", ".attention.bias", ".rotary_emb.inv_freq"],
        "tensor_rules": OUT_PROJECTION_RULES,
    }
    config_path = tmp_path / "rearranging.json"
    config_path.write_text(json.dumps(description))
    register_architecture_config(ArchitectureConfig.from_dict(description))
    model = _llama(REARRANGING_ARCHITECTURE, num_attention_heads=WIDE_HEADS)
    model.config.key_heads, model.config.value_per_key, model.config.head_size = (
        WIDE_HEADS // VALUE_HEADS_PER_KEY_HEAD,
        VALUE_HEADS_PER_KEY_HEAD,
        HEAD_DIMENSION,
    )
    return _quantize(model, dtype), config_path


def _exported_weight_in_hugging_face_order(reader: "gguf.GGUFReader", format_type: Any) -> torch.Tensor:
    """The dequantized ``attn_output`` of the file, with its columns put back in the order of the model."""
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    exported = torch.from_numpy(
        gguf.quants.dequantize(np.asarray(tensors["blk.0.attn_output.weight"].data), format_type)
    )
    return exported[:, torch.argsort(torch.tensor(_tiled_columns(WIDE_KEY_HEADS)))]


def _fake_quantized_output_weight(model: torch.nn.Module) -> torch.Tensor:
    output_projection = model.model.layers[0].self_attn.o_proj
    with torch.no_grad():
        return output_projection._weight_quantizer(output_projection.weight).cpu()


def test_aligned_fake_quantization_equals_the_exported_weight_and_unaligned_does_not(tmp_path: Path) -> None:
    """
    Verify that after ``align_gguf_fake_quantization`` the fake-quantized ``Q4_K`` out projection equals the
    dequantized blocks of the exported file mapped back to the model's column order, and that without it the two
    differ (the blocks cut by the rearrangement group other columns), which is the problem the alignment solves.
    """
    model, config_path = _rearranging_model(tmp_path, Dtype.gguf_q4_k)
    unaligned = _fake_quantized_output_weight(model)

    aligned_names = align_gguf_fake_quantization(model)
    aligned = _fake_quantized_output_weight(model)
    reader = _export(model, tmp_path / "out", "llama", architecture_config=config_path)

    exported = _exported_weight_in_hugging_face_order(reader, gguf.GGMLQuantizationType.Q4_K)
    assert aligned_names == ["model.layers.0.self_attn.o_proj"]
    assert torch.equal(aligned, exported)
    assert not torch.equal(unaligned, exported)


def test_aligning_leaves_the_formats_whose_rearrangement_moves_whole_blocks_alone(tmp_path: Path) -> None:
    """Verify that ``Q4_0`` weights, whose rules only move encoded blocks, keep their quantizer and their result."""
    model, _ = _rearranging_model(tmp_path, Dtype.gguf_q4_0)
    before = _fake_quantized_output_weight(model)

    assert align_gguf_fake_quantization(model) == []

    quantizer = model.model.layers[0].self_attn.o_proj._weight_quantizer
    assert type(quantizer) is NonScaledFakeQuantize
    assert torch.equal(_fake_quantized_output_weight(model), before)


def test_aligning_without_a_matching_architecture_changes_nothing(tmp_path: Path) -> None:
    """Verify that a model without a configuration, or a registered architecture, has no module aligned."""
    plain = _quantize(_llama(None), Dtype.gguf_q4_k)
    model, config_path = _rearranging_model(tmp_path, Dtype.gguf_q4_k)
    del model.config

    assert align_gguf_fake_quantization(plain) == []
    assert align_gguf_fake_quantization(model) == []
    del config_path


@pytest.mark.parametrize("fail", [False, True], ids=["returns", "raises"])
def test_the_importance_is_permuted_during_the_call_and_restored_after_it(tmp_path: Path, fail: bool) -> None:
    """
    Verify that the aligned quantizer sees the importance vector in the column order of the file while it quantizes,
    and puts the original back afterwards, also when the quantization raises.

    :param bool fail: Whether the quantization raises.
    """
    model, _ = _rearranging_model(tmp_path, Dtype.gguf_q4_k)
    align_gguf_fake_quantization(model)
    output_projection = model.model.layers[0].self_attn.o_proj
    quantizer = output_projection._weight_quantizer
    importance = torch.arange(1.0, 1.0 + WIDE_HEADS * HEAD_DIMENSION, device=torch_device)
    quantizer.observer.importance = importance
    seen: list[torch.Tensor] = []

    def record_the_importance(self: NonScaledFakeQuantize, weight: torch.Tensor) -> torch.Tensor:
        seen.append(self.observer.importance.clone())
        if fail:
            raise RuntimeError("quantization failed")
        return weight

    with patch.object(NonScaledFakeQuantize, "forward", record_the_importance):
        if fail:
            with pytest.raises(RuntimeError, match="quantization failed"):
                quantizer(output_projection.weight)
        else:
            quantizer(output_projection.weight)

    assert len(seen) == 1
    assert torch.equal(seen[0], importance[_tiled_columns(WIDE_KEY_HEADS)])
    assert quantizer.observer.importance is importance


def test_a_disabled_aligned_quantizer_returns_its_input(tmp_path: Path) -> None:
    """Verify that the aligned quantizer passes the weight through when fake quantization is disabled."""
    model, _ = _rearranging_model(tmp_path, Dtype.gguf_q4_k)
    align_gguf_fake_quantization(model)
    output_projection = model.model.layers[0].self_attn.o_proj
    quantizer = output_projection._weight_quantizer
    quantizer.disable_fake_quant()

    assert torch.equal(quantizer(output_projection.weight), output_projection.weight)


def test_aligning_does_not_change_the_exported_blocks_and_is_idempotent(tmp_path: Path) -> None:
    """
    Verify that the export of an aligned model writes the same bytes as the export of the unaligned model (the encoder
    uses the real quantizer, not the fake one), that the class stays a ``NonScaledFakeQuantize`` and that aligning
    twice gives the same names and the same quantizer.
    """
    model, config_path = _rearranging_model(tmp_path, Dtype.gguf_q4_k)
    unaligned_reader = _export(model, tmp_path / "unaligned", "llama", architecture_config=config_path)
    unaligned = {tensor.name: np.asarray(tensor.data).copy() for tensor in unaligned_reader.tensors}

    first = align_gguf_fake_quantization(model)
    quantizer = model.model.layers[0].self_attn.o_proj._weight_quantizer
    second = align_gguf_fake_quantization(model)
    aligned_reader = _export(model, tmp_path / "aligned", "llama", architecture_config=config_path)

    assert first == second == ["model.layers.0.self_attn.o_proj"]
    assert model.model.layers[0].self_attn.o_proj._weight_quantizer is quantizer
    assert isinstance(quantizer, ColumnOrderedGgufFakeQuantize | NonScaledFakeQuantize)
    assert quantizer.column_order.tolist() == _tiled_columns(WIDE_KEY_HEADS)
    assert {tensor.name for tensor in aligned_reader.tensors} == set(unaligned)
    for tensor in aligned_reader.tensors:
        assert np.array_equal(np.asarray(tensor.data), unaligned[tensor.name]), tensor.name


@pytest.mark.parametrize("align", [False, True], ids=["unaligned", "aligned"])
def test_the_export_warns_once_about_the_modules_that_are_not_aligned(tmp_path: Path, align: bool) -> None:
    """
    Verify that the exporter warns, once, that the fake quantization of the weights it rearranges before encoding
    differs from the file when ``align_gguf_fake_quantization`` was not called, and stays silent when it was.

    :param bool align: Whether the model is aligned before the export.
    """
    model, config_path = _rearranging_model(tmp_path, Dtype.gguf_q4_k)
    if align:
        align_gguf_fake_quantization(model)

    with patch("quark.torch.export.api.logger.warning") as warning:
        _export(model, tmp_path / "out", "llama", architecture_config=config_path)

    if align:
        warning.assert_not_called()
    else:
        warning.assert_called_once()
        message = warning.call_args.args[0]
        assert "model.layers.0.self_attn.o_proj" in message
        assert "align_gguf_fake_quantization" in message


def test_aligning_without_the_gguf_package_tells_what_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Verify that ``align_gguf_fake_quantization`` raises a clear ImportError without a usable ``gguf`` package: the
    module is imported by ``quark.torch`` in every environment (the documentation build has no ``gguf``), so its
    ``gguf``-dependent imports are guarded and the requirement is reported when the function is called.
    """
    monkeypatch.setattr(fake_quant_layout, "is_gguf_available_and_minimum_version", lambda: False)

    with pytest.raises(ImportError, match="gguf"):
        align_gguf_fake_quantization(torch.nn.Linear(4, 4))
