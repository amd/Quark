#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""GGUF export of architectures that are described by a configuration file instead of a writer written in code."""

import json
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from quark.common.utils.import_utils import is_gguf_available_and_minimum_version
from quark.common.utils.testing_utils import torch_device
from quark.torch import ModelQuantizer, export_gguf
from quark.torch.export.gguf_export.architecture_config import (
    ArchitectureConfig,
    MissingValueError,
    evaluate_expression,
    load_architecture_configs,
)
from quark.torch.export.json_export.builder.native_model_info_builder import NativeModelInfoBuilder
from quark.torch.kernel.hw_emulation.gguf_formats import get_gguf_format
from quark.torch.quantization import GgufSpec, QConfig, QLayerConfig
from quark.torch.quantization.config.type import Dtype
from quark.torch.utils.llm.model_preparation import preprocess_for_quantization

# The GGUF writers need `gguf` when their classes are defined (`gguf.MODEL_ARCH`), so without a usable `gguf` the
# module is skipped here, before they are imported, instead of failing collection.
if not is_gguf_available_and_minimum_version():
    pytest.skip("gguf is not installed", allow_module_level=True)

import gguf  # noqa: E402

from quark.torch.export.gguf_export.config_driven_model_writer import (  # noqa: E402
    ARCHITECTURE_CONFIGS,
    ConfigDrivenModelWriter,
    check_gguf_supports_architecture_config,
    missing_gguf_tensor_names,
    register_architecture_config,
    register_architecture_configs,
)
from quark.torch.export.gguf_export.gguf_model_writer import (  # noqa: E402
    LlamaModelWriter,
    ModelWriter,
    QuantizedTensorModelWriter,
)

transformers = pytest.importorskip("transformers")
safetensors_torch = pytest.importorskip("safetensors.torch")

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
EXAMPLE_ARCHITECTURE_DIRECTORY = REPOSITORY_ROOT / "examples/torch/language_modeling/llm_ptq/gguf/architectures"
# Configurations that only the tests use, to export small transformers models end to end.
TEST_ARCHITECTURE_DIRECTORY = Path(__file__).parent / "data/gguf_architectures"
QWEN3_CONFIG_PATH = TEST_ARCHITECTURE_DIRECTORY / "qwen3.json"

VOCAB_SIZE = 64
HIDDEN_SIZE = 64
NUM_ATTENTION_HEADS = 4
NUM_KEY_VALUE_HEADS = 2
QWEN3_HEAD_DIMENSION = 32  # Not hidden_size // num_attention_heads, so that the explicit `head_dim` is tested.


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


def _minimal_description() -> dict[str, Any]:
    return {
        "gguf_architecture": "LLAMA",
        "architectures": ["SomeForCausalLM"],
        "vocabulary": {"type": "bpe", "pre_tokenizer": "qwen35"},
    }


@pytest.mark.parametrize(
    "change, message",
    [
        ({"unexpected": 1}, "Unknown fields"),
        ({"gguf_architecture": None}, "no `gguf_architecture`"),
        ({"architectures": []}, "must not be empty"),
        ({"vocabulary": {"type": "wordpiece"}}, "`vocabulary.type`"),
        ({"hyperparameters": [{"key": "a", "type": "uint32"}]}, "exactly one of"),
        ({"hyperparameters": [{"key": "a", "type": "uint32", "from": ["b"], "expression": "1"}]}, "exactly one of"),
        ({"hyperparameters": [{"key": "a", "type": "int8", "from": ["b"]}]}, "must be one of"),
        ({"hyperparameters": [{"key": "a", "type": "float32", "from": ["b"]}]}, "must be one of"),
        ({"vocabulary": {"type": "sentencepiece"}}, "`vocabulary.type`"),
        ({"hyperparameters": [{"key": "a", "type": "uint32", "expression": "1 +"}]}, "is not valid"),
        ({"vocabulary": {"type": "bpe", "unexpected": 1}}, "Unknown fields .* in `vocabulary`"),
        ({"tensor_rules": [{"operation": "stack_experts", "pattern": "(", "num_experts": "n"}]}, "regular expression"),
        (
            {"tensor_rules": [{"operation": "stack_experts", "pattern": "(?P<prefix>.*)", "num_experts": "n"}]},
            "groups prefix, expert and projection",
        ),
        ({"hyperparameters": [{"key": "a", "type": "uint32", "from": ["b"], "extra": 1}]}, "Unknown fields"),
        ({"tensor_rules": [{"operation": "permute_heads", "suffix": "x"}]}, "`operation` of a tensor rule"),
        ({"tensor_rules": [{"operation": "stack_experts", "suffix": "x"}]}, "needs the fields"),
        ({"tensor_rules": [{"operation": "rename", "pattern": "a"}]}, "needs the fields"),
        ({"tensor_rules": [{"operation": "rename", "pattern": "(", "replacement": "b"}]}, "regular expression"),
        ({"tensor_rules": [{"operation": "add_constant", "suffix": "norm.weight"}]}, "needs the fields"),
        ({"generated_tensors": ["llama3_rope_freqs"]}, "Unknown fields"),
        ({"omitted_metadata": ["rope.freq_base"]}, "Unknown fields"),
        ({"hyperparameters": [{"key": "a", "type": "uint32", "value": 1}]}, "Unknown fields"),
        ({"hyperparameters": [{"key": "a", "type": "uint32", "from": ["b"], "when": {}}]}, "Unknown fields"),
        (
            {"hyperparameters": [{"key": "a", "type": "uint32_array", "from": ["b"]}]},
            "needs `per_layer` or `expression`",
        ),
        (
            {"hyperparameters": [{"key": "a", "type": "uint64_array", "from": ["b"]}]},
            "needs `per_layer` or `expression`",
        ),
        ({"hyperparameters": [{"key": "a", "type": "uint32_array"}]}, "exactly one of"),
        (
            {"hyperparameters": [{"key": "a", "type": "uint32", "per_layer": {"source": "s", "values": {}}}]},
            "only for an array type",
        ),
        ({"extra_blocks": "1 +"}, "`extra_blocks` is not valid"),
        ({"tensor_rules": [{"operation": "split", "pattern": "a", "outputs": ["a"], "sizes": [1]}]}, "at least two"),
        ({"tensor_rules": [{"operation": "split", "pattern": "a", "outputs": ["a", "b"]}]}, "needs the fields"),
        (
            {"tensor_rules": [{"operation": "split", "pattern": "a", "outputs": ["a", "b"], "sizes": [1]}]},
            "one `sizes` entry each",
        ),
        ({"tensor_rules": [{"operation": "concat", "parts": ["a"], "replacement": "b"}]}, "at least two `parts`"),
        ({"tensor_rules": [{"operation": "concat", "parts": ["a", "("], "replacement": "b"}]}, "regular expression"),
        ({"tensor_rules": [{"operation": "transpose", "pattern": "a", "dims": [0, 2]}]}, "permutation"),
        ({"tensor_rules": [{"operation": "reshape", "pattern": "a", "shape": ["1 +"]}]}, "is not valid"),
        ({"tensor_rules": [{"operation": "elementwise", "pattern": "a", "function": "sqrt"}]}, "must be one of"),
        (
            {"tensor_rules": [{"operation": "rename", "pattern": "a", "replacement": "b", "axis": 1}]},
            "needs the fields",
        ),
        (
            {"hyperparameters": [{"key": "a", "type": "bool_array", "per_layer": {"source": "s"}}]},
            "needs `source` and `values`",
        ),
        (
            {"tensor_rules": [{"suffix": "x", "operation": "scale"}]},
            "`operation` of a tensor rule",
        ),
    ],
)
def test_invalid_architecture_config_is_rejected(change: dict[str, Any], message: str) -> None:
    """
    Verify that a description with an unknown field, a missing field or an unsupported value raises a ``ValueError``
    that says what is wrong.

    :param dict change: The entries that replace or extend the valid minimal description.
    :param str message: A part of the expected error message.
    """
    description = _minimal_description()
    description.update(change)
    if description["gguf_architecture"] is None:
        del description["gguf_architecture"]

    with pytest.raises(ValueError, match=message):
        ArchitectureConfig.from_dict(description)


def test_architecture_configs_are_loaded_from_a_file_and_from_a_directory(tmp_path: Path) -> None:
    """Verify that a path to a file gives its configuration and a directory gives those of its JSON files, sorted."""
    for file_name, architecture in (("b.json", "BForCausalLM"), ("a.json", "AForCausalLM")):
        description = _minimal_description()
        description["architectures"] = [architecture]
        (tmp_path / file_name).write_text(json.dumps(description))
    (tmp_path / "notes.txt").write_text("not a configuration")

    from_file = load_architecture_configs(tmp_path / "b.json")
    from_directory = load_architecture_configs(tmp_path)

    assert [config.architectures for config in from_file] == [("BForCausalLM",)]
    assert [config.architectures for config in from_directory] == [("AForCausalLM",), ("BForCausalLM",)]


def test_registering_an_architecture_configuration() -> None:
    """
    Verify that registering is idempotent, serves the architecture with the config-driven writer, and refuses an unknown
    ``gguf`` architecture or an architecture that already has a writer written in code.
    """
    description = _minimal_description()
    config = ArchitectureConfig.from_dict(description)

    register_architecture_config(config)
    register_architecture_config(ArchitectureConfig.from_dict(description))

    assert ModelWriter.from_model_architecture("SomeForCausalLM") is ConfigDrivenModelWriter
    with pytest.raises(ValueError, match="not a `gguf.MODEL_ARCH` entry"):
        register_architecture_config(ArchitectureConfig.from_dict({**description, "gguf_architecture": "NOT_AN_ARCH"}))
    with pytest.raises(ValueError, match="already has a GGUF writer"):
        register_architecture_config(
            ArchitectureConfig.from_dict({**description, "architectures": ["LlamaForCausalLM"]})
        )
    different_config = ArchitectureConfig.from_dict({**description, "gguf_architecture": "QWEN3"})
    with pytest.raises(ValueError, match="already has a GGUF writer"):
        register_architecture_config(different_config)


def _quantize_linears(model: torch.nn.Module, dtype: Dtype | None) -> torch.nn.Module:
    """Quantize every linear but ``lm_head`` to a GGUF block format, or leave the model in floating point."""
    if dtype is None:
        return model
    quantization_config = QConfig(
        global_quant_config=QLayerConfig(weight=GgufSpec(dtype=dtype).to_quantization_spec()), exclude=["lm_head"]
    )
    calibration_data = [torch.randint(0, VOCAB_SIZE, (2, 16)) for _ in range(2)]
    return ModelQuantizer(quantization_config).quantize_model(model.to(torch_device), calibration_data)


def _export(model: torch.nn.Module, output_dir: Path, model_type: str, **options: Any) -> "gguf.GGUFReader":
    """Export ``model`` to GGUF without a vocabulary, which is irrelevant here, and read the file back."""
    # `test_gguf_export_api.py` replaces `LlamaModelWriter.get_tensors` by a mock when it is imported: read the
    # exported tensors whichever test module was imported first.
    with (
        patch.object(LlamaModelWriter, "set_vocab", lambda self: None),
        patch.object(ConfigDrivenModelWriter, "set_vocab", lambda self: None),
        patch.object(LlamaModelWriter, "get_tensors", ModelWriter.get_tensors),
    ):
        export_gguf(model, output_dir=output_dir, model_type=model_type, tokenizer_path=output_dir, **options)
    return gguf.GGUFReader(str(output_dir / f"{model_type}.gguf"))


def _metadata(reader: "gguf.GGUFReader") -> dict[str, Any]:
    return {name: field.contents() for name, field in reader.fields.items() if not name.startswith("GGUF.")}


def _qwen3(tie_word_embeddings: bool) -> "transformers.Qwen3ForCausalLM":
    torch.manual_seed(0)
    model_config = transformers.Qwen3Config(
        vocab_size=VOCAB_SIZE,
        hidden_size=HIDDEN_SIZE,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=NUM_ATTENTION_HEADS,
        num_key_value_heads=NUM_KEY_VALUE_HEADS,
        head_dim=QWEN3_HEAD_DIMENSION,
        architectures=["Qwen3ForCausalLM"],
        rope_parameters={"rope_type": "default", "rope_theta": 1000000.0},
        tie_word_embeddings=tie_word_embeddings,
    )
    return transformers.Qwen3ForCausalLM(model_config).eval()


@pytest.mark.parametrize("tie_word_embeddings", [False, True])
@pytest.mark.parametrize("dtype", [None, Dtype.gguf_q4_0])
def test_qwen3_is_exported_from_a_configuration_file_alone(
    tmp_path: Path, dtype: Dtype | None, tie_word_embeddings: bool
) -> None:
    """
    Verify that Qwen3, which has no writer in Quark, is exported with the configuration file of the example: the
    architecture, the tensor names of ``gguf``, the query and key norms, the explicit head dimension, the rotary base
    of ``rope_parameters``, the unpermuted query and key projections, and the quantization type of the linears.

    :param Dtype | None dtype: The GGUF block format of the linears, or ``None`` for floating point.
    :param bool tie_word_embeddings: Whether ``lm_head`` shares its weight with the embedding.
    """
    model = _qwen3(tie_word_embeddings)
    float_query_weight = model.model.layers[0].self_attn.q_proj.weight.detach().clone()
    model = _quantize_linears(model, dtype)

    reader = _export(model, tmp_path, "qwen3", architecture_config=QWEN3_CONFIG_PATH)

    metadata = _metadata(reader)
    assert metadata["general.architecture"] == "qwen3"
    assert metadata["qwen3.block_count"] == 1
    assert metadata["qwen3.attention.head_count"] == NUM_ATTENTION_HEADS
    assert metadata["qwen3.attention.head_count_kv"] == NUM_KEY_VALUE_HEADS
    assert metadata["qwen3.attention.key_length"] == QWEN3_HEAD_DIMENSION
    assert metadata["qwen3.attention.value_length"] == QWEN3_HEAD_DIMENSION
    assert metadata["qwen3.rope.freq_base"] == pytest.approx(1000000.0)
    # convert_hf_to_gguf.py writes the sections of the multimodal rotary embedding only for the Qwen3.5 family.
    assert "qwen3.rope.dimension_sections" not in metadata
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    assert ("output.weight" in tensors) != tie_word_embeddings
    for name in ("attn_q_norm", "attn_k_norm"):
        assert tensors[f"blk.0.{name}.weight"].tensor_type == gguf.GGMLQuantizationType.F32
        assert list(tensors[f"blk.0.{name}.weight"].shape) == [QWEN3_HEAD_DIMENSION]
    linear_type = gguf.GGMLQuantizationType.F32 if dtype is None else gguf.GGMLQuantizationType.Q4_0
    for name in ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"):
        assert tensors[f"blk.0.{name}.weight"].tensor_type == linear_type
    if dtype is None:
        query_weight = np.asarray(tensors["blk.0.attn_q.weight"].data)
        assert np.array_equal(query_weight, float_query_weight.numpy())


def test_missing_hyperparameter_is_an_error(tmp_path: Path) -> None:
    """Verify that an entry that the model configuration lacks stops the export."""
    description = json.loads(QWEN3_CONFIG_PATH.read_text())
    description["architectures"] = ["Qwen3RequiredForCausalLM"]
    description["hyperparameters"] = [{"key": "custom.length", "type": "uint32", "from": ["not_there"]}]
    required_path = tmp_path / "required.json"
    required_path.write_text(json.dumps(description))
    model = _qwen3(tie_word_embeddings=False)

    model.config.architectures = ["Qwen3RequiredForCausalLM"]
    with pytest.raises(KeyError, match="custom.length"):
        _export(model, tmp_path / "required", "qwen3", architecture_config=required_path)


def test_bpe_vocabulary_token_types_and_configured_pre_tokenizer() -> None:
    """
    Verify the token types of a BPE vocabulary like ``convert_hf_to_gguf.py`` assigns them: added tokens that the
    tokenizer marks as special, and those that look special (``<|...|>``), are control tokens, the other added tokens
    are user defined (with their ``\u2581`` pre-normalized to a space), ids without a token are unused, and a configured
    ``pre_tokenizer`` is used without detecting the tokenizer from its hash.
    """
    vocabulary = {"a": 0, "<s>": 1, "<|fim|>": 2, "\u2581x": 3, "<raw>": 4}
    tokenizer = SimpleNamespace(
        vocab=vocabulary,
        get_added_vocab=lambda: {"<s>": 1, "<|fim|>": 2, "\u2581x": 3, "<raw>": 4},
        added_tokens_decoder={
            1: SimpleNamespace(special=True, normalized=True),
            2: SimpleNamespace(special=False, normalized=True),
            3: SimpleNamespace(special=False, normalized=True),
            4: SimpleNamespace(special=True, normalized=False),
        },
        encode=lambda token, add_special_tokens: [7],
        decode=lambda ids: "<normalized>",
    )
    writer = ConfigDrivenModelWriter.__new__(ConfigDrivenModelWriter)
    writer.hparams = {"vocab_size": 7}
    writer.tokenizer_dir = Path(".")

    with (
        patch("quark.torch.export.gguf_export.gguf_model_writer.AutoTokenizer") as auto_tokenizer,
    ):
        auto_tokenizer.from_pretrained.return_value = tokenizer
        tokens, token_types, pre_tokenizer = writer.get_vocab_base("qwen2")

    assert tokens == ["a", "<s>", "<|fim|>", " x", "<normalized>", "[PAD5]", "[PAD6]"]
    assert token_types == [
        gguf.TokenType.NORMAL,
        gguf.TokenType.CONTROL,
        gguf.TokenType.CONTROL,
        gguf.TokenType.USER_DEFINED,
        gguf.TokenType.CONTROL,
        gguf.TokenType.UNUSED,
        gguf.TokenType.UNUSED,
    ]
    assert pre_tokenizer == "qwen2"


LLAMA_HYPERPARAMETERS = {
    "vocab_size": VOCAB_SIZE,
    "hidden_size": HIDDEN_SIZE,
    "num_attention_heads": NUM_ATTENTION_HEADS,
    "num_key_value_heads": NUM_KEY_VALUE_HEADS,
    "rms_norm_eps": 1e-5,
}


def _written_metadata(
    writer_class: type[ModelWriter],
    file_path: Path,
    hyperparameters: dict[str, Any],
    config: ArchitectureConfig | None,
    block_count: int = 1,
    extra_blocks: int = 0,
) -> dict[str, Any]:
    """Write the metadata that ``set_gguf_parameters`` of a writer produces for ``hyperparameters`` and read it back."""
    writer = writer_class.__new__(writer_class)
    writer.hparams = hyperparameters
    writer.model_name = "model"
    writer.block_count = block_count
    writer._extra_block_count = extra_blocks
    writer.gguf_writer = gguf.GGUFWriter(str(file_path), "llama")
    if config is not None:
        writer.architecture_config = config
    writer.set_gguf_parameters()
    writer.gguf_writer.write_header_to_file()
    writer.gguf_writer.write_kv_data_to_file()
    writer.gguf_writer.close()
    return _metadata(gguf.GGUFReader(str(file_path)))


def test_skipped_tensors_and_default_transform() -> None:
    """Verify that the tensors of ``skipped_tensor_suffixes`` are skipped and that a tensor is unchanged by default."""
    description = _minimal_description()
    description["skipped_tensor_suffixes"] = [".rotary_emb.inv_freq"]
    config_writer = ConfigDrivenModelWriter.__new__(ConfigDrivenModelWriter)
    config_writer.architecture_config = ArchitectureConfig.from_dict(description)
    config_writer.hparams = {}
    llama_writer = LlamaModelWriter.__new__(LlamaModelWriter)
    llama_writer.hparams = {}
    tensor = torch.ones(2, 2)

    assert config_writer.skip_tensor("model.layers.0.rotary_emb.inv_freq", {})
    assert not config_writer.skip_tensor("model.layers.0.mlp.up_proj.weight", {})
    assert llama_writer.skip_tensor("model.layers.0.self_attn.rotary_emb.inv_freq", {})
    assert list(QuantizedTensorModelWriter.transform_tensor(config_writer, "model.norm.weight", tensor)) == [
        ("model.norm.weight", tensor)
    ]


def test_vocabulary_of_a_configuration() -> None:
    """
    Verify that ``set_vocab`` of a configured architecture writes a BPE vocabulary: the ``gpt2`` tokenizer with its
    configured pre-tokenizer, the token list and types, and the merges and special tokens of the tokenizer files.
    """
    description = _minimal_description()
    description["vocabulary"] = {"type": "bpe", "pre_tokenizer": "qwen2"}
    writer = ConfigDrivenModelWriter.__new__(ConfigDrivenModelWriter)
    writer.architecture_config = ArchitectureConfig.from_dict(description)
    writer.gguf_writer = MagicMock()
    writer.tokenizer_dir = Path(".")

    with (
        patch.object(ModelWriter, "get_vocab_base", return_value=(["a"], [1], "qwen2")) as get_vocab_base,
        patch.object(gguf, "SpecialVocab") as special_vocab,
    ):
        writer.set_vocab()

    get_vocab_base.assert_called_once_with("qwen2")
    writer.gguf_writer.add_token_list.assert_called_once_with(["a"])
    writer.gguf_writer.add_token_types.assert_called_once_with([1])
    special_vocab.return_value.add_to_gguf.assert_called_once_with(writer.gguf_writer)
    writer.gguf_writer.add_tokenizer_model.assert_called_once_with("gpt2")
    writer.gguf_writer.add_tokenizer_pre.assert_called_once_with("qwen2")


EXPRESSION_VALUES = {
    "hidden_size": 64,
    "num_heads": 4,
    "a": 3,
    "b": 5,
    "eos_token_id": [248046, 248044],
    "ple_layer_ids": [2, 5],
    "indexer_compress_ratio": 4,
    "mtp_num_hidden_layers": 1,
}


def _lookup_expression_value(dotted_path: str) -> Any:
    if dotted_path not in EXPRESSION_VALUES:
        raise MissingValueError(dotted_path)
    return EXPRESSION_VALUES[dotted_path]


@pytest.mark.parametrize(
    "expression, expected",
    [
        ("hidden_size // num_heads", 16),
        ("-a + b * 2", 7),
        ("(a + b) * (a - b)", -16),
        ("default(missing, 7) + 1", 8),
        ("default(a, 7)", 3),
        ("default(missing, default(also_missing, hidden_size // 2))", 32),
        # Qwen3.8-Flash-Next (conversion/qwen4exp.py): the last end-of-sequence id, the 1-based layer ids made 0-based,
        # and one compress ratio per MTP layer.
        ("eos_token_id[-1]", 248044),
        ("[i - 1 for i in ple_layer_ids]", [1, 4]),
        ("[indexer_compress_ratio] * mtp_num_hidden_layers", [4]),
        ("[a, b][0] + b", 8),
        ("[a, b + 1] + [0]", [3, 6, 0]),
        ("default(missing, [11, 11, 10]) + [0]", [11, 11, 10, 0]),
    ],
)
def test_expressions_of_hyperparameters_are_evaluated(expression: str, expected: Any) -> None:
    """
    Verify the arithmetic, the list literals joined with ``+``, the dotted paths and ``default`` that an expression of a hyperparameter can use.

    :param str expression: The expression.
    :param expected: Its value for ``EXPRESSION_VALUES``.
    """
    assert evaluate_expression(expression, _lookup_expression_value) == pytest.approx(expected)


def test_expression_calls_the_functions_it_is_given() -> None:
    """
    Verify that the functions given by the caller can be called, e.g. those of a model writer that read tensors of the
    checkpoint, and that an expression cannot call them otherwise.
    """
    functions = {"tensor_shape": lambda suffix: [128, 160] if suffix == "shard_0.weight" else None}
    assert evaluate_expression("tensor_shape('shard_0.weight')[-1]", _lookup_expression_value, functions) == 160
    with pytest.raises(ValueError, match="Unsupported syntax"):
        evaluate_expression("tensor_shape('shard_0.weight')", _lookup_expression_value)


def test_expression_reading_a_missing_entry_raises_missing_value_error() -> None:
    """Verify that a missing entry, outside of ``default``, is reported as such and not as a syntax error."""
    with pytest.raises(MissingValueError, match="missing"):
        evaluate_expression("a + missing", _lookup_expression_value)


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os')",
        "abs(a)",
        "a.b()",
        "a in b",
        "default(a)",
        "a ** b",
        "a / b",
        "a % b",
        "a < b",
        "a and b",
        "not a",
        "a if b else a",
        "int(a)",
        "len(x=a)",
        "[x for x in a if x]",
        "a[1:]",
    ],
)
def test_expression_with_anything_else_than_arithmetic_is_refused(expression: str) -> None:
    """
    Verify that a configuration file cannot run code or use operations beyond the arithmetic that is supported.

    :param str expression: An expression with a call that is not allowed, ``in``, a keyword argument, a comprehension
        with a condition, a slice or a bad ``default``.
    """
    with pytest.raises(ValueError, match="Unsupported syntax|takes a path and a fallback|positional arguments only"):
        evaluate_expression(expression, _lookup_expression_value)


def test_a_bpe_vocabulary_without_a_named_pre_tokenizer_is_refused() -> None:
    """Verify that the BPE vocabulary of a config that does not name its pre-tokenizer fails with a clear message."""
    writer = ConfigDrivenModelWriter.__new__(ConfigDrivenModelWriter)
    writer.hparams = {"vocab_size": 7}
    writer.tokenizer_dir = Path(".")
    tokenizer = SimpleNamespace(vocab={"a": 0}, get_added_vocab=lambda: {}, added_tokens_decoder={})

    with patch("quark.torch.export.gguf_export.gguf_model_writer.AutoTokenizer") as auto_tokenizer:
        auto_tokenizer.from_pretrained.return_value = tokenizer
        with pytest.raises(ValueError, match="vocabulary.pre_tokenizer"):
            writer.get_vocab_base(None)


EXAMPLE_ARCHITECTURE_FILES = sorted(EXAMPLE_ARCHITECTURE_DIRECTORY.glob("*.json"))


@pytest.mark.parametrize("config_path", EXAMPLE_ARCHITECTURE_FILES, ids=lambda path: path.stem)
def test_example_architecture_configs_are_valid_and_registrable(config_path: Path) -> None:
    """
    Verify that every example configuration parses, names an architecture that ``gguf`` has and that no writer written
    in code serves, and registers.

    :param pathlib.Path config_path: One of the example files.
    """
    gguf_architecture = json.loads(config_path.read_text())["gguf_architecture"]
    if gguf_architecture not in gguf.MODEL_ARCH.__members__:
        pytest.skip(f"the installed gguf package does not know {gguf_architecture}")
    architectures = register_architecture_configs(config_path)

    assert architectures
    for architecture in architectures:
        assert ModelWriter.from_model_architecture(architecture) is ConfigDrivenModelWriter
    assert {path.stem for path in EXAMPLE_ARCHITECTURE_FILES} >= {"qwen35", "qwen35moe", "qwen4exp"}


def _tensor_writer(rule: dict[str, Any], hyperparameters: dict[str, Any]) -> ConfigDrivenModelWriter:
    description = _minimal_description()
    description["tensor_rules"] = [rule]
    writer = ConfigDrivenModelWriter.__new__(ConfigDrivenModelWriter)
    writer.architecture_config = ArchitectureConfig.from_dict(description)
    writer.hparams = hyperparameters
    writer._held_experts = {}
    return writer


EXPERT_RULE = {
    "operation": "stack_experts",
    "pattern": r"(?P<prefix>.*\.experts)\.(?P<expert>\d+)\.(?P<projection>gate_proj|down_proj)\.weight",
    "num_experts": "default(num_experts, num_local_experts)",
}


def test_experts_are_held_until_the_layer_has_all_of_them_and_stacked_in_order() -> None:
    """
    Verify that the weights of the experts are held back, stacked in the order of the expert index whatever the order
    they arrive in, once per layer and projection, and that other tensors pass through.
    """
    writer = _tensor_writer(EXPERT_RULE, {"num_local_experts": 3})
    weights = [torch.full((2, 4), float(expert)) for expert in range(3)]
    outputs: list[tuple[str, torch.Tensor]] = []

    for expert in (2, 0):
        outputs += list(writer.transform_tensor(f"layers.0.mlp.experts.{expert}.gate_proj.weight", weights[expert]))
    outputs += list(writer.transform_tensor("layers.0.mlp.experts.0.down_proj.weight", weights[0]))
    assert outputs == []
    outputs += list(writer.transform_tensor("layers.0.mlp.experts.1.gate_proj.weight", weights[1]))
    outputs += list(writer.transform_tensor("layers.0.mlp.gate.weight", weights[0]))

    assert [name for name, _ in outputs] == ["layers.0.mlp.experts.gate_proj.weight", "layers.0.mlp.gate.weight"]
    assert torch.equal(outputs[0][1], torch.stack(weights))
    assert list(writer._held_experts) == [(0, "layers.0.mlp.experts", "down_proj")]
    with pytest.raises(ValueError, match="incomplete"):
        writer.finish_tensors()


def test_numbered_shards_are_joined_along_an_axis_in_order() -> None:
    """
    Verify that ``stack_experts`` with ``axis`` joins numbered parts along that axis in the order of their numbers,
    like the n-gram embedding shards of Qwen3.8-Flash-Next that llama.cpp writes as one ``per_layer_token_embd``.
    """
    rule = {
        "operation": "stack_experts",
        "pattern": r"(?P<prefix>ple)\.(?P<projection>ngram)\.shard_(?P<expert>\d+)\.weight",
        "num_experts": "split_ngram_parts",
        "axis": 0,
    }
    writer = _tensor_writer(rule, {"split_ngram_parts": 3})
    shards = [torch.full((2, 4), float(index)) for index in range(3)]
    outputs: list[tuple[str, torch.Tensor]] = []
    for index in (2, 0, 1):
        outputs += list(writer.transform_tensor(f"ple.ngram.shard_{index}.weight", shards[index]))

    assert [name for name, _ in outputs] == ["ple.ngram.weight"]
    assert torch.equal(outputs[0][1], torch.cat(shards, dim=0))


def _encoded(format_name: str, seed: int) -> tuple[torch.Tensor, Any]:
    """Random values (2 rows of one block) encoded with a Quark GGUF format, on the CPU, and the format's GGUF type."""
    values = torch.from_numpy(np.random.default_rng(seed).random((2, 32), dtype=np.float32))
    gguf_types = {"q4_0": gguf.GGMLQuantizationType.Q4_0, "iq4_nl": gguf.GGMLQuantizationType.IQ4_NL}
    return get_gguf_format(format_name).quantize(values).cpu(), gguf_types[format_name]


def _stack_with_formats(
    experts: list[tuple[torch.Tensor, Any]],
) -> tuple[torch.Tensor, Any]:
    """Stack experts given with their GGUF format (``None`` for a float expert) and return the tensor and its format."""
    writer = _tensor_writer(EXPERT_RULE, {"num_experts": len(experts)})
    outputs: list[tuple[str, torch.Tensor]] = []
    for expert, (tensor, format_type) in enumerate(experts):
        # The writer sets the format of the tensor it transforms before each call, which is the last expert's at the end.
        writer._current_raw_dtype = format_type
        outputs += list(writer.transform_tensor(f"layers.0.mlp.experts.{expert}.gate_proj.weight", tensor))
    assert len(outputs) == 1
    return outputs[0][1], writer._current_raw_dtype


def test_experts_of_one_format_are_stacked_as_blocks_and_keep_the_format() -> None:
    """Verify that experts stored as blocks of one format are stacked as they are and the stack keeps that format."""
    (first, format_type), (second, _) = _encoded("q4_0", 0), _encoded("q4_0", 1)

    stacked, stacked_format = _stack_with_formats([(first, format_type), (second, format_type)])

    assert stacked_format == format_type
    assert stacked.dtype == torch.uint8
    assert torch.equal(stacked, torch.stack([first, second]))


@pytest.mark.parametrize("second_format_name", ["iq4_nl", None], ids=["same-block-size-other-format", "float-expert"])
def test_experts_of_different_formats_are_stacked_as_decoded_floats(second_format_name: str | None) -> None:
    """
    Verify that experts of different GGUF formats with the same size of block (Q4_0 and IQ4_NL are both 18 bytes), or a
    float expert next to a quantized one, are decoded and stacked as float32 instead of being written as blocks of the
    format of the last expert.
    """
    first, first_format = _encoded("q4_0", 0)
    if second_format_name is None:
        second, second_format = torch.ones(2, 32), None
    else:
        second, second_format = _encoded(second_format_name, 1)

    stacked, stacked_format = _stack_with_formats([(first, first_format), (second, second_format)])

    assert stacked_format is None
    assert stacked.dtype == torch.float32
    assert torch.equal(stacked[0], torch.from_numpy(gguf.quants.dequantize(first.numpy(), first_format)))
    if second_format is None:
        assert torch.equal(stacked[1], second)
    else:
        assert torch.equal(stacked[1], torch.from_numpy(gguf.quants.dequantize(second.numpy(), second_format)))


def test_finishing_without_held_experts_is_fine() -> None:
    """Verify that ``finish_tensors`` accepts a writer whose experts were all stacked."""
    writer = _tensor_writer(EXPERT_RULE, {"num_experts": 1})

    outputs = list(writer.transform_tensor("layers.0.mlp.experts.0.gate_proj.weight", torch.ones(2, 4)))
    writer.finish_tensors()

    assert [name for name, _ in outputs] == ["layers.0.mlp.experts.gate_proj.weight"]


def _qwen3_moe() -> "transformers.Qwen3MoeForCausalLM":
    torch.manual_seed(0)
    model_config = transformers.Qwen3MoeConfig(
        vocab_size=VOCAB_SIZE,
        hidden_size=HIDDEN_SIZE,
        intermediate_size=128,
        moe_intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=NUM_ATTENTION_HEADS,
        num_key_value_heads=NUM_KEY_VALUE_HEADS,
        head_dim=QWEN3_HEAD_DIMENSION,
        num_experts=4,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
        mlp_only_layers=[],
        architectures=["Qwen3MoeForCausalLM"],
        tie_word_embeddings=False,
    )
    return transformers.Qwen3MoeForCausalLM(model_config).eval()


@pytest.mark.parametrize("dtype", [None, Dtype.gguf_q4_0])
def test_qwen3_moe_experts_are_stacked_from_the_configuration_file(tmp_path: Path, dtype: Dtype | None) -> None:
    """
    Verify that the experts of Qwen3-MoE, which the export holds as one linear each after the preprocessing of Quark,
    are written as the three stacked ``ffn_*_exps`` tensors with the expert dimension first, in floating point (the
    stack of the weights) and quantized (the stack of the GGUF blocks of each expert), next to the router and the expert
    metadata.

    :param Dtype | None dtype: The GGUF block format of the linears, or ``None`` for floating point.
    """
    model = _qwen3_moe()
    preprocess_for_quantization(model)
    experts_module = model.model.layers[0].mlp.experts
    float_weights = {}
    for projection in ("gate_proj", "up_proj", "down_proj"):
        float_weights[projection] = [
            getattr(experts_module.get_submodule(str(expert_index)), projection).weight.detach().clone()
            for expert_index in range(4)
        ]
    if dtype is not None:
        quantization_config = QConfig(
            global_quant_config=QLayerConfig(weight=GgufSpec(dtype=dtype).to_quantization_spec()),
            exclude=["lm_head", "*mlp.gate"],
        )
        calibration_data = [torch.randint(0, VOCAB_SIZE, (2, 16)) for _ in range(2)]
        model = ModelQuantizer(quantization_config).quantize_model(model.to(torch_device), calibration_data)
        experts_module = model.model.layers[0].mlp.experts
        encoded_blocks = {}
        for projection in float_weights:
            encoded_blocks[projection] = []
            for expert_index in range(4):
                expert_linear = getattr(experts_module.get_submodule(str(expert_index)), projection)
                encoded_blocks[projection].append(NativeModelInfoBuilder.to_gguf_blocks(expert_linear).cpu())

    reader = _export(model, tmp_path, "qwen3_moe", architecture_config=TEST_ARCHITECTURE_DIRECTORY / "qwen3_moe.json")

    metadata = _metadata(reader)
    assert metadata["general.architecture"] == "qwen3moe"
    assert metadata["qwen3moe.expert_count"] == 4
    assert metadata["qwen3moe.expert_used_count"] == 2
    assert metadata["qwen3moe.expert_feed_forward_length"] == 32
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    assert not [name for name in tensors if ".experts." in name and "_exps" not in name]
    assert tensors["blk.0.ffn_gate_inp.weight"].tensor_type == gguf.GGMLQuantizationType.F32
    shapes = {"gate": [HIDDEN_SIZE, 32, 4], "up": [HIDDEN_SIZE, 32, 4], "down": [32, HIDDEN_SIZE, 4]}
    for role, projection in (("gate", "gate_proj"), ("up", "up_proj"), ("down", "down_proj")):
        tensor = tensors[f"blk.0.ffn_{role}_exps.weight"]
        assert list(tensor.shape) == shapes[role]
        data = np.asarray(tensor.data)
        if dtype is None:
            assert tensor.tensor_type == gguf.GGMLQuantizationType.F32
            assert np.array_equal(data, torch.stack(float_weights[projection]).numpy())
        else:
            assert tensor.tensor_type == gguf.GGMLQuantizationType.Q4_0
            for expert_index, blocks in enumerate(encoded_blocks[projection]):
                assert np.array_equal(data[expert_index], blocks.numpy())


@pytest.mark.parametrize(
    "name, skipped",
    [
        ("model.visual.blocks.0.attn.qkv.weight", True),
        ("model.layers.0.mlp.down_proj.weight", False),
        ("model.language_model.layers.0.self_attn.q_proj.weight", False),
        ("lm_head.weight", False),
    ],
)
def test_tensors_of_the_other_modalities_are_skipped_and_the_language_model_is_unnested(
    name: str, skipped: bool
) -> None:
    """
    Verify that the tensors of the vision tower of a multimodal model are left out, like
    ``convert_hf_to_gguf.py`` does for the file of the language model, and that the nesting of the language model
    (``language_model.``) is removed from the names that are mapped.

    :param str name: The name of a tensor in the exported model.
    :param bool skipped: Whether it is left out.
    """
    writer = _tensor_writer({"operation": "rename", "pattern": "a", "replacement": "b"}, {})

    assert writer.skip_tensor(name, {}) is skipped
    unnested_name = next(unnested for unnested, _ in writer.transform_tensor(name, torch.ones(1)))
    assert "language_model." not in unnested_name


def test_tensors_are_renamed_and_constants_are_added() -> None:
    """
    Verify that ``rename`` substitutes the whole name with the groups of the pattern, leaving the other names alone, that
    ``add_constant`` adds the value to the floating-point tensors of a suffix, and that it refuses quantized blocks.
    """
    description = _minimal_description()
    description["tensor_rules"] = [
        {"operation": "rename", "pattern": r"(.*)\.mlp\.bias", "replacement": r"\1.mlp.gate.bias"},
        {"operation": "add_constant", "suffix": "norm.weight", "value": 1},
    ]
    writer = ConfigDrivenModelWriter.__new__(ConfigDrivenModelWriter)
    writer.architecture_config = ArchitectureConfig.from_dict(description)
    writer.hparams = {}
    writer._held_experts = {}
    norm_weight = torch.zeros(3)

    renamed = list(writer.transform_tensor("layers.0.mlp.bias", norm_weight))
    untouched = list(writer.transform_tensor("layers.0.mlp.bias.extra", norm_weight))
    shifted = list(writer.transform_tensor("layers.0.input_layernorm.norm.weight", norm_weight))
    unshifted = list(writer.transform_tensor("layers.0.q_proj.weight", norm_weight))

    assert [name for name, _ in renamed] == ["layers.0.mlp.gate.bias"]
    assert [name for name, _ in untouched] == ["layers.0.mlp.bias.extra"]
    assert torch.equal(shifted[0][1], torch.ones(3))
    assert torch.equal(unshifted[0][1], torch.zeros(3))
    with pytest.raises(ValueError, match="quantized blocks"):
        list(writer.transform_tensor("layers.0.norm.weight", torch.zeros(4, dtype=torch.uint8)))


def test_array_hyperparameters_choose_a_value_for_the_type_of_each_layer(tmp_path: Path) -> None:
    """
    Verify the per-layer arrays: a boolean array from ``layer_types``, an integer array whose elements are numbers or
    expressions of the configuration, the layers beyond ``block_count`` being ignored, an unknown layer type being an
    error.
    """
    description = _minimal_description()
    description["hyperparameters"] = [
        {
            "key": "attention.sliding_window_pattern",
            "type": "bool_array",
            "per_layer": {"source": "layer_types", "values": {"sliding_attention": True, "full_attention": False}},
        },
        {
            "key": "attention.head_count_kv",
            "type": "uint32_array",
            "per_layer": {
                "source": "layer_types",
                "values": {"sliding_attention": "num_key_value_heads", "full_attention": 0},
            },
        },
    ]
    config = ArchitectureConfig.from_dict(description)
    hyperparameters = {
        **LLAMA_HYPERPARAMETERS,
        "layer_types": ["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
    }

    metadata = _written_metadata(
        ConfigDrivenModelWriter, tmp_path / "config.gguf", hyperparameters, config, block_count=2
    )

    assert [bool(element) for element in metadata["llama.attention.sliding_window_pattern"]] == [True, False]
    assert list(metadata["llama.attention.head_count_kv"]) == [NUM_KEY_VALUE_HEADS, 0]
    hyperparameters["layer_types"] = ["sliding_attention", "something_else"]
    with pytest.raises(ValueError, match="something_else"):
        _written_metadata(ConfigDrivenModelWriter, tmp_path / "unknown.gguf", hyperparameters, config, block_count=2)


def _rules_writer(rules: list[dict[str, Any]], hyperparameters: dict[str, Any]) -> ConfigDrivenModelWriter:
    description = _minimal_description()
    description["tensor_rules"] = rules
    writer = ConfigDrivenModelWriter.__new__(ConfigDrivenModelWriter)
    writer.architecture_config = ArchitectureConfig.from_dict(description)
    writer.hparams = hyperparameters
    writer._held_experts = {}
    return writer


def test_a_fused_qkv_of_key_value_groups_is_split_and_reshaped_by_a_chain_of_rules() -> None:
    """
    Verify that the rules apply one after the other to every tensor the rule before gave, with the split of a fused
    projection (the layout of InternLM2: per key-value group, the query heads, a key and a value) and reshaping to
    rows, and that the tensors that match nothing pass through.
    """
    groups, queries_per_group, head_dim, hidden = 2, 2, 4, 8
    rules = [
        {
            "operation": "reshape",
            "pattern": r"(?P<prefix>.*)\.wqkv\.weight",
            "shape": ["num_key_value_heads", "num_attention_heads // num_key_value_heads + 2", head_dim, hidden],
        },
        {
            "operation": "split",
            "pattern": r"(?P<prefix>.*)\.wqkv\.weight",
            "axis": 1,
            "sizes": ["num_attention_heads // num_key_value_heads", 1, 1],
            "outputs": [r"\g<prefix>.q_proj.weight", r"\g<prefix>.k_proj.weight", r"\g<prefix>.v_proj.weight"],
        },
        {"operation": "reshape", "pattern": r".*\.(q|k|v)_proj\.weight", "shape": [-1, hidden]},
    ]
    writer = _rules_writer(rules, {"num_attention_heads": 4, "num_key_value_heads": groups})
    fused = torch.arange(groups * (queries_per_group + 2) * head_dim * hidden, dtype=torch.float32).reshape(-1, hidden)

    outputs = dict(writer.transform_tensor("layers.0.wqkv.weight", fused))
    other = dict(writer.transform_tensor("layers.0.norm.weight", torch.ones(3)))

    blocks = fused.reshape(groups, queries_per_group + 2, head_dim, hidden)
    assert list(outputs) == ["layers.0.q_proj.weight", "layers.0.k_proj.weight", "layers.0.v_proj.weight"]
    assert torch.equal(outputs["layers.0.k_proj.weight"], blocks[:, -2].reshape(-1, hidden))
    assert torch.equal(outputs["layers.0.v_proj.weight"], blocks[:, -1].reshape(-1, hidden))
    assert torch.equal(outputs["layers.0.q_proj.weight"], blocks[:, :queries_per_group].reshape(-1, hidden))
    assert list(other) == ["layers.0.norm.weight"]


def test_a_tensor_is_split_with_a_remainder_and_transposed() -> None:
    """Verify the ``-1`` size of a split and ``transpose``."""
    rules = [
        {
            "operation": "split",
            "pattern": r"(?P<prefix>.*)\.fused\.weight",
            "sizes": [2, -1],
            "outputs": [r"\g<prefix>.head.weight", r"\g<prefix>.rest.weight"],
        },
        {"operation": "transpose", "pattern": r".*\.rest\.weight", "dims": [1, 0]},
    ]
    writer = _rules_writer(rules, {})
    fused = torch.arange(15, dtype=torch.float32).reshape(5, 3)

    split = dict(writer.transform_tensor("a.fused.weight", fused))

    assert torch.equal(split["a.head.weight"], fused[:2])
    assert torch.equal(split["a.rest.weight"], fused[2:].t())
    assert split["a.rest.weight"].is_contiguous()


def test_quantized_blocks_are_split_and_joined_by_rows_only() -> None:
    """Verify that rows of GGUF blocks (``uint8``) can be split and joined along the rows, but not along the bytes."""
    split_rule = {"operation": "split", "pattern": "a", "sizes": [1, 1], "outputs": ["b", "c"], "axis": -1}
    blocks = torch.zeros(2, 4, dtype=torch.uint8)
    with pytest.raises(ValueError, match="last axis"):
        list(_rules_writer([split_rule], {}).transform_tensor("a", blocks))
    rows = list(_rules_writer([{**split_rule, "axis": 0}], {}).transform_tensor("a", blocks))
    assert [piece.shape for _, piece in rows] == [(1, 4), (1, 4)]

    concat_rule = {"operation": "concat", "parts": ["x", "y"], "replacement": "z", "axis": 1}
    with pytest.raises(ValueError, match="last axis"):
        list(_rules_writer([concat_rule], {}).transform_tensor("x", blocks))
    joined_writer = _rules_writer([{**concat_rule, "axis": 0}], {})
    assert list(joined_writer.transform_tensor("x", blocks)) == []
    assert next(joined_writer.transform_tensor("y", blocks))[1].shape == (4, 4)
    for operation, field in (
        ("reshape", {"shape": [-1]}),
        ("transpose", {"dims": [1, 0]}),
        ("elementwise", {"function": "neg_exp"}),
    ):
        with pytest.raises(ValueError, match="cannot be reshaped, transposed or changed"):
            list(_rules_writer([{"operation": operation, "pattern": "a", **field}], {}).transform_tensor("a", blocks))


def test_tensors_are_joined_when_all_the_parts_are_there_and_a_part_missing_is_an_error() -> None:
    """Verify ``concat`` of the parts of each group (a fused projection of three), in the order of ``parts``."""
    rule = {
        "operation": "concat",
        "parts": [r"(?P<prefix>.*)\.q\.weight", r"(?P<prefix>.*)\.k\.weight", r"(?P<prefix>.*)\.v\.weight"],
        "replacement": r"\g<prefix>.qkv.weight",
    }
    writer = _rules_writer([rule], {})
    parts = {name: torch.full((1, 2), float(index)) for index, name in enumerate("qkv")}

    outputs = []
    for layer, name in (("0", "v"), ("1", "q"), ("0", "q"), ("1", "k"), ("0", "k")):
        outputs += list(writer.transform_tensor(f"layers.{layer}.{name}.weight", parts[name]))
    outputs += list(writer.transform_tensor("layers.0.other.weight", torch.ones(1)))

    assert [name for name, _ in outputs] == ["layers.0.qkv.weight", "layers.0.other.weight"]
    assert outputs[0][1].tolist() == [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]
    with pytest.raises(ValueError, match="incomplete"):
        writer.finish_tensors()


def test_a_tensor_is_written_as_float32_when_forced_and_never_when_quantized() -> None:
    """Verify ``force_float32`` on the tensors of a suffix, which refuses quantized blocks."""
    writer = _rules_writer([{"operation": "force_float32", "suffix": "gate.weight"}], {})

    forced = next(writer.transform_tensor("layers.0.gate.weight", torch.ones(2, dtype=torch.float16)))[1]
    other = next(writer.transform_tensor("layers.0.up.weight", torch.ones(2, dtype=torch.float16)))[1]

    assert forced.dtype == torch.float32
    assert other.dtype == torch.float16
    with pytest.raises(ValueError, match="cannot be written as float32"):
        list(writer.transform_tensor("layers.0.gate.weight", torch.zeros(2, dtype=torch.uint8)))


def test_the_prefix_of_the_extra_blocks_tells_whether_the_checkpoint_has_their_tensors(tmp_path: Path) -> None:
    """
    Verify that ``extra_block_prefix`` is read from the configuration and that the writer finds the tensors of the extra
    blocks by it, at the start of a name or after a module path, and only then.
    """
    description = _minimal_description()
    description["extra_block_prefix"] = "mtp."
    assert ArchitectureConfig.from_dict(description).extra_block_prefix == "mtp."
    assert ArchitectureConfig.from_dict(_minimal_description()).extra_block_prefix is None

    def checkpoint_with(name: str) -> Path:
        path = tmp_path / f"{name}.safetensors"
        safetensors_torch.save_file({name: torch.ones(1)}, str(path))
        return path

    assert ConfigDrivenModelWriter._has_tensors_with_prefix(checkpoint_with("mtp.fc.weight"), "mtp.")
    assert ConfigDrivenModelWriter._has_tensors_with_prefix(checkpoint_with("model.mtp.fc.weight"), "mtp.")
    assert not ConfigDrivenModelWriter._has_tensors_with_prefix(checkpoint_with("model.layers.0.weight"), "mtp.")


def test_extra_blocks_and_numbered_layer_types(tmp_path: Path) -> None:
    """
    Verify the blocks after the layers (counted in ``block_count``) and
    ``per_layer`` choosing by the number of an entry.
    """
    description = _minimal_description()
    description["extra_blocks"] = "default(num_nextn_predict_layers, 0)"
    description["hyperparameters"] = [
        {"key": "attention.head_count", "type": "uint32_array", "expression": "heads"},
        {
            "key": "attention.numbered",
            "type": "uint32_array",
            "per_layer": {"source": "heads", "values": {"4": 40, "8": 80}},
        },
    ]
    config = ArchitectureConfig.from_dict(description)
    hyperparameters = {**LLAMA_HYPERPARAMETERS, "num_nextn_predict_layers": 1, "heads": [4, 8]}

    counting_writer = ConfigDrivenModelWriter.__new__(ConfigDrivenModelWriter)
    counting_writer.architecture_config = config
    counting_writer.hparams = hyperparameters
    counting_writer.block_count = 2
    counting_writer._add_extra_blocks()
    metadata = _written_metadata(
        ConfigDrivenModelWriter,
        tmp_path / "extra.gguf",
        hyperparameters,
        config,
        block_count=counting_writer.block_count,
    )

    assert list(metadata["llama.attention.head_count"]) == [4, 8]
    assert list(metadata["llama.attention.numbered"]) == [40, 80]
    assert metadata["llama.block_count"] == 3


def test_array_expressions_and_uint64_arrays(tmp_path: Path) -> None:
    """
    Verify an array metadata entry given by an expression, and that ``uint64_array`` keeps values above 32 bits and is
    written with uint64 elements, like the int64 hash constants of the per-layer embedding of Qwen3.8-Flash-Next that
    llama.cpp writes with ``GGUFWriter._add_u64_array`` (conversion/qwen4exp.py).
    """
    description = _minimal_description()
    description["hyperparameters"] = [
        {"key": "ple.layers", "type": "uint32_array", "expression": "[i - 1 for i in ple_layer_ids]"},
        {"key": "ple.layer_multipliers", "type": "uint64_array", "expression": "multipliers"},
    ]
    config = ArchitectureConfig.from_dict(description)
    hyperparameters = {**LLAMA_HYPERPARAMETERS, "ple_layer_ids": [2, 5], "multipliers": [2**44 + 3, 7]}
    file_path = tmp_path / "arrays.gguf"
    metadata = _written_metadata(ConfigDrivenModelWriter, file_path, hyperparameters, config)

    assert list(metadata["llama.ple.layers"]) == [1, 4]
    assert list(metadata["llama.ple.layer_multipliers"]) == [2**44 + 3, 7]
    field = gguf.GGUFReader(str(file_path)).fields["llama.ple.layer_multipliers"]
    assert field.types == [gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT64]


def test_the_bias_of_the_expert_routing_is_renamed_for_every_architecture() -> None:
    """Verify that ``e_score_correction_bias`` becomes ``e_score_correction.bias``, as ``convert_hf_to_gguf.py`` does."""
    writer = _rules_writer([], {})

    renamed = next(writer.transform_tensor("layers.1.mlp.gate.e_score_correction_bias", torch.ones(3)))[0]

    assert renamed == "layers.1.mlp.gate.e_score_correction.bias"


def test_expressions_in_the_names_of_the_results_are_filled_from_the_configuration() -> None:
    """Verify that ``{expression}`` of a rename, a split and a concat gives the value of the configuration entry."""
    rules = [
        {"operation": "rename", "pattern": r"mtp\.(.*)", "replacement": r"model.layers.{num_hidden_layers}.\1"},
        {
            "operation": "split",
            "pattern": r"fused\.weight",
            "sizes": [1, 1],
            "outputs": ["a.{num_hidden_layers + 1}.weight", "b.weight"],
        },
        {"operation": "concat", "parts": [r"x\.weight", r"y\.weight"], "replacement": "z.{num_hidden_layers}.weight"},
    ]
    writer = _rules_writer(rules, {"num_hidden_layers": 6})

    renamed = next(writer.transform_tensor("mtp.eh_proj.weight", torch.ones(2)))[0]
    split = [name for name, _ in writer.transform_tensor("fused.weight", torch.ones(2, 2))]
    list(writer.transform_tensor("x.weight", torch.ones(1)))
    joined = [name for name, _ in writer.transform_tensor("y.weight", torch.ones(1))]

    assert renamed == "model.layers.6.eh_proj.weight"
    assert split == ["a.7.weight", "b.weight"]
    assert joined == ["z.6.weight"]


@pytest.mark.parametrize(
    "model_config, expected",
    [
        ({"tie_word_embeddings": False, "text_config": {"tie_word_embeddings": True}}, False),
        ({"tie_word_embeddings": True, "text_config": {"tie_word_embeddings": False}}, True),
        ({"text_config": {"tie_word_embeddings": True}}, True),
        ({}, False),
    ],
)
def test_the_tie_of_the_model_wins_over_the_default_of_the_nested_text_configuration(
    model_config: dict[str, Any], expected: bool
) -> None:
    """Verify that ``lm_head`` is skipped as tied only by the entry of the model, then by the nested one."""
    writer = ConfigDrivenModelWriter.__new__(ConfigDrivenModelWriter)
    writer.architecture_config = ArchitectureConfig.from_dict(_minimal_description())
    writer._model_json = {"config": model_config}
    writer.hparams = writer.load_hparams()

    assert writer.skip_tensor("lm_head.weight", {}) is expected


@pytest.mark.parametrize(
    "quantized_weights, expected",
    [
        ({"model.language_model.embed_tokens.weight": "gguf_q4_0"}, False),
        ({"lm_head.weight": "gguf_q4_0"}, False),
        ({"model.language_model.embed_tokens.weight": "gguf_q4_0", "lm_head.weight": "gguf_q4_0"}, True),
        ({"model.language_model.embed_tokens.weight": "gguf_q4_0", "lm_head.weight": "gguf_q8_0"}, False),
        ({}, True),
    ],
    ids=["embedding-only", "output-only", "both-same-format", "different-formats", "neither"],
)
def test_a_tied_output_is_skipped_only_if_it_is_exported_like_the_nested_embedding(
    quantized_weights: dict[str, str], expected: bool
) -> None:
    """
    Verify that the quantization of the embedding of a multimodal model, nested under ``language_model``, is found:
    ``lm_head`` of a tied model is skipped only when it is exported exactly like the embedding.
    """
    writer = ConfigDrivenModelWriter.__new__(ConfigDrivenModelWriter)
    writer.architecture_config = ArchitectureConfig.from_dict(_minimal_description())
    writer._model_json = {"config": {"tie_word_embeddings": True}}
    writer.hparams = writer.load_hparams()
    quant_info = {name: {"dtype": dtype} for name, dtype in quantized_weights.items()}

    assert writer.skip_tensor("lm_head.weight", quant_info) is expected


def test_elementwise_neg_exp_of_the_state_matrix() -> None:
    """Verify ``neg_exp``, which gives the state matrix ``-exp(A_log)`` of a state space layer in float32."""
    writer = _rules_writer([{"operation": "elementwise", "pattern": r".*\.A_log", "function": "neg_exp"}], {})

    state = next(writer.transform_tensor("layers.0.A_log", torch.zeros(2, dtype=torch.bfloat16)))[1]
    other = next(writer.transform_tensor("layers.0.dt", torch.zeros(2)))[1]

    assert state.dtype == torch.float32 and state.tolist() == [-1.0, -1.0]
    assert other.tolist() == [0.0, 0.0]


def test_squeeze_removes_one_axis_or_all_the_axes_of_size_one() -> None:
    """Verify ``squeeze`` with and without ``axis``, and that other tensors keep their shape."""
    rules = [
        {"operation": "squeeze", "pattern": r".*\.conv\.weight", "axis": 1},
        {"operation": "squeeze", "pattern": r".*\.all\.weight"},
    ]
    writer = _rules_writer(rules, {})
    tensor = torch.ones(3, 1, 4, 1)

    one_axis = next(writer.transform_tensor("a.conv.weight", tensor))[1]
    all_axes = next(writer.transform_tensor("a.all.weight", tensor))[1]
    untouched = next(writer.transform_tensor("a.other.weight", tensor))[1]

    assert one_axis.shape == (3, 4, 1)
    assert all_axes.shape == (3, 4)
    assert untouched.shape == (3, 1, 4, 1)


def test_per_layer_arrays_have_an_element_for_each_extra_block(tmp_path: Path) -> None:
    """Verify that ``extra`` gives the element of the blocks after the layers, and that without it there is none."""
    description = _minimal_description()
    description["extra_blocks"] = "num_nextn_predict_layers"
    description["hyperparameters"] = [
        {
            "key": "attention.head_count_kv",
            "type": "uint32_array",
            "per_layer": {"source": "layer_types", "values": {"a": "num_key_value_heads", "b": 0}, "extra": 7},
        },
        {
            "key": "attention.plain",
            "type": "uint32_array",
            "per_layer": {"source": "layer_types", "values": {"a": 1, "b": 2}},
        },
    ]
    config = ArchitectureConfig.from_dict(description)
    hyperparameters = {
        **LLAMA_HYPERPARAMETERS,
        "layer_types": ["a", "b", "a", "b"],
        "num_nextn_predict_layers": 1,
    }
    writer = ConfigDrivenModelWriter.__new__(ConfigDrivenModelWriter)
    writer.architecture_config = config
    writer.hparams = hyperparameters
    writer.block_count = 2
    writer._add_extra_blocks()

    metadata = _written_metadata(
        ConfigDrivenModelWriter,
        tmp_path / "extra.gguf",
        hyperparameters,
        config,
        block_count=writer.block_count,
        extra_blocks=1,
    )
    metadata_without_extra = _written_metadata(
        ConfigDrivenModelWriter, tmp_path / "plain.gguf", hyperparameters, config, block_count=2
    )

    assert writer.block_count == 3
    assert list(metadata["llama.attention.head_count_kv"]) == [NUM_KEY_VALUE_HEADS, 0, 7]
    assert list(metadata["llama.attention.plain"]) == [1, 2]
    assert list(metadata_without_extra["llama.attention.head_count_kv"]) == [NUM_KEY_VALUE_HEADS, 0]


@pytest.mark.skipif(
    not is_gguf_available_and_minimum_version() or not hasattr(__import__("gguf").MODEL_TENSOR, "ATTN_QKV_GATE"),
    reason="needs a gguf package that knows the merged attn_qkv_gate tensor of Qwen3.5",
)
def test_tensor_named_with_its_gguf_name_is_written_as_is() -> None:
    """
    Verify that a transform may name a tensor with its GGUF name when it has no Hugging Face name: Qwen3.5 writes the
    concatenation [attn_qkv | attn_gate] as ``blk.N.attn_qkv_gate`` (conversion/qwen.py), which ``gguf.TensorNameMap``
    cannot map. A Hugging Face name is still mapped, and a name that is neither is still refused.
    """

    class Qwen35Writer(QuantizedTensorModelWriter):
        model_arch = gguf.MODEL_ARCH.QWEN35

        def set_vocab(self) -> None:
            pass

    writer = Qwen35Writer.__new__(Qwen35Writer)
    writer.block_count = 2
    names = writer._gguf_tensor_names()
    assert "blk.1.attn_qkv_gate" in names and "blk.0.ssm_beta_alpha" in names and "output_norm" in names
    assert "blk.2.attn_qkv_gate" not in names  # only the blocks of the model

    tensors = {
        "model.norm.weight": torch.ones(4),
        "blk.1.attn_qkv_gate.weight": torch.ones(4, 4),
    }
    writer.get_tensors = lambda: iter(tensors.items())
    writer.parse_quant_info = lambda: {}
    writer.gguf_writer = MagicMock()
    writer.write_tensors()
    written = [call.args[0] for call in writer.gguf_writer.add_tensor.call_args_list]
    assert written == ["output_norm.weight", "blk.1.attn_qkv_gate.weight"]

    writer.get_tensors = lambda: iter({"blk.1.not_a_tensor.weight": torch.ones(4)}.items())
    with pytest.raises(ValueError, match="Can not map tensor"):
        writer.write_tensors()


@pytest.mark.parametrize(
    "config_name, rope_parameters, expected_sections",
    [
        pytest.param("qwen35", {"rope_theta": 10000000}, [11, 11, 10, 0], id="dense-field-omitted"),
        pytest.param("qwen35moe", {"rope_theta": 10000000}, [11, 11, 10, 0], id="moe-field-omitted"),
        pytest.param(
            "qwen35", {"rope_theta": 10000000, "mrope_section": [24, 20, 20]}, [24, 20, 20, 0], id="dense-given"
        ),
        pytest.param(
            "qwen35moe", {"rope_theta": 10000000, "mrope_section": [24, 20, 20]}, [24, 20, 20, 0], id="moe-given"
        ),
        pytest.param("qwen4exp", {"rope_theta": 10000000}, [11, 11, 10, 0], id="qwen4exp-field-omitted"),
        pytest.param(
            "qwen4exp", {"rope_theta": 10000000, "mrope_section": [24, 20, 20]}, [24, 20, 20, 0], id="qwen4exp-given"
        ),
    ],
)
def test_the_sections_of_the_multimodal_rotary_embedding_default_to_those_of_transformers(
    config_name: str, rope_parameters: dict[str, Any], expected_sections: list[int]
) -> None:
    """
    Verify that the ``qwen35``, ``qwen35moe`` and ``qwen4exp`` configurations write ``rope.dimension_sections`` even when
    ``rope_parameters`` omits ``mrope_section``: ``transformers`` then uses ``[11, 11, 10]``, as llama.cpp writes
    (``_Qwen35MRopeMixin``), and the loaders of llama.cpp require the key. The three sections are padded to the four
    entries that llama.cpp reads. The expression cannot cut a longer list to four entries (``convert_hf_to_gguf.py``
    does), which no Qwen3.5 family checkpoint has.

    :param str config_name: The example configuration, which is for a dense, a mixture of experts or a Qwen3.8-Flash-Next model.
    :param dict rope_parameters: The ``rope_parameters`` of the text configuration.
    :param list expected_sections: The sections that must be written.
    """
    config = load_architecture_configs(EXAMPLE_ARCHITECTURE_DIRECTORY / f"{config_name}.json")[0]
    config.hyperparameters = [rule for rule in config.hyperparameters if rule.key == "rope.dimension_sections"]
    assert len(config.hyperparameters) == 1
    writer = ConfigDrivenModelWriter.__new__(ConfigDrivenModelWriter)
    writer.architecture_config = config
    writer._extra_block_absent = False
    writer._model_json = {"config": {"text_config": {"rope_parameters": rope_parameters, "head_dim": 256}}}
    writer.hparams = writer.load_hparams()
    writer.gguf_writer = MagicMock()
    writer.gguf_writer.arch = config_name

    writer._write_hyperparameters()

    writer.gguf_writer.add_array.assert_called_once_with(f"{config_name}.rope.dimension_sections", expected_sections)


@pytest.mark.parametrize("model_config, expected_calls", [({"image_token_id": 7}, 1), ({}, 0)])
def test_an_optional_entry_is_written_only_when_the_configuration_has_it(
    model_config: dict[str, Any], expected_calls: int
) -> None:
    """Verify that ``ple.image_token_id`` of qwen4exp.json is skipped for a text-only configuration without the entry."""
    config = load_architecture_configs(EXAMPLE_ARCHITECTURE_DIRECTORY / "qwen4exp.json")[0]
    config.hyperparameters = [rule for rule in config.hyperparameters if rule.key == "ple.image_token_id"]
    writer = ConfigDrivenModelWriter.__new__(ConfigDrivenModelWriter)
    writer.architecture_config = config
    writer._extra_block_absent = False
    writer._model_json = {"config": model_config}
    writer.hparams = writer.load_hparams()
    writer.gguf_writer = MagicMock()
    writer.gguf_writer.arch = "qwen4exp"

    writer._write_hyperparameters()

    assert writer.gguf_writer.add_uint32.call_count == expected_calls


def test_missing_entries_are_read_from_the_config_of_the_checkpoint(tmp_path: Path) -> None:
    """
    Verify that an entry the loaded (language-model only) configuration lacks, such as ``image_token_id`` of
    Qwen3.8-Flash-Next, is read from the config.json of the checkpoint, and that the loaded configuration wins.
    """
    (tmp_path / "config.json").write_text(json.dumps({"image_token_id": 7, "text_config": {"hidden_size": 99}}))
    writer = ConfigDrivenModelWriter.__new__(ConfigDrivenModelWriter)
    writer.tokenizer_dir = tmp_path
    writer._model_json = {"config": {"hidden_size": 16}}

    hparams = writer.load_hparams()

    assert hparams["image_token_id"] == 7
    assert hparams["hidden_size"] == 16


def test_a_quantized_export_drops_leading_dimensions_of_size_one_like_llama_quantize() -> None:
    """Verify that a [1, N] tensor is written as [N] in a quantized export (ggml_n_dims) and kept in a float one."""
    writer = ConfigDrivenModelWriter.__new__(ConfigDrivenModelWriter)
    tensor = torch.zeros(1, 8)

    writer._quantized_export = False
    assert writer.tensor_array(tensor).shape == (1, 8)
    writer._quantized_export = True
    assert writer.tensor_array(tensor).shape == (8,)


def test_nested_config_parameters_are_the_generic_ones() -> None:
    """
    Verify that the expert count and the key and value length are written from the nested text configuration, and
    that nothing else is (``rope.dimension_sections`` belongs to the configurations of the Qwen3.5 family).
    """
    writer = ConfigDrivenModelWriter.__new__(ConfigDrivenModelWriter)
    writer._model_json = {"config": {"text_config": {"num_experts": 8, "head_dim": 256, "rope_parameters": {}}}}
    writer.hparams = writer.load_hparams()
    writer.gguf_writer = MagicMock()

    writer._write_nested_config_parameters()

    writer.gguf_writer.add_expert_count.assert_called_once_with(8)
    writer.gguf_writer.add_key_length.assert_called_once_with(256)
    writer.gguf_writer.add_value_length.assert_called_once_with(256)
    writer.gguf_writer.add_rope_dimension_sections.assert_not_called()

    writer.hparams = {}
    writer.gguf_writer = MagicMock()
    writer._write_nested_config_parameters()
    assert writer.gguf_writer.mock_calls == []


def _without_gguf_tensors(monkeypatch: pytest.MonkeyPatch, architecture: str, tensor_names: set[str]) -> None:
    """Make the tensor table of ``gguf`` for ``architecture`` look like that of an older release."""
    arch = gguf.MODEL_ARCH[architecture]
    older_table = [tensor for tensor in gguf.MODEL_TENSORS[arch] if tensor.name not in tensor_names]
    # Restored by the fixture, so the other tests see the real table.
    monkeypatch.setitem(gguf.MODEL_TENSORS, arch, older_table)


def test_a_gguf_that_lacks_a_tensor_of_the_config_is_refused_before_anything_is_encoded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verify that a ``gguf`` package that does not know a tensor the rules write (``gguf`` 0.19.0 of PyPI has the
    ``QWEN35`` architecture but neither ``attn_qkv_gate`` nor ``ssm_beta_alpha``) is reported, with the tensors and the
    ``gguf-py`` to install, when the exporter plans the export, which is before any weight is encoded, instead of at
    the end of the export with ``Can not map tensor``.
    """
    config = load_architecture_configs(EXAMPLE_ARCHITECTURE_DIRECTORY / "qwen35.json")[0]
    if hasattr(gguf.MODEL_TENSOR, "ATTN_QKV_GATE"):  # a recent `gguf` knows both tensors and is accepted
        check_gguf_supports_architecture_config(config)

    _without_gguf_tensors(monkeypatch, config.gguf_architecture, {"ATTN_QKV_GATE", "SSM_BETA_ALPHA_CAT"})

    assert missing_gguf_tensor_names(config) == ["blk.0.attn_qkv_gate", "blk.0.ssm_beta_alpha"]
    with pytest.raises(ValueError, match=r"attn_qkv_gate.*ssm_beta_alpha.*a946eb541a6d"):
        check_gguf_supports_architecture_config(config)

    register_architecture_config(config)
    model_config = {"architectures": [config.architectures[0]], "text_config": {"num_hidden_layers": 4}}
    with pytest.raises(ValueError, match="does not know the tensors"):
        ConfigDrivenModelWriter.for_model_config(model_config)


def test_a_config_without_tensors_under_gguf_names_needs_nothing_of_gguf() -> None:
    """Verify that the config of an architecture whose rules only use Hugging Face names is always accepted."""
    config = load_architecture_configs(QWEN3_CONFIG_PATH)[0]

    assert missing_gguf_tensor_names(config) == []
