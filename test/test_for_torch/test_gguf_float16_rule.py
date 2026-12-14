#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""
The ``force_float16`` tensor rule: ``llama-quantize`` writes a weight whose row length fits no block size as ``F16``
(every fallback of its quantization chain ends there), while a float export (``--outtype f32``) keeps ``F32``. So the
rule applies only when the export is quantized.
"""

import copy
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import torch

from quark.common.utils.import_utils import is_gguf_available_and_minimum_version
from quark.common.utils.testing_utils import torch_device
from quark.torch import ModelQuantizer, export_gguf
from quark.torch.export.gguf_export.architecture_config import ArchitectureConfig
from quark.torch.quantization import GgufSpec, QConfig, QLayerConfig
from quark.torch.quantization.config.type import Dtype

# The GGUF writers need `gguf` when their classes are defined (`gguf.MODEL_ARCH`), so without a usable `gguf` the
# module is skipped here, before they are imported, instead of failing collection.
if not is_gguf_available_and_minimum_version():
    pytest.skip("gguf is not installed", allow_module_level=True)

import gguf  # noqa: E402

from quark.torch.export.gguf_export.config_driven_model_writer import (  # noqa: E402
    ARCHITECTURE_CONFIGS,
    ConfigDrivenModelWriter,
    register_architecture_config,
)
from quark.torch.export.gguf_export.gguf_model_writer import ModelWriter  # noqa: E402

transformers = pytest.importorskip("transformers")

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
QWEN4EXP_CONFIG_PATH = REPOSITORY_ROOT / "examples/torch/language_modeling/llm_ptq/gguf/architectures/qwen4exp.json"
# The smallest configuration that a Llama-shaped model needs besides its tensor rules: its vocabulary is not written
# and the rotary dimension is not a key of the Hugging Face configuration.
LLAMA_AS_CONFIG = {
    "gguf_architecture": "LLAMA",
    "architectures": ["TinyFloat16ForCausalLM"],
    "vocabulary": {"type": "bpe", "pre_tokenizer": "qwen35"},
    "hyperparameters": [
        {"key": "vocab_size", "type": "uint32", "from": ["vocab_size"]},
        {"key": "rope.dimension_count", "type": "uint32", "expression": "hidden_size // num_attention_heads"},
    ],
    "skipped_tensor_suffixes": [".attention.masked_bias", ".attention.bias", ".rotary_emb.inv_freq"],
}
ARCHITECTURE = "TinyFloat16ForCausalLM"
FORCED_SUFFIX = "input_layernorm.weight"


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


def _rules_writer(quantized_export: bool) -> ConfigDrivenModelWriter:
    """A writer that only applies the ``force_float16`` rule, as in an export that is quantized or not."""
    description = copy.deepcopy(LLAMA_AS_CONFIG)
    description.update(architectures=[ARCHITECTURE], tensor_rules=[{"operation": "force_float16", "suffix": "ple.w"}])
    writer = ConfigDrivenModelWriter.__new__(ConfigDrivenModelWriter)
    writer.architecture_config = ArchitectureConfig.from_dict(description)
    writer.hparams = {}
    writer._held_experts = {}
    writer.pre_encoded_rules = {}
    writer._quantized_export = quantized_export
    return writer


def test_a_tensor_is_written_as_float16_only_in_a_quantized_export() -> None:
    """Verify that the rule converts the tensors of its suffix when the export is quantized, and never otherwise."""
    tensor = torch.ones(2, 3)

    quantized = _rules_writer(True)
    assert next(quantized.transform_tensor("layers.0.ple.w", tensor))[1].dtype == torch.float16
    assert next(quantized.transform_tensor("layers.0.other.w", tensor))[1].dtype == torch.float32
    assert next(_rules_writer(False).transform_tensor("layers.0.ple.w", tensor))[1].dtype == torch.float32
    with pytest.raises(ValueError, match="cannot be written as float16"):
        list(quantized.transform_tensor("layers.0.ple.w", torch.zeros(2, dtype=torch.uint8)))


def test_the_rule_needs_a_suffix_and_nothing_else() -> None:
    """Verify the fields that a ``force_float16`` rule takes in a configuration."""
    description = copy.deepcopy(LLAMA_AS_CONFIG)
    description["tensor_rules"] = [{"operation": "force_float16"}]
    with pytest.raises(ValueError, match="needs the fields"):
        ArchitectureConfig.from_dict(description)
    description["tensor_rules"] = [{"operation": "force_float16", "suffix": "x", "pattern": "y"}]
    with pytest.raises(ValueError, match="needs the fields"):
        ArchitectureConfig.from_dict(description)


def test_the_flash_next_configuration_writes_its_per_layer_embedding_convolution_as_float16() -> None:
    """Verify that ``qwen4exp.json`` forces ``ple.conv1d.weight``, whose rows have 4 values, to float16."""
    rules = json.loads(QWEN4EXP_CONFIG_PATH.read_text())["tensor_rules"]
    assert {"operation": "force_float16", "suffix": "ple.conv1d.weight"} in rules


def _export(model: torch.nn.Module, output_directory: Path, config_path: Path) -> dict[str, Any]:
    """Export ``model`` without a vocabulary, which is irrelevant here, and read the tensors back by name."""
    with patch.object(ConfigDrivenModelWriter, "set_vocab", lambda self: None):
        export_gguf(
            model,
            output_dir=output_directory,
            model_type="tiny",
            tokenizer_path=output_directory,
            architecture_config=config_path,
        )
    return {tensor.name: tensor for tensor in gguf.GGUFReader(str(output_directory / "tiny.gguf")).tensors}


def _tiny_llama() -> "transformers.LlamaForCausalLM":
    torch.manual_seed(0)
    model_config = transformers.LlamaConfig(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=32,
        architectures=[ARCHITECTURE],
    )
    return transformers.LlamaForCausalLM(model_config).eval()


def test_a_quantized_export_writes_the_forced_tensor_as_float16_and_a_float_export_as_float32(tmp_path: Path) -> None:
    """
    Verify end to end that the attention norm, forced to float16 by the rule, is ``F16`` in a Q4_0 export and ``F32`` in
    a float export of the same model.
    """
    description = copy.deepcopy(LLAMA_AS_CONFIG)
    description.update(
        architectures=[ARCHITECTURE], tensor_rules=[{"operation": "force_float16", "suffix": FORCED_SUFFIX}]
    )
    config_path = tmp_path / "float16.json"
    config_path.write_text(json.dumps(description))
    register_architecture_config(ArchitectureConfig.from_dict(description))

    float_tensors = _export(_tiny_llama().to(torch_device), tmp_path / "float", config_path)
    quantization_config = QConfig(
        global_quant_config=QLayerConfig(weight=GgufSpec(dtype=Dtype.gguf_q4_0).to_quantization_spec()),
        exclude=["lm_head"],
    )
    quantized_model = ModelQuantizer(quantization_config).quantize_model(
        _tiny_llama().to(torch_device), [torch.randint(0, 64, (2, 16))]
    )
    quantized_tensors = _export(quantized_model, tmp_path / "quantized", config_path)

    assert float_tensors["blk.0.attn_norm.weight"].tensor_type == gguf.GGMLQuantizationType.F32
    assert quantized_tensors["blk.0.attn_norm.weight"].tensor_type == gguf.GGMLQuantizationType.F16
    assert quantized_tensors["blk.0.ffn_norm.weight"].tensor_type == gguf.GGMLQuantizationType.F32
    assert quantized_tensors["blk.0.attn_q.weight"].tensor_type == gguf.GGMLQuantizationType.Q4_0
