#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""
The ``force_bfloat16`` tensor rule: the floats that ``llama-quantize`` leaves unquantized in a file converted with
``convert_hf_to_gguf.py --outtype bf16`` stay ``BF16``.
"""

import copy
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import torch

from quark.common.utils.import_utils import is_gguf_available_and_minimum_version
from quark.torch import export_gguf
from quark.torch.export.gguf_export.architecture_config import ArchitectureConfig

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

ARCHITECTURE = "TinyBfloat16ForCausalLM"
# The smallest configuration that a Llama-shaped model needs besides its tensor rules: its vocabulary is not written
# and the rotary dimension is not a key of the Hugging Face configuration.
LLAMA_AS_CONFIG = {
    "gguf_architecture": "LLAMA",
    "architectures": [ARCHITECTURE],
    "vocabulary": {"type": "bpe", "pre_tokenizer": "qwen35"},
    "hyperparameters": [
        {"key": "vocab_size", "type": "uint32", "from": ["vocab_size"]},
        {"key": "rope.dimension_count", "type": "uint32", "expression": "hidden_size // num_attention_heads"},
    ],
    "skipped_tensor_suffixes": [".attention.masked_bias", ".attention.bias", ".rotary_emb.inv_freq"],
}
FORCED_SUFFIX = "mlp.down_proj.weight"


@pytest.fixture(autouse=True)
def _restore_the_registered_architectures_and_the_rng() -> Iterator[None]:
    """Registering a configuration changes process-wide registries, and the test seeds the RNG: restore both."""
    configs_before = dict(ARCHITECTURE_CONFIGS)
    writers_before = dict(ModelWriter._model_classes)
    devices = range(torch.cuda.device_count()) if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices):
        yield
    ARCHITECTURE_CONFIGS.clear()
    ARCHITECTURE_CONFIGS.update(configs_before)
    ModelWriter._model_classes.clear()
    ModelWriter._model_classes.update(writers_before)


def _rules_writer() -> ConfigDrivenModelWriter:
    """A writer that only applies the ``force_bfloat16`` rule."""
    description = copy.deepcopy(LLAMA_AS_CONFIG)
    description["tensor_rules"] = [{"operation": "force_bfloat16", "suffix": "ple.w"}]
    writer = ConfigDrivenModelWriter.__new__(ConfigDrivenModelWriter)
    writer.architecture_config = ArchitectureConfig.from_dict(description)
    writer.hparams = {}
    writer._held_experts = {}
    writer.pre_encoded_rules = {}
    writer._quantized_export = True
    writer._current_raw_dtype = None
    return writer


def test_the_rule_gives_the_bfloat16_bits_of_its_tensors_and_rejects_blocks() -> None:
    """
    Verify that the rule hands on the bfloat16 bit patterns of the tensors of its suffix, to be written as ``BF16``,
    leaves other tensors alone, and refuses GGUF blocks.
    """
    writer = _rules_writer()
    tensor = torch.tensor([[1.0, -2.5, 3.140625]], dtype=torch.bfloat16).float()

    name, forced = next(writer.transform_tensor("layers.0.ple.w", tensor))
    assert name == "layers.0.ple.w"
    assert torch.equal(forced, tensor.to(torch.bfloat16).view(torch.int16))
    assert writer._current_raw_dtype == gguf.GGMLQuantizationType.BF16

    writer._current_raw_dtype = None
    assert next(writer.transform_tensor("layers.0.other.w", tensor))[1].dtype == torch.float32
    assert writer._current_raw_dtype is None
    with pytest.raises(ValueError, match="cannot be written as bfloat16"):
        list(writer.transform_tensor("layers.0.ple.w", torch.zeros(2, dtype=torch.uint8)))


def test_the_rule_needs_a_suffix_and_nothing_else() -> None:
    """Verify the fields that a ``force_bfloat16`` rule takes in a configuration."""
    description = copy.deepcopy(LLAMA_AS_CONFIG)
    description["tensor_rules"] = [{"operation": "force_bfloat16"}]
    with pytest.raises(ValueError, match="needs the fields"):
        ArchitectureConfig.from_dict(description)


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


def test_an_export_writes_the_forced_tensor_as_the_exact_bfloat16_weight(tmp_path: Path) -> None:
    """
    Verify end to end that the feed-forward down projection of a bfloat16 model, forced by the rule, is written as
    ``BF16`` holding exactly its weight, while the other weights keep the default ``F32``.
    """
    description = copy.deepcopy(LLAMA_AS_CONFIG)
    description["tensor_rules"] = [{"operation": "force_bfloat16", "suffix": FORCED_SUFFIX}]
    config_path = tmp_path / "bfloat16.json"
    config_path.write_text(json.dumps(description))
    register_architecture_config(ArchitectureConfig.from_dict(description))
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
    model = transformers.LlamaForCausalLM(model_config).to(torch.bfloat16).eval()

    tensors = _export(model, tmp_path / "out", config_path)

    down = tensors["blk.0.ffn_down.weight"]
    assert down.tensor_type == gguf.GGMLQuantizationType.BF16
    expected = model.model.layers[0].mlp.down_proj.weight.detach().view(torch.int16).numpy()
    assert np.array_equal(np.asarray(down.data).view(np.int16).reshape(expected.shape), expected)
    assert tensors["blk.0.ffn_up.weight"].tensor_type == gguf.GGMLQuantizationType.F32
