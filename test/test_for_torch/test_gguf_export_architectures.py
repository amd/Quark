#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from quark.common.utils.import_utils import is_gguf_available_and_minimum_version, is_transformers_available
from quark.common.utils.testing_utils import torch_device
from quark.torch import export_gguf
from quark.torch.export.gguf_export.gguf_model_writer import LlamaModelWriter, ModelWriter

if is_gguf_available_and_minimum_version():
    from gguf import GGUFReader

if is_transformers_available():
    from transformers import LlamaConfig, LlamaForCausalLM


@pytest.mark.skipif(
    not is_transformers_available() or not is_gguf_available_and_minimum_version(),
    reason="GGUF export requires transformers and gguf.",
)
@pytest.mark.parametrize("architectures", [None, [], ["LlamaForCausalLM"]])
def test_export_gguf_handles_missing_architectures(tmp_path: Path, architectures: list[str] | None) -> None:
    """Export a real tiny Llama even when its config does not identify the writer.

    Only vocabulary loading is mocked; tensor collection, writer selection and GGUF serialization are real.

    :param pathlib.Path tmp_path: Temporary export directory.
    :param list[str] | None architectures: Missing, empty or explicit architecture metadata.
    """
    configuration = LlamaConfig(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        architectures=architectures,
    )
    with torch.device(torch_device):
        model = LlamaForCausalLM(configuration).eval()

    with (
        patch.object(LlamaModelWriter, "set_vocab"),
        patch.object(
            ModelWriter, "from_model_architecture", wraps=ModelWriter.from_model_architecture
        ) as select_writer,
    ):
        export_gguf(model, tmp_path, model_type="llama", tokenizer_path=tmp_path)

    select_writer.assert_called_once_with("LlamaForCausalLM")
    assert model.config.architectures == architectures
    tensor_names = {tensor.name for tensor in GGUFReader(tmp_path / "llama.gguf").tensors}
    assert "token_embd.weight" in tensor_names
    assert "blk.0.attn_q.weight" in tensor_names
    assert "output.weight" in tensor_names
    assert not (tmp_path / "temp_quark_export").exists()
