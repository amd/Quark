#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Microsoft Olive's QuarkQuantization pass, run as Olive runs it, on whatever device the job has.
It runs in the Linux torch unit-test jobs and in every job of the kernel workflow, which runs the
test_integrations folders: Linux CPU, ROCm and CUDA, Windows CPU, CUDA and ROCm (including a Strix Halo).

Olive is how Quark is driven on Windows (e.g. Olive's flow for Radeon GPUs). The model is a tiny
randomly initialised Llama and the calibration data is random tokens, so nothing is downloaded and
the pass takes seconds. Olive's latest release (olive-ai 0.13.0) calls the Quark 0.11 API and
fails with Quark >= 0.12, so test/requirements.txt installs an Olive main commit; Olive is being
fixed upstream to require and test amd-quark 0.13, with a release requested:
https://github.com/microsoft/Olive/pull/2793 (QUARK-1695).
"""

import json
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from torch.utils.data import DataLoader
from transformers import LlamaConfig, LlamaForCausalLM

# test/requirements.txt does not install Olive while https://github.com/microsoft/Olive is unreachable.
pytest.importorskip("olive", reason="olive-ai is not installed")

# Every linear layer's input width is a multiple of the 128-wide quantization group.
_CONFIG = LlamaConfig(
    vocab_size=256,
    hidden_size=256,
    intermediate_size=512,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
)
_LINEARS = {  # name in a decoder layer: input width
    "self_attn.q_proj": 256,
    "self_attn.k_proj": 256,
    "self_attn.v_proj": 256,
    "self_attn.o_proj": 256,
    "mlp.gate_proj": 256,
    "mlp.up_proj": 256,
    "mlp.down_proj": 512,
}


def _save_tiny_llama(path: Path) -> None:
    """A tiny random Llama with a word-level tokenizer, saved like a Hugging Face checkpoint."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    LlamaForCausalLM(_CONFIG).save_pretrained(path)
    special = ["<unk>", "<s>", "</s>"]  # ids 0, 1, 2: LlamaConfig's default bos / eos ids
    words = [f"w{i}" for i in range(_CONFIG.vocab_size - len(special))]
    backend = Tokenizer(models.WordLevel({token: i for i, token in enumerate(special + words)}, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>", bos_token="<s>", eos_token="</s>")
    tokenizer.save_pretrained(path)


def test_olive_quark_quantization_pass(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """AWQ ``uint4_wo_128`` through Olive's pass, exported in Hugging Face format: every decoder linear layer
    comes out as packed uint4 with a scale and zero point per 128 inputs, and the rest stays as it was."""
    from olive.model import HfModelHandler
    from olive.passes.olive_pass import create_pass_from_dict
    from olive.passes.quark_quantizer.quark_quantization import QuarkQuantization

    import quark.torch.utils.llm.data_preparation as data_preparation

    torch.manual_seed(0)
    model_dir = tmp_path / "tiny-llama"
    _save_tiny_llama(model_dir)

    # The pass's calibration set (pileval_for_awq_benchmark) is downloaded by this loader: give it random tokens.
    # Only the download is replaced; get_calib_dataloader, which the pass calls, runs as is.
    def random_calibration(dataset_name, *, tokenizer, batch_size, num_calib_data, seqlen, device):  # type: ignore[no-untyped-def]
        batches = [torch.randint(0, len(tokenizer), (batch_size, seqlen), device=device) for _ in range(num_calib_data)]
        return DataLoader(batches, batch_size=None)

    monkeypatch.setattr(data_preparation, "get_calib_dataloader_for_benchmark", random_calibration)
    # The pass sets this on Windows (no Triton); set it here so the test restores it afterwards.
    monkeypatch.setenv("TORCHDYNAMO_DISABLE", "1")

    olive_pass = create_pass_from_dict(
        QuarkQuantization,
        {"quant_scheme": "uint4_wo_128", "quant_algo": "awq", "num_calib_data": 2, "seq_len": 64},
        disable_search=True,
    )
    output_dir = Path(olive_pass.run(HfModelHandler(model_path=str(model_dir)), str(tmp_path / "quantized")).model_path)

    quantization_config = json.loads((output_dir / "config.json").read_text())["quantization_config"]
    assert [algo["name"] for algo in quantization_config["algo_config"]] == ["awq"]
    assert (output_dir / "tokenizer.json").exists()
    with safe_open(str(output_dir / "model.safetensors"), "pt") as exported:
        for layer in range(_CONFIG.num_hidden_layers):
            for name, inputs in _LINEARS.items():
                prefix = f"model.layers.{layer}.{name}"
                assert exported.get_tensor(f"{prefix}.weight").dtype == torch.int32, f"{prefix} is not packed"
                assert exported.get_tensor(f"{prefix}.weight_scale").shape[0] == inputs // 128
                assert exported.get_tensor(f"{prefix}.weight_zero_point").shape[0] == inputs // 128
        assert exported.get_tensor("lm_head.weight").dtype == torch.bfloat16  # not quantized by the scheme
