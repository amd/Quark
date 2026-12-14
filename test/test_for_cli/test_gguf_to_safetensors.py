#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Tests for the quark-cli gguf-to-safetensors subcommand, including a real conversion of a tiny hand-built GGUF."""

import sys
from pathlib import Path

import gguf
import numpy as np
import pytest
import torch
import transformers

from quark.experimental.cli import gguf_to_safetensors
from quark.experimental.cli.main import get_cli_parser, main


def _argv(output_dir: Path, *extra: str) -> list[str]:
    return [
        "gguf-to-safetensors",
        "--model",
        "org/model-GGUF",
        "--gguf-file",
        "model.gguf",
        *extra,
        "--output-dir",
        str(output_dir),
    ]


def test_subcommand_is_registered_with_defaults(tmp_path: Path) -> None:
    args, unknown = get_cli_parser().parse_known_args(_argv(tmp_path / "model-bf16"))

    assert not unknown
    assert args.func is gguf_to_safetensors.GgufToSafetensors_CLI
    assert args.model == "org/model-GGUF"
    assert args.gguf_file == "model.gguf"
    assert args.tokenizer is None
    assert args.dequant_device == "cuda"
    assert args.dtype == "bfloat16"
    assert args.output_dir == tmp_path / "model-bf16"


def test_convert_rejects_invalid_device(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Invalid --dequant-device"):
        main(_argv(tmp_path / "model", "--dequant-device", "invalid-device"))


def test_convert_rejects_nonempty_output_directory(tmp_path: Path) -> None:
    output_dir = tmp_path / "model"
    output_dir.mkdir()
    (output_dir / "existing").write_text("do not overwrite", encoding="utf-8")

    with pytest.raises(ValueError, match="must be empty"):
        main(_argv(output_dir))


def test_transformers_gguf_classes_reports_missing_support(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "transformers", None)

    with pytest.raises(ImportError, match="transformers>=5.17"):
        gguf_to_safetensors.GgufToSafetensors_CLI._transformers_gguf_classes()


def test_enable_gguf_dequant_fallbacks_reports_missing_support(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "gguf", None)

    with pytest.raises(ImportError, match="transformers>=5.17"):
        gguf_to_safetensors.GgufToSafetensors_CLI._enable_gguf_dequant_fallbacks()


HIDDEN = 8
N_HEAD = 2
N_KV_HEAD = 2
HEAD_DIM = HIDDEN // N_HEAD
FFN = 16
CONTEXT = 32
VOCAB = ["<unk>", "<s>", "</s>", "hello", "world", "foo"]


def _permute(weights: np.ndarray, n_head: int, n_kv_head: int) -> np.ndarray:
    # Same reshape/swapaxes transformers' LlamaTensorProcessor reverses on load; applying it here
    # once, on the way in, means the reverse-permute on load reconstructs our original tensor.
    dim = weights.shape[0] // n_kv_head // 2
    w = weights.reshape(n_kv_head, dim, 2, *weights.shape[1:])
    return w.swapaxes(2, 1).reshape(weights.shape)


def _rand(rng: np.random.Generator, *shape: int) -> np.ndarray:
    return rng.standard_normal(shape).astype(np.float16)


def _write_tiny_llama_gguf(path: Path) -> dict[str, np.ndarray]:
    """Write the checkpoint and return the expected post-load HF state_dict, keyed by HF tensor name.

    Values are the exact tensors transformers should hand back after loading: pre-permute for
    attn_q/attn_k (the GGUF file stores the llama.cpp-permuted form; loading reverses it), and
    as-written for everything else.
    """
    rng = np.random.default_rng(0)
    writer = gguf.GGUFWriter(str(path), "llama")
    writer.add_name("tiny-llama-test")
    writer.add_context_length(CONTEXT)
    writer.add_embedding_length(HIDDEN)
    writer.add_block_count(1)
    writer.add_feed_forward_length(FFN)
    writer.add_head_count(N_HEAD)
    writer.add_head_count_kv(N_KV_HEAD)
    writer.add_layer_norm_rms_eps(1e-5)
    writer.add_rope_dimension_count(HEAD_DIM)
    writer.add_rope_freq_base(10000.0)
    writer.add_file_type(gguf.LlamaFileType.ALL_F32)

    writer.add_tokenizer_model("gpt2")
    writer.add_token_list(VOCAB)
    writer.add_token_scores([0.0] * len(VOCAB))
    writer.add_token_types([gguf.TokenType.CONTROL] * 3 + [gguf.TokenType.NORMAL] * 3)
    writer.add_bos_token_id(1)
    writer.add_eos_token_id(2)
    writer.add_unk_token_id(0)

    expected = {
        "model.embed_tokens.weight": _rand(rng, len(VOCAB), HIDDEN),
        "model.layers.0.input_layernorm.weight": _rand(rng, HIDDEN),
        "model.layers.0.self_attn.q_proj.weight": _rand(rng, HIDDEN, HIDDEN),
        "model.layers.0.self_attn.k_proj.weight": _rand(rng, N_KV_HEAD * HEAD_DIM, HIDDEN),
        "model.layers.0.self_attn.v_proj.weight": _rand(rng, N_KV_HEAD * HEAD_DIM, HIDDEN),
        "model.layers.0.self_attn.o_proj.weight": _rand(rng, HIDDEN, HIDDEN),
        "model.layers.0.post_attention_layernorm.weight": _rand(rng, HIDDEN),
        "model.layers.0.mlp.gate_proj.weight": _rand(rng, FFN, HIDDEN),
        "model.layers.0.mlp.up_proj.weight": _rand(rng, FFN, HIDDEN),
        "model.layers.0.mlp.down_proj.weight": _rand(rng, HIDDEN, FFN),
        "model.norm.weight": _rand(rng, HIDDEN),
    }

    writer.add_tensor("token_embd.weight", expected["model.embed_tokens.weight"])
    writer.add_tensor("blk.0.attn_norm.weight", expected["model.layers.0.input_layernorm.weight"])
    writer.add_tensor(
        "blk.0.attn_q.weight", _permute(expected["model.layers.0.self_attn.q_proj.weight"], N_HEAD, N_HEAD)
    )
    writer.add_tensor(
        "blk.0.attn_k.weight", _permute(expected["model.layers.0.self_attn.k_proj.weight"], N_HEAD, N_KV_HEAD)
    )
    writer.add_tensor("blk.0.attn_v.weight", expected["model.layers.0.self_attn.v_proj.weight"])
    writer.add_tensor("blk.0.attn_output.weight", expected["model.layers.0.self_attn.o_proj.weight"])
    writer.add_tensor("blk.0.ffn_norm.weight", expected["model.layers.0.post_attention_layernorm.weight"])
    writer.add_tensor("blk.0.ffn_gate.weight", expected["model.layers.0.mlp.gate_proj.weight"])
    writer.add_tensor("blk.0.ffn_up.weight", expected["model.layers.0.mlp.up_proj.weight"])
    writer.add_tensor("blk.0.ffn_down.weight", expected["model.layers.0.mlp.down_proj.weight"])
    writer.add_tensor("output_norm.weight", expected["model.norm.weight"])

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return expected


def _write_tiny_tokenizer(directory: Path) -> None:
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    vocab = {token: i for i, token in enumerate(VOCAB)}
    tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="<unk>"))
    fast_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token="<unk>", bos_token="<s>", eos_token="</s>"
    )
    fast_tokenizer.save_pretrained(directory)


def test_convert_dequantizes_a_minimal_real_gguf_checkpoint(tmp_path: Path) -> None:
    gguf_dir = tmp_path / "gguf-repo"
    gguf_dir.mkdir()
    expected = _write_tiny_llama_gguf(gguf_dir / "tiny.gguf")

    tokenizer_dir = tmp_path / "tokenizer"
    tokenizer_dir.mkdir()
    _write_tiny_tokenizer(tokenizer_dir)

    output_dir = tmp_path / "output"
    main(
        [
            "gguf-to-safetensors",
            "--model",
            str(gguf_dir),
            "--gguf-file",
            "tiny.gguf",
            "--tokenizer",
            str(tokenizer_dir),
            "--dequant-device",
            "cpu",
            "--output-dir",
            str(output_dir),
        ]
    )

    assert (output_dir / "config.json").is_file()
    assert (output_dir / "model.safetensors").is_file()
    assert (output_dir / "tokenizer.json").is_file()

    reloaded = transformers.AutoModelForCausalLM.from_pretrained(output_dir)
    assert reloaded.config.hidden_size == HIDDEN
    assert reloaded.config.num_hidden_layers == 1
    assert reloaded.config.vocab_size == len(VOCAB)
    assert reloaded.get_input_embeddings().weight.dtype == torch.bfloat16

    # The actual point of this test: the saved weights are the GGUF's real values, correctly
    # dequantized and reverse-permuted, not zeros/garbage/a shape-only match.
    state_dict = reloaded.state_dict()
    for name, raw_weight in expected.items():
        expected_weight = torch.from_numpy(raw_weight).to(torch.bfloat16)
        torch.testing.assert_close(
            state_dict[name], expected_weight, atol=0, rtol=0, msg=f"{name} did not round-trip exactly"
        )


def test_load_gguf_model_requires_canonical_tokenizer_files(tmp_path: Path) -> None:
    gguf_dir = tmp_path / "gguf-repo"
    gguf_dir.mkdir()
    _write_tiny_llama_gguf(gguf_dir / "tiny.gguf")

    with pytest.raises(ValueError, match="Pass --tokenizer"):
        gguf_to_safetensors.GgufToSafetensors_CLI._load_gguf_model(str(gguf_dir), "tiny.gguf", "cpu")


def test_enable_gguf_dequant_fallbacks_dequantizes_a_missing_type(monkeypatch: pytest.MonkeyPatch) -> None:
    from transformers.integrations.gguf import dequant as transformers_dequant

    # Which types transformers handles natively changes between releases (Q4_0 became native in
    # 5.19), so make the type "missing" ourselves instead of assuming one is: drop it from the
    # registry (monkeypatch restores it afterwards) and let the fallback register it again.
    quant_type = gguf.GGMLQuantizationType.Q4_0
    type_id = int(quant_type)
    for registry in (transformers_dequant.GGML_BLOCK, transformers_dequant.GGML_NAME, transformers_dequant._DEQUANT):
        monkeypatch.delitem(registry, type_id, raising=False)

    assert quant_type.name in gguf_to_safetensors.GgufToSafetensors_CLI._enable_gguf_dequant_fallbacks()

    block_elements, block_bytes = gguf.GGML_QUANT_SIZES[quant_type]
    raw = np.random.default_rng(0).standard_normal(2 * block_elements).astype(np.float32)
    blocks = gguf.quants.quantize(raw, quant_type).reshape(-1, block_bytes)
    expected = gguf.quants.dequantize(blocks, quant_type)

    result = transformers_dequant._DEQUANT[type_id](torch.from_numpy(blocks), torch.float32)

    torch.testing.assert_close(result, torch.from_numpy(expected))
