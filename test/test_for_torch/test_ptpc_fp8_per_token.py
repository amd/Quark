#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""``ptpc_fp8`` activations keep one scale per token on every LLM input layout (``QTensorConfig.per_token``)."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest
import torch
from torch import nn
from transformers import AutoModelForCausalLM, LlamaConfig

from quark.common.utils.testing_utils import torch_device
from quark.torch import LLMTemplate, ModelQuantizer, export_safetensors, import_model_from_safetensors
from quark.torch.export.nn.modules.realquantizer import DynamicScaledQuantizer
from quark.torch.quantization.config.config import FP8E4M3PerChannelSpec, QConfig, QTensorConfig
from quark.torch.quantization.tensor_quantize import FakeQuantizeBase

HIDDEN = 64
# (tokens, hidden) of routed experts, (1, seq, hidden), batches (batch, seq, hidden), MoE stage 2 (tokens, top_k, inter).
SHAPES = ((6, HIDDEN), (1, 6, HIDDEN), (2, 3, HIDDEN), (3, 2, HIDDEN))


def ptpc_input_spec() -> QTensorConfig:
    spec = LLMTemplate.get("llama").get_config(scheme="ptpc_fp8").global_quant_config.input_tensors
    assert isinstance(spec, QTensorConfig)
    return spec


def fake_quantizer(spec: QTensorConfig) -> nn.Module:
    return FakeQuantizeBase.get_fake_quantize(spec, device=torch_device)


def real_quantizer(spec: QTensorConfig) -> nn.Module:
    return DynamicScaledQuantizer(qspec=spec, device=torch.device(torch_device), float_dtype=torch.float32)


def make_quantizer(real: bool, spec: QTensorConfig) -> nn.Module:
    return real_quantizer(spec) if real else fake_quantizer(spec)


def make_tokens() -> torch.Tensor:
    tokens = torch.randn(6, HIDDEN, generator=torch.Generator().manual_seed(0)).to(torch_device)
    tokens[0] *= 1e5  # one large token must not coarsen the other tokens' scales
    return tokens


def one_by_one(quantizer: nn.Module, tokens: torch.Tensor) -> torch.Tensor:
    """Each token quantized alone as ``[1, 1, hidden]``: the per-token reference."""
    return torch.cat([quantizer(row[None, None])[0] for row in tokens])


def test_ptpc_fp8_template_marks_its_input_per_token() -> None:
    config = LLMTemplate.get("llama").get_config(scheme="ptpc_fp8").global_quant_config
    assert config.input_tensors.per_token  # type: ignore[union-attr]
    assert not config.weight.per_token  # type: ignore[union-attr]


def test_per_token_needs_a_dynamic_per_channel_spec_on_axis_1() -> None:
    assert FP8E4M3PerChannelSpec(is_dynamic=True, ch_axis=1, per_token=True).to_quantization_spec().per_token
    with pytest.raises(ValueError, match="per_token=True needs"):
        FP8E4M3PerChannelSpec(is_dynamic=False, ch_axis=1, per_token=True).to_quantization_spec()
    with pytest.raises(ValueError, match="per_token=True needs"):
        FP8E4M3PerChannelSpec(is_dynamic=True, ch_axis=0, per_token=True).to_quantization_spec()


def test_per_token_round_trips_through_the_config_dict() -> None:
    spec = ptpc_input_spec()
    assert spec.to_dict()["per_token"] is True
    assert QTensorConfig.from_dict(spec.to_dict()) == spec
    # Specs without the flag do not write the key, and configs exported before it existed read as not per token.
    plain = dataclasses.replace(spec, per_token=False)
    assert "per_token" not in plain.to_dict()
    assert QTensorConfig.from_dict(plain.to_dict()) == plain
    # The whole QConfig (what an export writes and Transformers' Quark loader reads) keeps it.
    qconfig = LLMTemplate.get("llama").get_config(scheme="ptpc_fp8")
    assert QConfig.from_dict(qconfig.to_dict()).global_quant_config.input_tensors.per_token  # type: ignore[union-attr]


@pytest.mark.parametrize("real", [False, True])
def test_per_token_quantizers_keep_one_scale_per_token_on_llm_input_shapes(real: bool) -> None:
    quantizer = make_quantizer(real, ptpc_input_spec())
    tokens = make_tokens()
    reference = one_by_one(fake_quantizer(ptpc_input_spec()), tokens)
    for shape in SHAPES:
        inputs = tokens.reshape(shape)
        quantized = quantizer(inputs)
        assert quantized.shape == inputs.shape
        torch.testing.assert_close(quantized.reshape(tokens.shape), reference, rtol=0, atol=0)
    # FP8 keeps every token within a few percent of its own range; a scale shared with the large token flushes it.
    relative = (reference[1:] - tokens[1:]).abs().amax(dim=1) / tokens[1:].abs().amax(dim=1)
    assert relative.max() < 0.07


@pytest.mark.parametrize("real", [False, True])
def test_per_channel_on_axis_1_is_unchanged_without_per_token(real: bool) -> None:
    """Without the flag, axis 1 stays the channel axis of 2D and 3D inputs (e.g. CV models)."""
    quantizer = make_quantizer(real, dataclasses.replace(ptpc_input_spec(), per_token=False))
    # [N, C, L], e.g. a Conv1d activation: one scale per channel of axis 1 over N and L.
    activations = torch.randn(2, 3, 8, generator=torch.Generator().manual_seed(1)).to(torch_device)
    activations[:, 0] *= 1e5
    expected = torch.stack([quantizer(activations[:, channel : channel + 1])[:, 0] for channel in range(3)], dim=1)
    torch.testing.assert_close(quantizer(activations), expected, rtol=0, atol=0)
    # [N, C]: one scale per column.
    tokens = make_tokens()
    expected_2d = torch.cat([quantizer(tokens[:, column : column + 1]) for column in range(HIDDEN)], dim=1)
    torch.testing.assert_close(quantizer(tokens), expected_2d, rtol=0, atol=0)


# Export and reload of a tiny Llama quantized with ``ptpc_fp8``.
def tiny_llama_config() -> LlamaConfig:
    return LlamaConfig(
        vocab_size=128,
        hidden_size=HIDDEN,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=64,
    )


def batch_logits(model: nn.Module) -> torch.Tensor:
    input_ids = torch.randint(0, 128, (2, 8), generator=torch.Generator().manual_seed(2)).to(torch_device)
    with torch.no_grad():
        return model(input_ids).logits


def single_logits(model: nn.Module) -> torch.Tensor:
    """The batch's sequences run one at a time: per token, a sequence's scales do not depend on the other one."""
    input_ids = torch.randint(0, 128, (2, 8), generator=torch.Generator().manual_seed(2)).to(torch_device)
    with torch.no_grad():
        return torch.cat([model(input_ids[i : i + 1]).logits for i in range(2)])


@pytest.fixture
def exported(tmp_path: Path) -> tuple[Path, torch.Tensor]:
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(tiny_llama_config()).eval().to(torch_device)
    quantizer = ModelQuantizer(LLMTemplate.get("llama").get_config(scheme="ptpc_fp8", exclude_layers=["lm_head"]))
    model = quantizer.freeze(quantizer.quantize_model(model))
    logits = batch_logits(model)
    torch.testing.assert_close(logits, single_logits(model), rtol=0, atol=1e-6)
    export_safetensors(model=model, output_dir=str(tmp_path), weight_format="real_quantized", pack_method="reorder")
    input_tensors = json.loads((tmp_path / "config.json").read_text())["quantization_config"]["global_quant_config"][
        "input_tensors"
    ]
    assert input_tensors["per_token"] is True
    assert (input_tensors["qscheme"], input_tensors["ch_axis"]) == ("per_channel", 1)  # what vLLM reads as ptpc
    return tmp_path, logits


@pytest.mark.parametrize("pass_model", [False, True])
def test_quark_import_keeps_ptpc_fp8_per_token(exported: tuple[Path, torch.Tensor], pass_model: bool) -> None:
    export_dir, logits = exported
    with torch.device(torch_device):
        skeleton = AutoModelForCausalLM.from_config(tiny_llama_config()) if pass_model else None
    reloaded = import_model_from_safetensors(skeleton, model_dir=str(export_dir), device=torch_device)
    assert reloaded.get_submodule("model.layers.0.mlp.down_proj").input_quantizer.qspec.per_token
    torch.testing.assert_close(batch_logits(reloaded).to(logits.dtype), logits, rtol=0, atol=1e-6)
    torch.testing.assert_close(batch_logits(reloaded), single_logits(reloaded), rtol=0, atol=1e-6)


def test_transformers_from_pretrained_keeps_ptpc_fp8_per_token(exported: tuple[Path, torch.Tensor]) -> None:
    export_dir, logits = exported
    reloaded = AutoModelForCausalLM.from_pretrained(str(export_dir)).eval().to(torch_device)
    assert reloaded.get_submodule("model.layers.0.mlp.down_proj").input_quantizer.qspec.per_token
    torch.testing.assert_close(batch_logits(reloaded).to(logits.dtype), logits, rtol=0, atol=1e-6)
    torch.testing.assert_close(batch_logits(reloaded), single_logits(reloaded), rtol=0, atol=1e-6)
