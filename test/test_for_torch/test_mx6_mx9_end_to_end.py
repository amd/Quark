#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""End-to-end tests for MX6/MX9 packed export: quantize, export, reload and evaluate."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from quark.common.utils.testing_utils import slow_test, torch_device
from quark.torch import LLMTemplate, ModelQuantizer, export_safetensors, import_model_from_safetensors
from quark.torch.quantization import MX6Spec, MX9Spec
from quark.torch.quantization.config.config import QConfig, QLayerConfig

MODEL_ID = "facebook/opt-125m"
SPECS = {"mx6": MX6Spec, "mx9": MX9Spec}
BYTES_PER_BLOCK = {"mx6": 12, "mx9": 18}
REPO_ROOT = Path(__file__).resolve().parents[2]
RESNET_EXAMPLE = REPO_ROOT / "examples" / "torch" / "vision" / "mx6_mx9" / "quantize_resnet18_mx.py"

EVAL_TEXT = (
    "The history of the printing press begins in the fifteenth century, when movable type made it possible to "
    "produce books far more quickly than scribes could copy them by hand. Within a few decades, printing shops "
    "had opened in many European cities, and the price of books fell sharply. Scholars could compare identical "
    "copies of a text, which encouraged the careful correction of errors and the spread of new ideas. Pamphlets, "
    "newspapers and maps followed, and literacy slowly increased as reading material became part of daily life. "
    "Historians often describe this period as a turning point, because the rapid exchange of information changed "
    "science, religion and politics. Later inventions such as the steam-powered press and the rotary press "
    "increased production again, allowing newspapers to print hundreds of thousands of copies every day. Today, "
    "digital publishing continues the same story, making it possible to share a document with readers around the "
    "world in a few seconds."
)


def perplexity(model: torch.nn.Module, input_ids: torch.Tensor) -> float:
    with torch.no_grad():
        loss = model(input_ids, labels=input_ids).loss
    return float(torch.exp(loss).item())


def build_quant_config(quant_scheme: str, weight_only: bool) -> QConfig:
    if weight_only:
        spec = SPECS[quant_scheme](ch_axis=-1, block_size=16).to_quantization_spec()
        return QConfig(global_quant_config=QLayerConfig(weight=spec), exclude=["lm_head"])
    template = LLMTemplate.get(AutoConfig.from_pretrained(MODEL_ID).model_type)
    return template.get_config(scheme=quant_scheme, exclude_layers=["lm_head"])


@pytest.mark.parametrize("weight_only", [True, False], ids=["weight_only", "weight_and_activation"])
@pytest.mark.parametrize("quant_scheme", ["mx6", "mx9"])
def test_mx6_mx9_llm_export_reload_end_to_end(quant_scheme: str, weight_only: bool) -> None:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    input_ids = tokenizer(EVAL_TEXT, return_tensors="pt").input_ids.to(torch_device)

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32).to(torch_device).eval()
    float_ppl = perplexity(model, input_ids)

    quantizer = ModelQuantizer(build_quant_config(quant_scheme, weight_only))
    quant_model = quantizer.quantize_model(model, DataLoader(input_ids))
    quant_model = quantizer.freeze(quant_model)
    quant_ppl = perplexity(quant_model, input_ids)
    with torch.no_grad():
        ref_logits = quant_model(input_ids).logits

    with tempfile.TemporaryDirectory() as tmpdir:
        export_safetensors(model=quant_model, output_dir=tmpdir, weight_format="real_quantized", pack_method="reorder")

        k_proj = quant_model.model.decoder.layers[0].self_attn.k_proj
        with safe_open(Path(tmpdir, "model.safetensors"), framework="pt") as f:
            packed = f.get_tensor("model.decoder.layers.0.self_attn.k_proj.weight")
        assert packed.dtype == torch.uint8
        assert tuple(packed.shape) == (k_proj.out_features, k_proj.in_features // 16 * BYTES_PER_BLOCK[quant_scheme])

        for device in ["meta", torch_device]:
            with torch.device(device):
                original_model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(MODEL_ID))
            reloaded = import_model_from_safetensors(original_model, model_dir=tmpdir, multi_device=False)
            reloaded = reloaded.to(torch_device).eval()

            with torch.no_grad():
                logits = reloaded(input_ids).logits
            torch.testing.assert_close(logits, ref_logits, rtol=1e-4, atol=1e-4)
            assert perplexity(reloaded, input_ids) == pytest.approx(quant_ppl, rel=1e-4)

    # Measured on MI300X: MX6 <= 1.025x and MX9 <= 1.0011x of the float perplexity.
    max_ppl_ratio = {"mx6": 1.05, "mx9": 1.005}[quant_scheme]
    assert quant_ppl < float_ppl * max_ppl_ratio, (
        f"{quant_scheme}: float ppl {float_ppl:.3f}, quant ppl {quant_ppl:.3f}"
    )


@slow_test
@pytest.mark.skipif(
    "QUARK_IMAGENET_DIR" not in os.environ, reason="Set QUARK_IMAGENET_DIR to an ImageNet root containing `val/`."
)
@pytest.mark.parametrize("quant_scheme", ["mx6", "mx9"])
def test_resnet18_mx6_mx9_imagenet_end_to_end(quant_scheme: str) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        output_json = Path(tmpdir, "metrics.json")
        cmd = [
            sys.executable,
            str(RESNET_EXAMPLE),
            "--data_dir",
            os.environ["QUARK_IMAGENET_DIR"],
            "--quant_scheme",
            quant_scheme,
            "--eval_samples",
            "5000",
            "--export_dir",
            str(Path(tmpdir, "export")),
            "--output_json",
            str(output_json),
            "--device",
            str(torch_device),
        ]
        if "QUARK_RESNET18_CHECKPOINT" in os.environ:
            cmd += ["--pretrained", os.environ["QUARK_RESNET18_CHECKPOINT"]]
        subprocess.run(cmd, check=True)
        metrics = json.loads(output_json.read_text())

    assert metrics["export"]["fc_packed_dtype"] == "torch.uint8"
    assert metrics["export"]["state_dict_bit_exact"]
    assert metrics["export"]["fc_dequantized_bit_exact"]
    assert metrics["reloaded"] == metrics["ptq"]
    max_top1_drop = {"mx6": 1.5, "mx9": 0.3}[quant_scheme]
    assert metrics["fp32"]["top1"] - metrics["ptq"]["top1"] < max_top1_drop
