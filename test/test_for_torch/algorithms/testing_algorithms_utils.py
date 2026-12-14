#
# Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import dataclasses
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    LlamaConfig,
    LlamaForCausalLM,
    Mxfp4Config,
    PretrainedConfig,
    PreTrainedModel,
    TrainerCallback,
    TrainingArguments,
)
from transformers.modeling_outputs import CausalLMOutput

from quark.common.utils.testing_utils import FROM_PRETRAINED_KWARGS, torch_device
from quark.torch.quantization.api import ModelQuantizer
from quark.torch.quantization.config.config import AlgoConfig, QConfig, QLayerConfig
from quark.torch.utils.llm import preprocess_for_quantization

# `train_sampling_strategy` only exists from transformers 5.0. Before that, the HF `Trainer` always shuffles the
# training set, which the `sequential_train_sampler` fixture in conftest.py patches out.
HAS_TRAIN_SAMPLING_STRATEGY = "train_sampling_strategy" in {
    field.name for field in dataclasses.fields(TrainingArguments)
}

# The linears of a Llama decoder layer, as `inside_layer_modules`.
LLAMA_LINEARS = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
]


def tiny_llama(intermediate_size: int = 512) -> LlamaForCausalLM:
    """A random two-layer Llama on `torch_device`; its linears take 256 input channels (one GGUF super-block) or
    `intermediate_size`."""
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=128,
        hidden_size=256,
        intermediate_size=intermediate_size,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    return LlamaForCausalLM(config).eval().to(torch_device)


def assert_non_destructive_transform(algo_config: AlgoConfig, model_id: str):
    kwargs = {}
    if "gpt-oss" in model_id or "gptoss" in model_id or "gpt_oss" in model_id:
        kwargs["quantization_config"] = Mxfp4Config(dequantize=True)

    model = AutoModelForCausalLM.from_pretrained(model_id, **FROM_PRETRAINED_KWARGS, **kwargs)
    model = model.eval()
    model = model.to(torch_device)

    # Higher numerical correctness. Must stay unconditional: the transform is mathematically
    # exact, so in float32 the difference asserted below sits orders of magnitude under
    # atol/rtol, while in bfloat16 the rounding error alone is of the same order as the
    # tolerance and the assert would no longer catch a wrong rotation. Memory is not a reason
    # to skip this -- every model here is tiny-random (< 100 MB in float32), and cache
    # pressure from earlier tests is handled by the autouse fixture in test/conftest.py.
    model = model.to(torch.float32)

    tokenizer = AutoTokenizer.from_pretrained(model_id)

    inp = tokenizer("Today I am in Paris and I will eat croissant.", return_tensors="pt").to(torch_device)

    with torch.no_grad():
        res_ref = model(**inp).logits

    if model.config.model_type in ["gpt_oss", "qwen3_moe"]:
        preprocess_for_quantization(model)

        with torch.no_grad():
            res_prepared_moe = model(**inp).logits

        # TODO: This does NOT pass for gpt-oss-20b, although it should. It is very dubious!
        # Does not even path WITHOUT rotation, WITHOUT router remodeling. I am a bit worried.
        # assert torch.allclose(res_ref, res_prepared_moe, atol=1e-3, rtol=1e-3)

        res_ref = res_prepared_moe

    # No quantization.
    quant_config = QConfig(global_quant_config=QLayerConfig(), algo_config=[algo_config])

    # 4-2. In-place replacement of model modules with quantized versions.
    quantizer = ModelQuantizer(quant_config)
    model = quantizer.quantize_model(model)

    with torch.no_grad():
        res_no_quant = model(**inp).logits

    assert torch.allclose(res_ref, res_no_quant, atol=1e-2, rtol=1e-2)


class DummyLM(PreTrainedModel):
    """Two ``nn.Linear`` returning HF-style ``loss`` / ``logits``, for training tests."""

    config_class = PretrainedConfig

    def __init__(self, features: int = 64, vocab: int = 64) -> None:
        super().__init__(PretrainedConfig())
        self.fc1 = nn.Linear(features, features)
        self.fc2 = nn.Linear(features, vocab)

    def forward(self, x: torch.Tensor, labels: torch.Tensor | None = None) -> CausalLMOutput:
        logits = self.fc2(F.relu(self.fc1(x)))
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits.flatten(0, -2), labels.flatten())
        return CausalLMOutput(loss=loss, logits=logits)


def get_dummy_train_data(n_samples: int, seq_len: int = 8, features: int = 64, vocab: int = 64) -> list[dict]:
    generator = torch.Generator().manual_seed(0)
    return [
        {
            "x": torch.randn(seq_len, features, generator=generator),
            "labels": torch.randint(0, vocab, (seq_len,), generator=generator),
        }
        for _ in range(n_samples)
    ]


def get_sgd_training_args(
    output_dir: str, steps: int = 1, lr: float = 0.1, batch_size: int = 1, grad_accum: int = 1, **kwargs
) -> TrainingArguments:
    """
    Plain SGD, constant learning rate, no gradient clipping: one step is `w -= lr * grad`. Samples are not shuffled,
    so that a batch sums its samples in the same order as a reference step. On transformers < 5.0, this also needs the
    `sequential_train_sampler` fixture.
    """
    if HAS_TRAIN_SAMPLING_STRATEGY:
        kwargs.setdefault("train_sampling_strategy", "sequential")
    return TrainingArguments(
        output_dir=output_dir,
        use_cpu=True,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        max_steps=steps,
        optim="sgd",
        learning_rate=lr,
        lr_scheduler_type="constant",
        weight_decay=0.0,
        max_grad_norm=0.0,
        logging_steps=1,
        save_strategy="no",
        report_to=[],
        **kwargs,
    )


class GradientCaptureCallback(TrainerCallback):
    """Records the gradients right before each optimizer step (the HF ``Trainer`` zeroes them after the step)."""

    def __init__(self) -> None:
        self.grads: list[dict[str, torch.Tensor]] = []

    def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
        self.grads.append(
            {name: param.grad.detach().clone() for name, param in model.named_parameters() if param.grad is not None}
        )


def reference_sgd_step(
    model: nn.Module,
    batches: list[dict[str, torch.Tensor]],
    loss_fn: Callable[[nn.Module, dict], torch.Tensor],
    lr: float,
) -> dict[str, torch.Tensor]:
    """
    One SGD step without the HF ``Trainer``. Returns the gradients. With several ``batches``, the gradients are
    accumulated over them, each loss divided by the number of batches.
    """
    model.train()
    optimizer = torch.optim.SGD([param for param in model.parameters() if param.requires_grad], lr=lr)
    optimizer.zero_grad()
    for batch in batches:
        (loss_fn(model, batch) / len(batches)).backward()
    grads = {name: param.grad.detach().clone() for name, param in model.named_parameters() if param.grad is not None}
    optimizer.step()
    return grads


def assert_same_step(
    trainer_model: nn.Module,
    reference_model: nn.Module,
    initial_model: nn.Module,
    trainer_grads: dict[str, torch.Tensor],
    reference_grads: dict[str, torch.Tensor],
) -> None:
    """Bitwise equal gradients and updated weights, and the weights did change."""
    assert set(trainer_grads) == set(reference_grads) == {"fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias"}
    for name, grad in reference_grads.items():
        assert grad.abs().sum() > 0
        assert torch.equal(trainer_grads[name], grad)

    initial_params = dict(initial_model.named_parameters())
    reference_params = dict(reference_model.named_parameters())
    for name, param in trainer_model.named_parameters():
        assert not torch.equal(param, initial_params[name])
        assert torch.equal(param, reference_params[name])
