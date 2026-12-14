#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
import copy
import inspect
import logging
from tempfile import TemporaryDirectory

import pytest
import torch
import torch.nn as nn
from testing_algorithms_utils import (
    DummyLM,
    GradientCaptureCallback,
    assert_same_step,
    get_dummy_train_data,
    get_sgd_training_args,
    reference_sgd_step,
)
from transformers import Trainer, default_data_collator

from quark.torch import ModelQuantizer, export_safetensors, import_model_from_safetensors
from quark.torch.quantization import QConfig, QLayerConfig, Uint4PerGroupSpec
from quark.torch.quantization.nn.modules import QuantLinear
from quark.torch.quantization.tensor_quantize import FakeQuantizeBase
from quark.torch.training import QATTrainer

pytestmark = pytest.mark.usefixtures("sequential_train_sampler")


def get_quant_config() -> QConfig:
    weight_spec = Uint4PerGroupSpec(ch_axis=1, group_size=32, symmetric=False).to_quantization_spec()
    return QConfig(global_quant_config=QLayerConfig(weight=weight_spec))


def get_quantized_model() -> nn.Module:
    torch.manual_seed(0)
    model = ModelQuantizer(get_quant_config()).quantize_model(DummyLM())
    assert isinstance(model.fc1, QuantLinear) and isinstance(model.fc2, QuantLinear)
    return model


def model_loss(model: nn.Module, batch: dict) -> torch.Tensor:
    return model(**batch).loss


def train(model: nn.Module, train_data: list[dict], steps: int, lr: float = 0.1, **args_kwargs) -> QATTrainer:
    with TemporaryDirectory() as tmpdir:
        trainer = QATTrainer(
            model=model,
            args=get_sgd_training_args(tmpdir, steps=steps, lr=lr, **args_kwargs),
            train_dataset=train_data,
            data_collator=default_data_collator,
        )

        # Make sure QDQ is enabled during training.
        for module in model.modules():
            if isinstance(module, FakeQuantizeBase):
                assert module.is_fake_quant_enabled

        trainer.train()

    model.eval()
    return trainer


@pytest.mark.parametrize("batch_size", [1, 4])
def test_qat_step_matches_reference(batch_size: int):
    # One `QATTrainer` step gives the same gradients and updated weights as a plain PyTorch SGD step.
    train_data = get_dummy_train_data(n_samples=batch_size)
    model = get_quantized_model()
    initial_model = copy.deepcopy(model)
    reference_model = copy.deepcopy(model)

    batch = default_data_collator(train_data)
    reference_grads = reference_sgd_step(reference_model, [batch], model_loss, lr=0.1)

    capture = GradientCaptureCallback()
    with TemporaryDirectory() as tmpdir:
        trainer = QATTrainer(
            model=model,
            args=get_sgd_training_args(tmpdir, steps=1, lr=0.1, batch_size=batch_size),
            train_dataset=train_data,
            data_collator=default_data_collator,
            callbacks=[capture],
        )
        trainer.train()

    assert len(capture.grads) == 1
    assert_same_step(model, reference_model, initial_model, capture.grads[0], reference_grads)


def test_qat_training_and_export():
    train_data = get_dummy_train_data(n_samples=4)
    batch = default_data_collator(train_data)
    quantizer = ModelQuantizer(get_quant_config())
    torch.manual_seed(0)
    model = quantizer.quantize_model(DummyLM())

    with torch.no_grad():
        notrain_loss = model_loss(model, batch).item()
    train(model, train_data, steps=20, batch_size=4)
    with torch.no_grad():
        train_loss = model_loss(model, batch).item()
    assert train_loss < notrain_loss * 0.8

    # The scales and zero points are not trained.
    model = quantizer.freeze(model)
    with torch.no_grad():
        ref_outputs = model(**batch).logits

    with torch.no_grad(), TemporaryDirectory() as tmpdir:
        export_safetensors(model=model, output_dir=tmpdir, weight_format="real_quantized", pack_method="reorder")
        reloaded = import_model_from_safetensors(DummyLM(), model_dir=tmpdir, multi_device=False).eval()
        outputs = reloaded(**batch).logits

    torch.testing.assert_close(ref_outputs, outputs, atol=1e-5, rtol=1e-5)


def test_freeze_before_training_warns(caplog):
    quantizer = ModelQuantizer(get_quant_config())
    model = quantizer.freeze(quantizer.quantize_model(DummyLM()))
    for param in model.parameters():
        param.requires_grad_(True)

    with caplog.at_level(logging.WARNING), TemporaryDirectory() as tmpdir:
        QATTrainer(model=model, args=get_sgd_training_args(tmpdir))
    assert "frozen weight quantizer" in caplog.text


def test_positional_arguments_raise():
    with TemporaryDirectory() as tmpdir, pytest.raises(TypeError, match="positional"):
        QATTrainer(get_quantized_model(), get_sgd_training_args(tmpdir))


def test_arguments_match_hf_trainer():
    # `QATTrainer` lists the arguments of `transformers.Trainer` explicitly, so this fails when HF changes them.
    hf_params = list(inspect.signature(Trainer.__init__).parameters.values())[1:]
    params = list(inspect.signature(QATTrainer.__init__).parameters.values())[1:]
    assert [(p.name, p.default) for p in params] == [(p.name, p.default) for p in hf_params]
    assert all(p.kind == inspect.Parameter.KEYWORD_ONLY for p in params)
