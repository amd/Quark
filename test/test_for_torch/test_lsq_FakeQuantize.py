#
# Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
import copy
from dataclasses import replace

import pytest
import torch

from quark.common.utils.testing_utils import require_torch_cuda, torch_device
from quark.torch import ModelQuantizer
from quark.torch.quantization.config.config import QConfig, QLayerConfig, QTensorConfig
from quark.torch.quantization.config.type import Dtype, QSchemeType, RoundType, ScaleType
from quark.torch.quantization.observer.lsq_observer import LSQObserver
from quark.torch.quantization.tensor_quantize import FakeQuantizeBase

DEFAULT_QAT_INT8_PER_CHANNEL_SPEC_LSQ_WEIGHT = QTensorConfig(
    dtype=Dtype.int8,
    qscheme=QSchemeType.per_channel,
    ch_axis=1,
    observer_cls=LSQObserver,
    symmetric=True,
    scale_type=ScaleType.float,
    round_method=RoundType.half_even,
    is_dynamic=False,
)

DEFAULT_QAT_INT8_PER_TENSOR_SPEC_LSQ_INPUT = QTensorConfig(
    dtype=Dtype.int8,
    qscheme=QSchemeType.per_tensor,
    observer_cls=LSQObserver,
    symmetric=True,
    scale_type=ScaleType.float,
    round_method=RoundType.half_even,
    is_dynamic=False,
)

seed = 11
torch.manual_seed(seed=seed)


def _lsq_spec(ch_axis):
    return replace(
        DEFAULT_QAT_INT8_PER_TENSOR_SPEC_LSQ_INPUT,
        qscheme=QSchemeType.per_tensor if ch_axis is None else QSchemeType.per_channel,
        ch_axis=ch_axis,
    )


@pytest.mark.parametrize("ch_axis", [None, 0, 1])
@pytest.mark.parametrize("training", [True, False])
def test_lsq_initializes_once_without_replacing_parameter(ch_axis, training):
    observer = LSQObserver(_lsq_spec(ch_axis)).train(training)
    parameter = observer.scale
    optimizer = torch.optim.SGD(observer.parameters(), lr=0.01)
    data = torch.arange(1, 13, dtype=torch.float32).reshape(3, 4)
    if not training:
        observer(data)
        # Eval observations must not consume the first training batch initialization.
        assert not observer.initialized
        observer.train()
    observer(data)
    dims = tuple(i for i in range(data.ndim) if i != ch_axis)
    expected = 2 * data.abs().mean(dim=dims) / observer.quant_max**0.5
    torch.testing.assert_close(observer.scale, expected.reshape(-1))

    observer.scale.square().sum().backward()
    optimizer.step()
    learned_scale = observer.scale.detach().clone()
    observer(10 * data)
    assert observer.scale is parameter
    assert observer.initialized
    torch.testing.assert_close(observer.scale, learned_scale)
    assert not torch.equal(learned_scale, expected.reshape(-1))


@pytest.mark.parametrize("ch_axis", [None, 0, 1])
@pytest.mark.parametrize("with_initialized_flag", [False, True])
def test_lsq_observer_checkpoint_restores_learned_scale(ch_axis, with_initialized_flag):
    observer = LSQObserver(_lsq_spec(ch_axis))
    observer(torch.ones(3, 4))
    with torch.no_grad():
        observer.scale.fill_(1.0 if with_initialized_flag else 0.125)
    state = copy.deepcopy(observer.state_dict())
    if with_initialized_flag:
        # Explicit-flag checkpoints can contain a trained scale=[1], not just legacy placeholders.
        state["initialized"] = torch.tensor([1], dtype=torch.uint8)

    restored = LSQObserver(_lsq_spec(ch_axis))
    parameter = restored.scale
    restored.load_state_dict(state)
    restored(100 * torch.ones(3, 4))
    assert restored.scale is parameter
    assert restored.initialized
    torch.testing.assert_close(restored.scale, observer.scale)
    torch.testing.assert_close(restored.zero_point, observer.zero_point)


@pytest.mark.parametrize("zero_input", [False, True])
@pytest.mark.parametrize("checkpoint_format", ["empty", "flag", "legacy"])
def test_lsq_uninitialized_checkpoint_can_still_initialize(zero_input, checkpoint_format):
    observer = LSQObserver(_lsq_spec(0))
    state = observer.state_dict()
    if checkpoint_format != "empty":
        state["scale"] = torch.ones(1)
        state["zero_point"] = torch.zeros(1, dtype=torch.int)
    if checkpoint_format == "flag":
        state["initialized"] = torch.tensor([0], dtype=torch.uint8)
    restored = LSQObserver(_lsq_spec(0))
    restored.load_state_dict(state)
    assert not restored.initialized
    restored(torch.zeros(3, 4) if zero_input else torch.ones(3, 4))
    assert restored.initialized
    assert restored.scale.shape == (3,)
    assert torch.all(restored.scale > 0)


@require_torch_cuda
@pytest.mark.parametrize("ch_axis", [None, 0])
def test_lsq_multistep_training_and_optimizer_resume(ch_axis):
    spec = _lsq_spec(ch_axis)
    quantizer = FakeQuantizeBase.get_fake_quantize(spec, device=torch_device)
    parameter = quantizer.observer.scale
    optimizer = torch.optim.SGD(quantizer.parameters(), lr=0.01, momentum=0.9)
    data = torch.linspace(-1.2, 1.4, 32, device=torch_device).reshape(4, 8)

    def step(module, opt):
        opt.zero_grad()
        # Multiple forwards must not mutate tensors retained for backward.
        loss = (module(data) + module(data * 0.7) - data).square().mean()
        loss.backward()
        assert torch.isfinite(module.observer.scale.grad).all()
        assert torch.count_nonzero(module.observer.scale.grad) > 0
        opt.step()

    for _ in range(3):
        step(quantizer, optimizer)
        assert quantizer.observer.scale is parameter

    model_state = copy.deepcopy(quantizer.state_dict())
    optimizer_state = copy.deepcopy(optimizer.state_dict())
    restored = FakeQuantizeBase.get_fake_quantize(spec, device=torch_device)
    restored_parameter = restored.observer.scale
    restored_optimizer = torch.optim.SGD(restored.parameters(), lr=0.01, momentum=0.9)
    restored.load_state_dict(model_state)
    restored_optimizer.load_state_dict(optimizer_state)
    assert restored.observer.scale is restored_parameter
    torch.testing.assert_close(restored(data), quantizer(data), rtol=0, atol=0)
    step(quantizer, optimizer)
    step(restored, restored_optimizer)
    torch.testing.assert_close(restored.observer.scale, quantizer.observer.scale, rtol=0, atol=0)


@require_torch_cuda
@pytest.mark.parametrize("ch_axis", [None, 0])
@pytest.mark.parametrize("invalid_scale", [None, 0.0, -0.1])
def test_lsq_freeze_uses_current_positive_scale(ch_axis, invalid_scale):
    quantizer = FakeQuantizeBase.get_fake_quantize(_lsq_spec(ch_axis), device=torch_device)
    optimizer = torch.optim.SGD(quantizer.parameters(), lr=0.1)
    data = torch.linspace(-1.2, 1.4, 32, device=torch_device).reshape(4, 8)
    quantizer(data)
    quantizer.disable_observer()
    quantizer(data).square().mean().backward()
    optimizer.step()
    if invalid_scale is not None:
        with torch.no_grad():
            quantizer.observer.scale.fill_(invalid_scale)

    # Freeze immediately after the optimizer update, without refreshing cached qparams.
    frozen = quantizer.to_frozen_module(frozen_params=False)
    expected = quantizer(data)
    assert torch.isfinite(expected).all()
    assert torch.all(frozen.scale > 0)
    assert not frozen.scale.requires_grad
    torch.testing.assert_close(frozen(data), expected, rtol=0, atol=0)

    state = copy.deepcopy(quantizer.state_dict())
    torch.testing.assert_close(state["scale"], frozen.scale, rtol=0, atol=0)
    # Frozen parameters must not alias the trainable observer.
    frozen_scale = frozen.scale.clone()
    with torch.no_grad():
        quantizer.observer.scale.add_(1)
    torch.testing.assert_close(frozen.scale, frozen_scale, rtol=0, atol=0)


@require_torch_cuda
@pytest.mark.parametrize("quantize_weights", [False, True])
def test_lsq_model_freeze_preserves_trained_output(quantize_weights):
    config = QConfig(global_quant_config=QLayerConfig(weight=_lsq_spec(0)))
    model = torch.nn.Sequential(torch.nn.Linear(8, 4, bias=False)).to(torch_device)
    model = ModelQuantizer(config).quantize_model(model)
    model[0].weight.requires_grad_(False)
    observer = model[0]._weight_quantizer.observer
    optimizer = torch.optim.SGD(observer.parameters(), lr=0.1)
    data = torch.linspace(-1, 1, 16, device=torch_device).reshape(2, 8)
    model(data).square().mean().backward()
    optimizer.step()
    with torch.no_grad():
        expected = model(data)
        frozen = ModelQuantizer.freeze(model.eval(), quantize=quantize_weights)
        torch.testing.assert_close(frozen(data), expected, rtol=0, atol=0)
    assert not list(frozen[0]._weight_quantizer.parameters())


def test_lsq_observer_per_channel_axis0_scale_shape():
    """LSQObserver per-channel init must honor ``ch_axis == 0``.

    Regression guard: ``if self.ch_axis:`` was falsy for ``ch_axis == 0`` (the
    standard weight output-channel axis), so per-channel LSQ initialized a scalar
    scale/zero-point instead of one per channel. The downstream ``lsq_quantize``
    kernel (gated on ``ch_axis is not None``) expects a per-channel scale.
    """
    num_channels = 4
    spec = QTensorConfig(
        dtype=Dtype.int8,
        qscheme=QSchemeType.per_channel,
        ch_axis=0,
        observer_cls=LSQObserver,
        symmetric=True,
        scale_type=ScaleType.float,
        round_method=RoundType.half_even,
        is_dynamic=False,
    )
    observer = LSQObserver(spec)
    observer.train()
    observer(torch.randn(num_channels, 8))
    # One scale/zero-point per output channel, not a per-tensor scalar.
    assert observer.scale.shape == (num_channels,)
    assert observer.zero_point.shape == (num_channels,)


@require_torch_cuda
def test_lsq_FakeQuantize():
    data = torch.randn((1, 3, 16, 16)).to(torch_device)
    lsq_quantizer_weight = FakeQuantizeBase.get_fake_quantize(
        DEFAULT_QAT_INT8_PER_CHANNEL_SPEC_LSQ_WEIGHT, device=torch_device
    )
    lsq_quantizer_input = FakeQuantizeBase.get_fake_quantize(
        DEFAULT_QAT_INT8_PER_TENSOR_SPEC_LSQ_INPUT, device=torch_device
    )

    output1 = lsq_quantizer_weight(data)
    _ = lsq_quantizer_weight(data)
    loss = torch.nn.CrossEntropyLoss()(output1, output1)
    loss.backward()
    _ = lsq_quantizer_input(data)


if __name__ == "__main__":
    test_lsq_FakeQuantize()
