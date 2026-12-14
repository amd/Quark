#
# Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import dataclasses
import math

import pytest
import torch

from quark.common.utils.testing_utils import torch_device
from quark.torch.kernel import tqt_quantize
from quark.torch.quantization.config.config import QTensorConfig, TQTSpec
from quark.torch.quantization.config.type import Dtype, QSchemeType, RoundType, ScaleType, TQTThresholdInitMeth
from quark.torch.quantization.observer.tqt_observer import TQTObserver
from quark.torch.quantization.tensor_quantize import FakeQuantizeBase

DEFAULT_QAT_INT8_PER_TENSOR_SPEC_TQT_WEIGHT = QTensorConfig(
    dtype=Dtype.int8,
    qscheme=QSchemeType.per_tensor,
    observer_cls=TQTObserver,
    symmetric=True,
    scale_type=ScaleType.float,
    round_method=RoundType.half_even,
    is_dynamic=False,
    qat_spec=TQTSpec(threshold_init_meth=TQTThresholdInitMeth._3SD),
)

DEFAULT_QAT_INT4_PER_TENSOR_SPEC_TQT_INPUT = QTensorConfig(
    dtype=Dtype.int4,
    qscheme=QSchemeType.per_tensor,
    observer_cls=TQTObserver,
    symmetric=True,
    scale_type=ScaleType.float,
    round_method=RoundType.half_even,
    is_dynamic=False,
    qat_spec=TQTSpec(threshold_init_meth=TQTThresholdInitMeth._KL_J),
)

DEFAULT_QAT_INT8_PER_TENSOR_SPEC_TQT_MAX = QTensorConfig(
    dtype=Dtype.int8,
    qscheme=QSchemeType.per_tensor,
    observer_cls=TQTObserver,
    symmetric=True,
    scale_type=ScaleType.float,
    round_method=RoundType.half_even,
    is_dynamic=False,
    qat_spec=TQTSpec(threshold_init_meth=TQTThresholdInitMeth._MAX),
)

TEST_DEVICES = ["cpu"] if torch.device(torch_device).type == "cpu" else ["cpu", torch_device]

seed = 11
torch.manual_seed(seed=seed)


def test_tqt_FakeQuantize():
    data = torch.randn((1, 3, 16, 16)).to(torch_device)
    tqt_quantizer_weight = FakeQuantizeBase.get_fake_quantize(DEFAULT_QAT_INT8_PER_TENSOR_SPEC_TQT_WEIGHT)
    tqt_quantizer_input = FakeQuantizeBase.get_fake_quantize(DEFAULT_QAT_INT4_PER_TENSOR_SPEC_TQT_INPUT)

    output1 = tqt_quantizer_weight(data)
    _ = tqt_quantizer_weight(data)
    loss = torch.nn.CrossEntropyLoss()(output1, output1)
    loss.backward()
    _ = tqt_quantizer_input(data)


def test_tqt_max_threshold_init():
    spec = DEFAULT_QAT_INT8_PER_TENSOR_SPEC_TQT_MAX
    data = torch.randn((24, 1000)).to(torch_device) * 6
    quantizer = FakeQuantizeBase.get_fake_quantize(spec).to(torch_device)
    quantizer(data)
    log_threshold = quantizer.observer._log_threshold.item()
    expected_threshold = max(data.max().item() * 128 / 127, -data.min().item())
    assert abs(log_threshold - math.log2(expected_threshold)) < 1e-5
    quantizer(data * 10)
    assert quantizer.observer._log_threshold.item() == log_threshold

    zero_quantizer = FakeQuantizeBase.get_fake_quantize(spec).to(torch_device)
    out = zero_quantizer(torch.zeros((4, 8), device=torch_device))
    assert torch.isfinite(zero_quantizer.observer._log_threshold).all()
    assert torch.equal(out, torch.zeros_like(out))


def test_tqt_max_threshold_init_does_not_clip():
    # With a threshold of 16, the int8 grid ends at 15.875 on the positive side: both logits would become 15.875.
    logits = torch.tensor([[15.85, 16.0]], device=torch_device)
    quantizer = FakeQuantizeBase.get_fake_quantize(DEFAULT_QAT_INT8_PER_TENSOR_SPEC_TQT_MAX).to(torch_device)
    out = quantizer(logits)
    assert out.argmax(dim=-1).item() == 1
    assert out.max().item() == 16.0

    # The negative side reaches -16 with a threshold of 16, so the threshold is not raised for it.
    data = torch.tensor([-16.0, 1.0], device=torch_device)
    quantizer = FakeQuantizeBase.get_fake_quantize(DEFAULT_QAT_INT8_PER_TENSOR_SPEC_TQT_MAX).to(torch_device)
    out = quantizer(data)
    assert quantizer.observer._log_threshold.item() == 4.0
    assert out[0].item() == -16.0


@pytest.mark.parametrize(
    "spec",
    [DEFAULT_QAT_INT8_PER_TENSOR_SPEC_TQT_WEIGHT, DEFAULT_QAT_INT4_PER_TENSOR_SPEC_TQT_INPUT],
    ids=["3sd_int8", "kl_j_int4"],
)
def test_tqt_bfloat16_matches_float32(spec):
    data = torch.randn((256, 256)).to(torch.bfloat16).to(torch_device)
    # The gradient reaches a bfloat16 output as bfloat16: both runs get the same representable values.
    grad_outputs = torch.randn((256, 256)).to(torch.bfloat16).float().to(torch_device)
    results = []
    for x in (data.clone(), data.float()):
        quantizer = FakeQuantizeBase.get_fake_quantize(spec).to(torch_device)
        x.requires_grad_(True)
        out = quantizer(x)
        assert out.dtype == x.dtype
        (out.float() * grad_outputs).sum().backward()
        log_threshold = quantizer.observer.log_threshold
        results.append((log_threshold.detach().clone(), out.detach().float(), x.grad.float(), log_threshold.grad))
    for bfloat16_result, float32_result in zip(*results, strict=False):
        torch.testing.assert_close(bfloat16_result, float32_result)


@pytest.mark.parametrize("device", [pytest.param(val, id=f"device:{val}") for val in TEST_DEVICES])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_tqt_quantize_half_matches_float32(dtype, device):
    data = torch.randn((256, 256)).to(dtype).to(device)
    grad_outputs = torch.randn((256, 256)).to(dtype).to(device)
    zero_point = torch.tensor([0], dtype=torch.int, device=device)
    domain = torch.tensor([128.0], device=device)
    results = []
    for x, grad in ((data.clone(), grad_outputs), (data.float(), grad_outputs.float())):
        x.requires_grad_(True)
        log_threshold = torch.nn.Parameter(torch.tensor([1.8], device=device))
        out = tqt_quantize(x, log_threshold, zero_point, domain, 8)
        assert out.dtype == x.dtype
        out.backward(grad)
        results.append((out.detach().float(), x.grad.float(), log_threshold.grad))
    for half_result, float32_result in zip(*results, strict=False):
        torch.testing.assert_close(half_result, float32_result)


@pytest.mark.parametrize("device", [pytest.param(val, id=f"device:{val}") for val in TEST_DEVICES])
def test_tqt_quantize_cast_threshold_matches_float32(device):
    # A quantized model cast with `model.to(torch.bfloat16)` has a bfloat16 threshold and domain next to float32 data.
    data = torch.randn((256, 256)).to(device)
    grad_outputs = torch.randn((256, 256)).to(device)
    zero_point = torch.tensor([0], dtype=torch.int, device=device)
    results = []
    for dtype in (torch.bfloat16, torch.float32):
        x = data.clone().requires_grad_(True)
        log_threshold = torch.nn.Parameter(torch.tensor([1.8], device=device).to(torch.bfloat16).to(dtype))
        domain = torch.tensor([128.0], device=device).to(dtype)
        out = tqt_quantize(x, log_threshold, zero_point, domain, 8)
        out.backward(grad_outputs)
        assert log_threshold.grad.dtype == dtype
        results.append((out.detach(), x.grad, log_threshold.grad.float()))
    torch.testing.assert_close(results[0][0], results[1][0])
    torch.testing.assert_close(results[0][1], results[1][1])
    # The threshold gradient reaches the bfloat16 parameter rounded to bfloat16.
    torch.testing.assert_close(results[0][2], results[1][2], rtol=1e-2, atol=1e-2)


def test_tqt_log_threshold_setter():
    observer = TQTObserver(DEFAULT_QAT_INT8_PER_TENSOR_SPEC_TQT_WEIGHT)
    observer.log_threshold = torch.tensor([2.0**-4])
    assert observer.log_threshold.item() == 3.0
    assert observer._warmup_enable.item() == 0
    scale, _ = observer._calculate_qparams()
    assert scale.item() == 2.0**-4


def test_tqt_rejects_unsigned_dtypes():
    spec = dataclasses.replace(DEFAULT_QAT_INT8_PER_TENSOR_SPEC_TQT_WEIGHT, dtype=Dtype.uint8)
    with pytest.raises(ValueError, match="unsigned"):
        FakeQuantizeBase.get_fake_quantize(spec)


if __name__ == "__main__":
    test_tqt_FakeQuantize()
