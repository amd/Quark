#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from contextlib import nullcontext
from unittest.mock import Mock, patch

import pytest
import torch
from torch import nn

import quark.torch.export.nn.modules.qparamslinear as _qparamslinear_module
from quark.common.utils.testing_utils import PatchEverywhere
from quark.torch.export.constants import (
    _SCALED_MM_FP8_FORMATS,
    _scaled_mm_supports_fp8_format,
    get_scaled_mm_fp8_format,
)
from quark.torch.export.nn.modules.qparamslinear import QParamsLinear
from quark.torch.quantization.config.config import QLayerConfig, QTensorConfig
from quark.torch.quantization.config.type import Dtype, QSchemeType
from quark.torch.quantization.observer.observer import PerTensorMinMaxObserver

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

FP8_PER_TENSOR_SPEC = QTensorConfig(
    dtype=Dtype.fp8_e4m3, qscheme=QSchemeType.per_tensor, observer_cls=PerTensorMinMaxObserver, is_dynamic=False
)


def _make_fp8_qparams_linear(with_bias: bool = True) -> QParamsLinear:
    """Create a QParamsLinear configured for FP8 per-tensor weight + input."""
    quantization_config = QLayerConfig(input_tensors=FP8_PER_TENSOR_SPEC, weight=FP8_PER_TENSOR_SPEC)
    float_module = nn.Linear(in_features=64, out_features=64, bias=with_bias, dtype=torch.float32).to(DEVICE)
    return QParamsLinear.from_module(
        float_module, custom_mode="fp8", pack_method=None, quant_config=quantization_config
    )


def test_scaled_mm_supports_fp8_format_unpacks_tuple_output():
    """Cover the tuple return branch in ``_scaled_mm_supports_fp8_format`` (diff-cover)."""
    device = torch.device("cuda", 0)
    gemm = torch.full((16, 16), 16.0, dtype=torch.float16)
    fp32_block = torch.ones((16, 16), dtype=torch.float32)
    scale = torch.ones(1, dtype=torch.float32)

    def fake_ones(shape, *args, **kwargs):
        if shape == 1:
            return scale
        return fp32_block

    with (
        patch("torch.cuda.device", return_value=nullcontext()),
        patch("torch.ones", side_effect=fake_ones),
        patch("torch._scaled_mm", return_value=(gemm, torch.tensor(0.0))),
        patch("torch.cuda.synchronize") as mock_sync,
    ):
        assert _scaled_mm_supports_fp8_format(device, torch.float8_e4m3fn) is True
    mock_sync.assert_called_once_with(device)


def test_get_scaled_mm_fp8_format():
    device = torch.device("cuda", 0)
    assert get_scaled_mm_fp8_format(torch.device("cpu")) is None
    cases = [
        ([True], "e4m3fn"),
        ([False, True], "e4m3fnuz"),
        ([False, False], None),
    ]
    for probe_results, expected in cases:
        _SCALED_MM_FP8_FORMATS.clear()
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.version.hip", new="6.4.0"),
            patch(
                "quark.torch.export.constants._scaled_mm_supports_fp8_format", side_effect=probe_results
            ) as mock_probe,
        ):
            assert get_scaled_mm_fp8_format(device) == expected
            assert get_scaled_mm_fp8_format(device) == expected
            assert mock_probe.call_count == len(probe_results)

    _SCALED_MM_FP8_FORMATS.clear()
    with patch("torch.cuda.is_available", return_value=False):
        assert get_scaled_mm_fp8_format(device) is None

    _SCALED_MM_FP8_FORMATS.clear()
    with patch("torch.cuda.is_available", return_value=True), patch("torch.version.hip", new=None):
        assert get_scaled_mm_fp8_format(device) is None

    _SCALED_MM_FP8_FORMATS.clear()
    with (
        patch("torch.compiler.is_compiling", return_value=True),
        patch("quark.torch.export.constants._probe_scaled_mm_fp8_format") as mock_probe,
    ):
        assert get_scaled_mm_fp8_format(device) is None
        mock_probe.assert_not_called()
        _SCALED_MM_FP8_FORMATS[0] = "e4m3fnuz"
        assert get_scaled_mm_fp8_format(device) == "e4m3fnuz"
    _SCALED_MM_FP8_FORMATS.clear()

    # The ci machine does not have the hardware to support the torch._scaled_mm function,
    # so the following functions are designed to test as many functions as possible and increase coverage
    FP8_PER_TENSOR_SPEC = QTensorConfig(
        dtype=Dtype.fp8_e4m3, qscheme=QSchemeType.per_tensor, observer_cls=PerTensorMinMaxObserver, is_dynamic=False
    )
    W_FP8_A_FP8_PER_TENSOR_CONFIG = QLayerConfig(input_tensors=FP8_PER_TENSOR_SPEC, weight=FP8_PER_TENSOR_SPEC)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float32
    float_module = nn.Linear(in_features=512, out_features=512, bias=True, dtype=dtype).to(device)
    qparam_linear = QParamsLinear.from_module(
        float_module,
        custom_mode="fp8",
        pack_method=None,
        quant_config=W_FP8_A_FP8_PER_TENSOR_CONFIG,
    )
    input = torch.randn([512, 512], dtype=dtype, device=device)

    with PatchEverywhere("get_scaled_mm_fp8_format", lambda _device: "e4m3fnuz", module_name_prefix="quark"):
        with patch("torch._scaled_mm") as mock_scaled_mm:
            output = qparam_linear(input)
            mock_scaled_mm.assert_not_called()
            assert output is not None
        #
        input = input.to(torch.float16)
        with patch("torch._scaled_mm", return_value=torch.randn(512, 512, dtype=torch.float32)) as mock_scaled_mm:
            output = qparam_linear(input)
            mock_scaled_mm.assert_called_once()
            assert output is not None
        #
        qparam_linear.bias.data = qparam_linear.bias.data.to(torch.float16)
        with patch(
            "torch._scaled_mm", return_value=(torch.randn(512, 512, dtype=torch.float32), torch.tensor(1.0))
        ) as mock_scaled_mm:
            output = qparam_linear(input)
            mock_scaled_mm.assert_called_once()
            assert output is not None
        #
        qparam_linear.bias = None
        with patch(
            "torch._scaled_mm", return_value=(torch.randn(512, 512, dtype=torch.float32), torch.tensor(1.0))
        ) as mock_scaled_mm:
            output = qparam_linear(input)
            mock_scaled_mm.assert_called_once()
            assert output is not None
        #
        qparam_linear.weight_quantizer = None
        with patch(
            "torch._scaled_mm", return_value=(torch.randn(512, 512, dtype=torch.float32), torch.tensor(1.0))
        ) as mock_scaled_mm:
            output = qparam_linear(input)
            mock_scaled_mm.assert_not_called()


# ---------------------------------------------------------------------------
# DTensor FP8 forward path
# ---------------------------------------------------------------------------


class _FakeDTensor:
    """Lightweight stand-in for DTensor that delegates to a real Tensor."""

    def __init__(self, real_tensor: torch.Tensor, device_mesh: Mock) -> None:
        self._real = real_tensor
        self.device_mesh = device_mesh
        self.device = real_tensor.device
        self.dtype = real_tensor.dtype
        self.shape = real_tensor.shape

    def view(self, *shape: int) -> torch.Tensor:
        return self._real.view(*shape)

    def __truediv__(self, other: object) -> torch.Tensor:
        return self._real / other


def test_forward_fp8_dtensor_path():
    """Cover _forward_fp8_dtensor with distribute_tensor, hip normalization, and bias addition."""
    qparams_linear = _make_fp8_qparams_linear(with_bias=True)

    input_tensor = torch.randn([64, 64], dtype=torch.float16, device=DEVICE)
    fake_dtensor_input = _FakeDTensor(input_tensor, Mock())

    qparams_linear._quant_dict = {
        "input_quantizer": qparams_linear.input_quantizer,
        "weight_quantizer": qparams_linear.weight_quantizer,
    }

    scaled_mm_output = (torch.randn(64, 64, dtype=torch.float16, device=DEVICE), torch.tensor(1.0))

    # With hip normalization + bias
    with (
        PatchEverywhere("get_scaled_mm_fp8_format", lambda _device: "e4m3fnuz", module_name_prefix="quark"),
        patch.object(_qparamslinear_module, "distribute_tensor", side_effect=lambda tensor, **kwargs: tensor),
        patch.object(
            _qparamslinear_module,
            "e4m3fn_to_e4m3fnuz",
            side_effect=lambda tensor, tensor_scale: (tensor, tensor_scale),
        ),
        patch("torch._scaled_mm", return_value=scaled_mm_output) as mock_scaled_mm,
    ):
        output = qparams_linear._forward_fp8_dtensor(
            fake_dtensor_input, qparams_linear.bias.to(torch.float16), torch.float16
        )
        mock_scaled_mm.assert_called_once()
        assert output is not None
        assert len(output) == 2

    # Without hip normalization, no bias
    qparams_linear.bias = None
    with (
        PatchEverywhere("get_scaled_mm_fp8_format", lambda _device: "e4m3fn", module_name_prefix="quark"),
        patch.object(_qparamslinear_module, "distribute_tensor", side_effect=lambda tensor, **kwargs: tensor),
        patch(
            "torch._scaled_mm", return_value=torch.randn(64, 64, dtype=torch.float16, device=DEVICE)
        ) as mock_scaled_mm,
    ):
        output = qparams_linear._forward_fp8_dtensor(fake_dtensor_input, None, torch.float16)
        mock_scaled_mm.assert_called_once()
        assert output is not None


def test_forward_fp8_dtensor_quant_dict_restoration():
    """Cover _forward_fp8_dtensor restoring quantizers from _quant_dict when they are None."""
    qparams_linear = _make_fp8_qparams_linear(with_bias=False)

    saved_input_quantizer = qparams_linear.input_quantizer
    saved_weight_quantizer = qparams_linear.weight_quantizer
    qparams_linear._quant_dict = {
        "input_quantizer": saved_input_quantizer,
        "weight_quantizer": saved_weight_quantizer,
    }
    qparams_linear.input_quantizer = None
    qparams_linear.weight_quantizer = None

    fake_dtensor_input = _FakeDTensor(torch.randn([64, 64], dtype=torch.float16, device=DEVICE), Mock())
    scaled_mm_output = (torch.randn(64, 64, dtype=torch.float16, device=DEVICE), torch.tensor(1.0))

    with (
        PatchEverywhere("get_scaled_mm_fp8_format", lambda _device: "e4m3fn", module_name_prefix="quark"),
        patch.object(_qparamslinear_module, "distribute_tensor", side_effect=lambda tensor, **kwargs: tensor),
        patch("torch._scaled_mm", return_value=scaled_mm_output),
    ):
        output = qparams_linear._forward_fp8_dtensor(fake_dtensor_input, None, torch.float16)
        assert output is not None
        assert qparams_linear.input_quantizer is saved_input_quantizer
        assert qparams_linear.weight_quantizer is saved_weight_quantizer


def test_forward_fp8_dispatches_dtensor_branch():
    """Cover _forward_fp8 dispatching to _forward_fp8_dtensor when input is DTensor."""
    qparams_linear = _make_fp8_qparams_linear(with_bias=False)
    fake_result = (torch.randn(64, 64, dtype=torch.float16, device=DEVICE), [64, 64])

    with (
        patch.object(qparams_linear, "_forward_fp8_dtensor", return_value=fake_result) as mock_dtensor_forward,
        patch.object(qparams_linear, "_prepare_fp8_bias", return_value=None),
        patch.object(qparams_linear, "can_use_fp8_kernel", return_value=True),
        patch.object(_qparamslinear_module, "DTensor", _FakeDTensor),
    ):
        fake_input = _FakeDTensor(torch.randn(64, 64, dtype=torch.float16, device=DEVICE), Mock())
        output = qparams_linear(fake_input)
        mock_dtensor_forward.assert_called_once()
        assert output is not None


def test_can_use_fp8_kernel_skips_probe_for_non_fp8_layers():
    qparams_linear = _make_fp8_qparams_linear(with_bias=False)
    qparams_linear.weight_quantizer = None
    input_tensor = torch.randn(4, 64, dtype=torch.float16, device=DEVICE)

    mock_format = Mock(return_value="e4m3fn")
    with PatchEverywhere("get_scaled_mm_fp8_format", mock_format, module_name_prefix="quark"):
        assert not qparams_linear.can_use_fp8_kernel(input_tensor)
    mock_format.assert_not_called()


@pytest.mark.parametrize(
    "input_shape,input_dtype,with_bias,move_weight_to_meta",
    [
        ((4, 8), torch.float16, False, False),
        ((4, 64), torch.float32, True, False),
        ((4, 64), torch.float16, False, True),
    ],
)
def test_can_use_fp8_kernel_rejects_unsupported_scaled_mm_inputs(
    input_shape: tuple[int, int],
    input_dtype: torch.dtype,
    with_bias: bool,
    move_weight_to_meta: bool,
):
    qparams_linear = _make_fp8_qparams_linear(with_bias=with_bias)
    input_tensor = torch.randn(input_shape, dtype=input_dtype, device=DEVICE)
    if move_weight_to_meta:
        qparams_linear.weight = nn.Parameter(qparams_linear.weight.to("meta"))

    mock_format = Mock(return_value="e4m3fnuz")
    with PatchEverywhere("get_scaled_mm_fp8_format", mock_format, module_name_prefix="quark"):
        assert not qparams_linear.can_use_fp8_kernel(input_tensor)
    mock_format.assert_not_called()
