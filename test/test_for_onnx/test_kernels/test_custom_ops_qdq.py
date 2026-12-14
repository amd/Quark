#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""ExtendedQuantizeLinear followed by ExtendedDequantizeLinear, per tensor and per channel:
y = (Q(x / scale + zero_point) - zero_point) * scale, where Q rounds half to even, to the type's
range for the integer types and to its precision for bfloat16."""

import numpy as np
import pytest
from onnx import TensorProto, helper

from quark.onnx.operators.custom_ops import _COP_DEQUANT_OP_NAME, _COP_DOMAIN, _COP_QUANT_OP_NAME

_SHAPE = (2, 4, 6)
_AXIS = 1  # the channel axis of the per-channel cases

_INT_TYPES = {
    "int8": (TensorProto.INT8, np.int8),
    "uint8": (TensorProto.UINT8, np.uint8),
    "int16": (TensorProto.INT16, np.int16),
    "uint16": (TensorProto.UINT16, np.uint16),
}


def _qparams(per_channel: bool) -> tuple[np.ndarray, np.ndarray]:
    """Scale and zero point, as 1-D arrays broadcastable along _AXIS (one element per tensor)."""
    if per_channel:
        return np.array([0.5, 0.125, 2.0, 0.03], dtype=np.float32), np.array([0, 1, 2, 3])
    return np.array([0.07], dtype=np.float32), np.array([3])


def _broadcast(values: np.ndarray) -> np.ndarray:
    return values.reshape([-1 if dim == _AXIS else 1 for dim in range(len(_SHAPE))])


def _qdq_model(quant_type: int, scale: np.ndarray, zero_point: np.ndarray, per_channel: bool):
    shape = [len(scale)] if per_channel else []
    attributes = {"axis": _AXIS} if per_channel else {}
    graph = helper.make_graph(
        [
            helper.make_node(_COP_QUANT_OP_NAME, ["x", "scale", "zero_point"], ["q"], domain=_COP_DOMAIN, **attributes),
            helper.make_node(
                _COP_DEQUANT_OP_NAME, ["q", "scale", "zero_point"], ["y"], domain=_COP_DOMAIN, **attributes
            ),
        ],
        "qdq",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, _SHAPE)],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, _SHAPE)],
        [
            helper.make_tensor("scale", TensorProto.FLOAT, shape, scale.tolist()),
            helper.make_tensor("zero_point", quant_type, shape, zero_point.tolist()),
        ],
    )
    opsets = [helper.make_opsetid("", 21), helper.make_opsetid(_COP_DOMAIN, 1)]
    return helper.make_model(graph, opset_imports=opsets, ir_version=10)


def _to_bfloat16(values: np.ndarray) -> np.ndarray:
    """Round float32 values to the nearest bfloat16, ties to even, kept as float32."""
    bits = values.astype(np.float32).view(np.uint32).astype(np.uint64)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return bits.astype(np.uint32).view(np.float32)


@pytest.mark.parametrize("per_channel", [False, True], ids=["per_tensor", "per_channel"])
@pytest.mark.parametrize("type_name", list(_INT_TYPES))
def test_qdq_integer_types(onnx_target, type_name, per_channel):
    """Each x is built as (k + f - zero_point) * scale with an integer k and 0.1 <= |f| <= 0.4, away
    from a rounding tie, so x quantizes to k, saturated to the type's range."""
    quant_type, np_type = _INT_TYPES[type_name]
    info = np.iinfo(np_type)
    scale, zero_point = _qparams(per_channel)
    rng = np.random.default_rng(0)
    k = rng.integers(int(info.min) - 3, int(info.max) + 4, size=_SHAPE)
    f = rng.uniform(0.1, 0.4, size=_SHAPE) * rng.choice([-1, 1], size=_SHAPE)
    x = ((k + f - _broadcast(zero_point)) * _broadcast(scale)).astype(np.float32)

    y = onnx_target.session(_qdq_model(quant_type, scale, zero_point, per_channel)).run(None, {"x": x})[0]

    expected = (np.clip(k, info.min, info.max) - _broadcast(zero_point)) * _broadcast(scale).astype(np.float64)
    np.testing.assert_allclose(y, expected, rtol=1e-6)


def test_qdq_float16_is_a_cast(onnx_cpu):
    """On the CPU, float16 QDQ is ONNX Runtime's Cast (USE_NATIVE_OP_CAST), which takes no scale or
    zero point: Quark quantizes to float16 with a scale of 1."""
    x = (np.random.default_rng(0).standard_normal(_SHAPE) * 4).astype(np.float32)
    scale, zero_point = np.array([1.0], dtype=np.float32), np.array([0.0])

    y = onnx_cpu.session(_qdq_model(TensorProto.FLOAT16, scale, zero_point, False)).run(None, {"x": x})[0]

    np.testing.assert_array_equal(y, x.astype(np.float16).astype(np.float32))


@pytest.mark.parametrize("sign", ["positive", "negative"])
@pytest.mark.parametrize("per_channel", [False, True], ids=["per_tensor", "per_channel"])
def test_qdq_bfloat16(onnx_cpu, per_channel, sign):
    """On the CPU kernel only: the GPU library implements QDQ for the integer types. Negative values
    round away from zero as positive ones do (QUARK-1701)."""
    scale, _ = _qparams(per_channel)
    zero_point = np.zeros_like(scale)
    x = np.abs(np.random.default_rng(0).standard_normal(_SHAPE) * 4).astype(np.float32)
    x = x if sign == "positive" else -x

    y = onnx_cpu.session(_qdq_model(TensorProto.BFLOAT16, scale, zero_point, per_channel)).run(None, {"x": x})[0]

    np.testing.assert_allclose(y, _to_bfloat16(x / _broadcast(scale)) * _broadcast(scale), rtol=1e-6)
