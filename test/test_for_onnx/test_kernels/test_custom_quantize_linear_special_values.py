#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""ExtendedQuantizeLinear saturates NaN, +-Inf and out-of-range values as ONNX Runtime's
QuantizeLinear does (QUARK-1598): NaN and -Inf to the lowest value, +Inf to the highest."""

import numpy as np
import onnxruntime
import pytest
from onnx import TensorProto, helper

from quark.onnx.operators.custom_ops import _COP_DOMAIN, _COP_QUANT_OP_NAME

_X = np.array([np.nan, np.inf, -np.inf, 1e20, -1e20, 3e9, -3e9, 0.4, 2.5, -2.5, 127.6], dtype=np.float32)

# ONNX type, numpy type, whether ONNX Runtime's own QuantizeLinear (opset 21) takes it.
_TYPES = {
    "int8": (TensorProto.INT8, np.int8, True),
    "uint8": (TensorProto.UINT8, np.uint8, True),
    "int16": (TensorProto.INT16, np.int16, True),
    "uint16": (TensorProto.UINT16, np.uint16, True),
    "int32": (TensorProto.INT32, np.int32, False),
    "uint32": (TensorProto.UINT32, np.uint32, False),
}


def _quantize_model(op: str, domain: str, onnx_type: int, zero_point: int):
    graph = helper.make_graph(
        [helper.make_node(op, ["x", "scale", "zero_point"], ["y"], domain=domain)],
        "quantize",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [len(_X)])],
        [helper.make_tensor_value_info("y", onnx_type, [len(_X)])],
        [
            helper.make_tensor("scale", TensorProto.FLOAT, [], [1.0]),
            helper.make_tensor("zero_point", onnx_type, [], [zero_point]),
        ],
    )
    opsets = [helper.make_opsetid("", 21), helper.make_opsetid(_COP_DOMAIN, 1)]
    return helper.make_model(graph, opset_imports=opsets, ir_version=10)


def _expected(np_type: type, zero_point: int) -> np.ndarray:
    info = np.iinfo(np_type)
    q = np.rint(_X.astype(np.float64)) + zero_point
    q = np.where(np.isnan(q), info.min, q)
    return np.clip(q, info.min, info.max).astype(np.int64)


@pytest.mark.parametrize("zero_point", [0, 3])
@pytest.mark.parametrize("type_name", list(_TYPES))
def test_extended_quantize_linear_saturates_special_values(onnx_target, type_name, zero_point):
    onnx_type, np_type, _ = _TYPES[type_name]
    session = onnx_target.session(_quantize_model(_COP_QUANT_OP_NAME, _COP_DOMAIN, onnx_type, zero_point))
    out = session.run(None, {"x": _X})[0].astype(np.int64)
    np.testing.assert_array_equal(out, _expected(np_type, zero_point))


@pytest.mark.parametrize("zero_point", [0, 3])
@pytest.mark.parametrize("type_name", [name for name, (_, _, ort) in _TYPES.items() if ort])
def test_the_expected_values_are_onnx_runtimes(type_name, zero_point):
    onnx_type, np_type, _ = _TYPES[type_name]
    model = _quantize_model("QuantizeLinear", "", onnx_type, zero_point)
    session = onnxruntime.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    out = session.run(None, {"x": _X})[0].astype(np.int64)
    np.testing.assert_array_equal(out, _expected(np_type, zero_point))
