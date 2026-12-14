#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""ExtendedInstanceNormalization normalizes each channel of each sample over its spatial dimensions,
y = (x - mean) / sqrt(variance + epsilon) * gamma + beta, computing in bfloat16. The custom-op
library implements it on the CPU only, for float32 inputs."""

import numpy as np
import pytest
from onnx import TensorProto, helper

from quark.onnx.operators.custom_ops import _COP_DOMAIN, _COP_IN_OP_NAME

_SHAPE = (2, 3, 4, 5)
# Exact in bfloat16, so the kernel's cast of gamma and beta changes nothing.
_GAMMA = np.array([1.0, 2.0, 0.5], dtype=np.float32)
_BETA = np.array([0.0, 0.5, -1.0], dtype=np.float32)


def _instance_norm_model(epsilon: float | None):
    attributes = {} if epsilon is None else {"epsilon": epsilon}
    graph = helper.make_graph(
        [helper.make_node(_COP_IN_OP_NAME, ["x", "gamma", "beta"], ["y"], domain=_COP_DOMAIN, **attributes)],
        "instance_norm",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, _SHAPE)],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, _SHAPE)],
        [
            helper.make_tensor("gamma", TensorProto.FLOAT, [len(_GAMMA)], _GAMMA.tolist()),
            helper.make_tensor("beta", TensorProto.FLOAT, [len(_BETA)], _BETA.tolist()),
        ],
    )
    opsets = [helper.make_opsetid("", 21), helper.make_opsetid(_COP_DOMAIN, 1)]
    return helper.make_model(graph, opset_imports=opsets, ir_version=10)


@pytest.mark.parametrize("epsilon", [None, 0.5], ids=["default_epsilon", "epsilon_0.5"])
def test_instance_normalization(onnx_cpu, epsilon):
    x = (np.random.default_rng(0).standard_normal(_SHAPE) * 3 + 1).astype(np.float32)

    y = onnx_cpu.session(_instance_norm_model(epsilon)).run(None, {"x": x})[0]

    spatial = tuple(range(2, len(_SHAPE)))
    x64 = x.astype(np.float64)
    normalized = (x64 - x64.mean(axis=spatial, keepdims=True)) / np.sqrt(
        x64.var(axis=spatial, keepdims=True) + (1e-5 if epsilon is None else epsilon)
    )
    expected = normalized * _GAMMA.reshape(1, -1, 1, 1) + _BETA.reshape(1, -1, 1, 1)
    # bfloat16 keeps 8 significant bits and the kernel rounds after each step.
    np.testing.assert_allclose(y, expected, atol=0.05)
