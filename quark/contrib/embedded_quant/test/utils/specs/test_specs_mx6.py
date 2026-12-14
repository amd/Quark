# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Unit tests for MX6 pattern specs."""

import numpy as np
import onnx
import onnx.helper as oh
import onnx_ir as ir
import pytest
from onnx import numpy_helper

from quark.contrib.embedded_quant.utils.specs.specs_mx6 import (
    MX6PatternSpec,
    _get_relu_pattern,
    _get_sigmoid_pattern,
    _get_silu_pattern,
    detect_mx6_pattern,
    get_mx6_patterns,
    is_depthwise_conv,
)


def _make_ir_model_conv(
    weight_shape: list[int] | None, group: int, activation: str | None = None, cin: int = 4
) -> ir.Model:
    """Conv (optionally followed by *activation*); weight_shape=None gives a weight of unknown shape."""
    spatial_rank = 2 if weight_shape is None else len(weight_shape) - 2
    X = oh.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, cin] + [4] * spatial_rank)
    Y = oh.make_tensor_value_info("out", onnx.TensorProto.FLOAT, None)
    inputs = [X]
    initializers = []
    if weight_shape is None:
        inputs.append(oh.make_tensor_value_info("w", onnx.TensorProto.FLOAT, None))
    else:
        initializers.append(numpy_helper.from_array(np.zeros(weight_shape, dtype=np.float32), "w"))
    conv_out = "conv_out" if activation else "out"
    nodes = [oh.make_node("Conv", ["x", "w"], [conv_out], name="conv_0", group=group)]
    if activation:
        nodes.append(oh.make_node(activation, ["conv_out"], ["out"], name="act_0"))
    graph = oh.make_graph(nodes, "g", inputs, [Y], initializer=initializers)
    model_proto = oh.make_model(graph, opset_imports=[oh.make_opsetid("", 17)])
    return ir.serde.deserialize_model(model_proto)


def _conv_node(model: ir.Model) -> ir.Node:
    return next(node for node in model.graph if node.op_type == "Conv")


def _make_ir_model_relu_after_conv() -> ir.Model:
    """Conv → Relu."""
    X = oh.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 3, 4, 4])
    W = oh.make_tensor_value_info("w", onnx.TensorProto.FLOAT, [4, 3, 1, 1])
    Y = oh.make_tensor_value_info("out", onnx.TensorProto.FLOAT, [1, 4, 4, 4])
    w_init = oh.make_tensor(
        "w", onnx.TensorProto.FLOAT, [4, 3, 1, 1], np.zeros((4, 3, 1, 1), dtype=np.float32).flatten().tolist()
    )
    conv = oh.make_node("Conv", ["x", "w"], ["conv_out"], name="conv_0")
    relu = oh.make_node("Relu", ["conv_out"], ["out"], name="relu_0")
    graph = oh.make_graph([conv, relu], "g", [X, W], [Y], initializer=[w_init])
    model_proto = oh.make_model(graph, opset_imports=[oh.make_opsetid("", 17)])
    return ir.serde.deserialize_model(model_proto)


def _make_ir_model_silu_after_conv() -> ir.Model:
    """Conv → Mul(x, Sigmoid(x)) — SiLU pattern."""
    X = oh.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 3, 4, 4])
    W = oh.make_tensor_value_info("w", onnx.TensorProto.FLOAT, [4, 3, 1, 1])
    Y = oh.make_tensor_value_info("out", onnx.TensorProto.FLOAT, [1, 4, 4, 4])
    w_init = oh.make_tensor(
        "w", onnx.TensorProto.FLOAT, [4, 3, 1, 1], np.zeros((4, 3, 1, 1), dtype=np.float32).flatten().tolist()
    )
    conv = oh.make_node("Conv", ["x", "w"], ["conv_out"], name="conv_0")
    sig = oh.make_node("Sigmoid", ["conv_out"], ["sig_out"], name="sig_0")
    mul = oh.make_node("Mul", ["conv_out", "sig_out"], ["out"], name="mul_0")
    graph = oh.make_graph([conv, sig, mul], "g", [X, W], [Y], initializer=[w_init])
    model_proto = oh.make_model(graph, opset_imports=[oh.make_opsetid("", 17)])
    return ir.serde.deserialize_model(model_proto)


def _make_ir_model_sigmoid_after_conv() -> ir.Model:
    """Conv → Sigmoid."""
    X = oh.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 3, 4, 4])
    W = oh.make_tensor_value_info("w", onnx.TensorProto.FLOAT, [4, 3, 1, 1])
    Y = oh.make_tensor_value_info("out", onnx.TensorProto.FLOAT, [1, 4, 4, 4])
    w_init = oh.make_tensor(
        "w", onnx.TensorProto.FLOAT, [4, 3, 1, 1], np.zeros((4, 3, 1, 1), dtype=np.float32).flatten().tolist()
    )
    conv = oh.make_node("Conv", ["x", "w"], ["conv_out"], name="conv_0")
    sig = oh.make_node("Sigmoid", ["conv_out"], ["out"], name="sig_0")
    graph = oh.make_graph([conv, sig], "g", [X, W], [Y], initializer=[w_init])
    model_proto = oh.make_model(graph, opset_imports=[oh.make_opsetid("", 17)])
    return ir.serde.deserialize_model(model_proto)


def _make_ir_model_no_pattern() -> ir.Model:
    """Relu alone — no Conv predecessor."""
    X = oh.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 3, 4, 4])
    Y = oh.make_tensor_value_info("out", onnx.TensorProto.FLOAT, [1, 3, 4, 4])
    relu = oh.make_node("Relu", ["x"], ["out"], name="relu_0")
    graph = oh.make_graph([relu], "g", [X], [Y])
    model_proto = oh.make_model(graph, opset_imports=[oh.make_opsetid("", 17)])
    return ir.serde.deserialize_model(model_proto)


class TestMX6PatternSpec:
    def test_dataclass_fields(self) -> None:
        spec = _get_relu_pattern()
        assert isinstance(spec, MX6PatternSpec)
        assert spec.name == "ConvRelu"
        assert spec.anchor_op == "Relu"
        assert len(spec.patterns) > 0

    def test_silu_pattern_name(self) -> None:
        spec = _get_silu_pattern()
        assert spec.name == "SiLU"
        assert spec.anchor_op == "Mul"

    def test_sigmoid_pattern_name(self) -> None:
        spec = _get_sigmoid_pattern()
        assert spec.name == "ConvSigmoid"
        assert spec.anchor_op == "Sigmoid"


class TestGetMx6Patterns:
    def test_returns_list_of_specs(self) -> None:
        patterns = get_mx6_patterns()
        assert isinstance(patterns, list)
        assert all(isinstance(p, MX6PatternSpec) for p in patterns)

    def test_contains_all_patterns(self) -> None:
        patterns = get_mx6_patterns()
        names = {p.name for p in patterns}
        assert "ConvRelu" in names
        assert "ConvSigmoid" in names
        assert "SiLU" in names


class TestDetectMx6Pattern:
    def test_detects_relu_after_conv(self) -> None:
        model = _make_ir_model_relu_after_conv()
        matched = detect_mx6_pattern(model)
        assert isinstance(matched, set)
        assert len(matched) > 0

    def test_detects_silu_after_conv(self) -> None:
        model = _make_ir_model_silu_after_conv()
        matched = detect_mx6_pattern(model)
        assert isinstance(matched, set)
        assert len(matched) > 0

    def test_detects_sigmoid_after_conv(self) -> None:
        model = _make_ir_model_sigmoid_after_conv()
        matched = detect_mx6_pattern(model)
        assert isinstance(matched, set)
        assert len(matched) > 0

    def test_no_match_without_conv(self) -> None:
        model = _make_ir_model_no_pattern()
        matched = detect_mx6_pattern(model)
        assert isinstance(matched, set)
        # Relu without Conv predecessor should not match
        assert len(matched) == 0

    def test_returns_node_names(self) -> None:
        model = _make_ir_model_relu_after_conv()
        matched = detect_mx6_pattern(model)
        assert all(isinstance(name, str) for name in matched)

    @pytest.mark.parametrize("activation", ["Relu", "Sigmoid"])
    def test_depthwise_conv_not_matched(self, activation: str) -> None:
        assert detect_mx6_pattern(_make_ir_model_conv([4, 1, 3, 3], 4, activation)) == set()

    def test_grouped_conv_matched(self) -> None:
        assert detect_mx6_pattern(_make_ir_model_conv([4, 2, 3, 3], 2, "Relu")) == {"conv_0", "act_0"}


class TestIsDepthwiseConv:
    @pytest.mark.parametrize(
        "weight_shape, group, cin, expected",
        [
            ([4, 1, 3, 3], 4, 4, True),  # group == C_in
            ([8, 1, 3, 3], 4, 4, True),  # depthwise with a channel multiplier of 2
            ([4, 2, 3, 3], 2, 4, False),  # grouped, C_in / group == 2
            ([4, 1, 3, 3], 1, 1, False),  # group == 1 with a single input channel
            ([4, 4, 3, 3], 1, 4, False),  # regular Conv
            ([4, 1, 3], 4, 4, False),  # 1D Conv
            ([4, 1, 3, 3, 3], 4, 4, False),  # 3D Conv
            (None, 4, 4, False),  # weight of unknown shape
        ],
    )
    def test_detection(self, weight_shape: list[int] | None, group: int, cin: int, expected: bool) -> None:
        assert is_depthwise_conv(_conv_node(_make_ir_model_conv(weight_shape, group, cin=cin))) is expected

    def test_not_a_conv(self) -> None:
        relu = next(node for node in _make_ir_model_no_pattern().graph)
        assert is_depthwise_conv(relu) is False
