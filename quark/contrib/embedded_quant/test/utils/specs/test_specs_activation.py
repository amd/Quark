# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Unit tests for the fused activation patterns (specs_activation)."""

import numpy as np
import onnx
import onnx.helper as oh
import onnx_ir as ir
import pytest
from onnx import TensorProto, numpy_helper

from quark.contrib.embedded_quant.utils.specs import match_fused_activation

_SHAPE = [1, 4, 4, 4]
_FULL_SET_LAYER_TYPES = ["CONV_VINT8", "CONV_BF16", "CONV_DEPTHWISE_VINT8", "CONV_DEPTHWISE_BF16", "GEMM"]
_MX6_OP_TYPES = ["Relu", "Sigmoid"]
_SINGLE_NODE_OP_TYPES = [
    "Relu",
    "LeakyRelu",
    "Sigmoid",
    "HardSigmoid",
    "HardSwish",
    "Tanh",
    "Elu",
    "Exp",
    "Sqrt",
    "Gelu",
    "Mish",
]


def _model(
    nodes: list[onnx.NodeProto],
    outputs: list[str],
    initializers: list[onnx.TensorProto] | None = None,
    extra_inputs: list[str] | None = None,
) -> ir.Model:
    """Build a model whose first graph input ``activation_input`` feeds the activation under test."""
    input_names = ["activation_input"] + (extra_inputs or [])
    inputs = [oh.make_tensor_value_info(name, TensorProto.FLOAT, _SHAPE) for name in input_names]
    graph_outputs = [oh.make_tensor_value_info(name, TensorProto.FLOAT, _SHAPE) for name in outputs]
    graph = oh.make_graph(nodes, "g", inputs, graph_outputs, initializer=initializers or [])
    return ir.serde.deserialize_model(oh.make_model(graph, opset_imports=[oh.make_opsetid("", 20)]))


def _names(nodes: list[ir.Node] | None) -> list[str] | None:
    return None if nodes is None else sorted(node.name for node in nodes)


def _activation_input(model: ir.Model) -> ir.Value:
    return model.graph.inputs[0]


def _single_node_model(op_type: str) -> ir.Model:
    return _model([oh.make_node(op_type, ["activation_input"], ["out"], name="act")], ["out"])


def _scalar(name: str, value: float = 0.5, shape: tuple[int, ...] = ()) -> onnx.TensorProto:
    return numpy_helper.from_array(np.full(shape, value, dtype=np.float32), name)


class TestSingleNodeActivation:
    @pytest.mark.parametrize("layer_type", _FULL_SET_LAYER_TYPES)
    @pytest.mark.parametrize("op_type", _SINGLE_NODE_OP_TYPES)
    def test_activation_matches(self, layer_type: str, op_type: str) -> None:
        model = _single_node_model(op_type)
        assert _names(match_fused_activation(model, _activation_input(model), layer_type)) == ["act"]

    @pytest.mark.parametrize("op_type", _MX6_OP_TYPES)
    def test_mx6_activation_matches(self, op_type: str) -> None:
        model = _single_node_model(op_type)
        assert _names(match_fused_activation(model, _activation_input(model), "CONV_MX6")) == ["act"]

    @pytest.mark.parametrize("op_type", [op for op in _SINGLE_NODE_OP_TYPES if op not in _MX6_OP_TYPES] + ["Clip"])
    def test_activation_outside_mx6_does_not_match(self, op_type: str) -> None:
        model = _single_node_model(op_type)
        assert match_fused_activation(model, _activation_input(model), "CONV_MX6") is None

    @pytest.mark.parametrize("op_type", ["Softsign", "Selu", "Neg", "Softplus"])
    def test_op_outside_activations_does_not_match(self, op_type: str) -> None:
        model = _single_node_model(op_type)
        assert match_fused_activation(model, _activation_input(model), "CONV_VINT8") is None

    def test_unknown_layer_type_raises(self) -> None:
        model = _single_node_model("Relu")
        with pytest.raises(ValueError, match="layer_type"):
            match_fused_activation(model, _activation_input(model), "CONV_FP32")


class TestConstantOperands:
    @pytest.mark.parametrize("bounds", [[], ["low"], ["low", "high"], ["", "high"]])
    def test_clip_with_constant_or_absent_bounds_matches(self, bounds: list[str]) -> None:
        nodes = [oh.make_node("Clip", ["activation_input", *bounds], ["out"], name="act")]
        model = _model(nodes, ["out"], [_scalar("low", 0.0), _scalar("high", 6.0)])
        assert _names(match_fused_activation(model, _activation_input(model), "CONV_VINT8")) == ["act"]

    def test_clip_with_dynamic_bound_does_not_match(self) -> None:
        nodes = [oh.make_node("Clip", ["activation_input", "low"], ["out"], name="act")]
        model = _model(nodes, ["out"], extra_inputs=["low"])
        assert match_fused_activation(model, _activation_input(model), "CONV_VINT8") is None

    @pytest.mark.parametrize("layer_type", _FULL_SET_LAYER_TYPES)
    def test_pow_with_constant_scalar_exponent_matches(self, layer_type: str) -> None:
        nodes = [oh.make_node("Pow", ["activation_input", "p"], ["out"], name="act")]
        model = _model(nodes, ["out"], [_scalar("p")])
        assert _names(match_fused_activation(model, _activation_input(model), layer_type)) == ["act"]

    def test_pow_with_constant_tensor_exponent_does_not_match(self) -> None:
        nodes = [oh.make_node("Pow", ["activation_input", "p"], ["out"], name="act")]
        model = _model(nodes, ["out"], [_scalar("p", shape=(4, 1, 1))])
        assert match_fused_activation(model, _activation_input(model), "CONV_VINT8") is None

    def test_pow_with_dynamic_exponent_does_not_match(self) -> None:
        nodes = [oh.make_node("Pow", ["activation_input", "p"], ["out"], name="act")]
        model = _model(nodes, ["out"], extra_inputs=["p"])
        assert match_fused_activation(model, _activation_input(model), "CONV_VINT8") is None

    def test_activation_input_as_second_operand_does_not_match(self) -> None:
        nodes = [oh.make_node("Pow", ["p", "activation_input"], ["out"], name="act")]
        model = _model(nodes, ["out"], [_scalar("p")])
        assert match_fused_activation(model, _activation_input(model), "CONV_VINT8") is None

    @pytest.mark.parametrize("op_type", ["PRelu", "Max", "Min"])
    def test_binary_op_with_constant_scalar_does_not_match(self, op_type: str) -> None:
        nodes = [oh.make_node(op_type, ["activation_input", "s"], ["out"], name="act")]
        model = _model(nodes, ["out"], [_scalar("s")])
        assert match_fused_activation(model, _activation_input(model), "CONV_VINT8") is None


def _silu_nodes() -> list[onnx.NodeProto]:
    return [oh.make_node("Sigmoid", ["activation_input"], ["g"], name="gate")]


def _hard_swish_nodes() -> list[onnx.NodeProto]:
    return [oh.make_node("HardSigmoid", ["activation_input"], ["g"], name="gate")]


def _mish_nodes() -> list[onnx.NodeProto]:
    return [
        oh.make_node("Softplus", ["activation_input"], ["s"], name="softplus"),
        oh.make_node("Tanh", ["s"], ["g"], name="gate"),
    ]


_GATES = {"SILU": _silu_nodes, "HARD_SWISH": _hard_swish_nodes, "MISH": _mish_nodes}
_GATE_FORMS = [("SILU", False), ("MISH", False), ("MISH", True)]


def _gate_model(gate: str, gate_first: bool = False) -> tuple[ir.Model, list[str]]:
    """Return a ``Mul(activation_input, gate(activation_input))`` model and the sorted names of its nodes."""
    mul_inputs = ["g", "activation_input"] if gate_first else ["activation_input", "g"]
    gate_nodes = _GATES[gate]()
    model = _model([*gate_nodes, oh.make_node("Mul", mul_inputs, ["out"], name="mul")], ["out"])
    return model, sorted([node.name for node in gate_nodes] + ["mul"])


class TestMulGate:
    @pytest.mark.parametrize("layer_type", _FULL_SET_LAYER_TYPES)
    @pytest.mark.parametrize(("gate", "gate_first"), _GATE_FORMS)
    def test_gate_matches(self, layer_type: str, gate: str, gate_first: bool) -> None:
        model, expected = _gate_model(gate, gate_first)
        assert _names(match_fused_activation(model, _activation_input(model), layer_type)) == expected

    def test_silu_matches_mx6(self) -> None:
        model, expected = _gate_model("SILU")
        assert _names(match_fused_activation(model, _activation_input(model), "CONV_MX6")) == expected

    def test_mish_outside_mx6_does_not_match(self) -> None:
        model, _ = _gate_model("MISH")
        assert match_fused_activation(model, _activation_input(model), "CONV_MX6") is None

    @pytest.mark.parametrize(("gate", "gate_first"), [("SILU", True), ("HARD_SWISH", False), ("HARD_SWISH", True)])
    def test_form_outside_the_patterns_does_not_match(self, gate: str, gate_first: bool) -> None:
        model, _ = _gate_model(gate, gate_first)
        assert match_fused_activation(model, _activation_input(model), "CONV_VINT8") is None

    def test_unsupported_gate_does_not_match(self) -> None:
        nodes = [
            oh.make_node("Softsign", ["activation_input"], ["g"], name="gate"),
            oh.make_node("Mul", ["activation_input", "g"], ["out"], name="mul"),
        ]
        model = _model(nodes, ["out"])
        assert match_fused_activation(model, _activation_input(model), "CONV_MX6") is None

    def test_gate_with_extra_consumer_does_not_match(self) -> None:
        nodes = [
            oh.make_node("Sigmoid", ["activation_input"], ["g"], name="gate"),
            oh.make_node("Mul", ["activation_input", "g"], ["out"], name="mul"),
            oh.make_node("Relu", ["g"], ["out1"], name="relu"),
        ]
        model = _model(nodes, ["out", "out1"])
        assert match_fused_activation(model, _activation_input(model), "CONV_MX6") is None

    def test_mul_with_other_operand_does_not_match(self) -> None:
        nodes = [
            oh.make_node("Sigmoid", ["activation_input"], ["g"], name="gate"),
            oh.make_node("Mul", ["x", "g"], ["out"], name="mul"),
            oh.make_node("Relu", ["activation_input"], ["out1"], name="relu"),
        ]
        model = _model(nodes, ["out", "out1"], extra_inputs=["x"])
        assert match_fused_activation(model, _activation_input(model), "CONV_MX6") is None

    def test_two_consumers_without_mul_do_not_match(self) -> None:
        nodes = [
            oh.make_node("Relu", ["activation_input"], ["out"], name="relu"),
            oh.make_node("Sigmoid", ["activation_input"], ["out1"], name="sig"),
        ]
        model = _model(nodes, ["out", "out1"])
        assert match_fused_activation(model, _activation_input(model), "CONV_MX6") is None


def _gelu_decomposed_nodes() -> list[onnx.NodeProto]:
    """The torch export of ``nn.GELU`` at opset 17: ``Mul(Mul(x, Add(Erf(Div(x, sqrt_two)), one)), half)``."""
    return [
        oh.make_node("Div", ["activation_input", "sqrt_two"], ["d"], name="div"),
        oh.make_node("Erf", ["d"], ["e"], name="erf"),
        oh.make_node("Add", ["e", "one"], ["a"], name="add"),
        oh.make_node("Mul", ["activation_input", "a"], ["m"], name="mul"),
        oh.make_node("Mul", ["m", "half"], ["out"], name="mul_half"),
    ]


_GELU_CONSTANTS = [_scalar("sqrt_two", 1.4142135), _scalar("one", 1.0), _scalar("half", 0.5)]
_GELU_NODE_NAMES = ["add", "div", "erf", "mul", "mul_half"]


class TestDecomposedGelu:
    @pytest.mark.parametrize("layer_type", _FULL_SET_LAYER_TYPES)
    def test_decomposed_gelu_matches(self, layer_type: str) -> None:
        model = _model(_gelu_decomposed_nodes(), ["out"], _GELU_CONSTANTS)
        assert _names(match_fused_activation(model, _activation_input(model), layer_type)) == _GELU_NODE_NAMES

    def test_decomposed_gelu_outside_mx6_does_not_match(self) -> None:
        model = _model(_gelu_decomposed_nodes(), ["out"], _GELU_CONSTANTS)
        assert match_fused_activation(model, _activation_input(model), "CONV_MX6") is None

    def test_constants_from_constant_nodes_match(self) -> None:
        constant_nodes = [oh.make_node("Constant", [], [t.name], name=f"c_{t.name}", value=t) for t in _GELU_CONSTANTS]
        model = _model([*constant_nodes, *_gelu_decomposed_nodes()], ["out"])
        assert _names(match_fused_activation(model, _activation_input(model), "CONV_VINT8")) == _GELU_NODE_NAMES

    def test_dynamic_constant_does_not_match(self) -> None:
        model = _model(_gelu_decomposed_nodes(), ["out"], _GELU_CONSTANTS[1:], extra_inputs=["sqrt_two"])
        assert match_fused_activation(model, _activation_input(model), "CONV_VINT8") is None

    def test_inner_value_with_extra_consumer_does_not_match(self) -> None:
        nodes = [*_gelu_decomposed_nodes(), oh.make_node("Relu", ["e"], ["out1"], name="relu")]
        model = _model(nodes, ["out", "out1"], _GELU_CONSTANTS)
        assert match_fused_activation(model, _activation_input(model), "CONV_VINT8") is None


class TestConsumers:
    def test_graph_output_does_not_match(self) -> None:
        nodes = [
            oh.make_node("Identity", ["activation_input"], ["identity_out"], name="id"),
            oh.make_node("Relu", ["identity_out"], ["out"], name="relu"),
        ]
        model = _model(nodes, ["out", "identity_out"])
        identity_out = next(node for node in model.graph if node.name == "id").outputs[0]
        assert match_fused_activation(model, identity_out, "CONV_VINT8") is None

    def test_second_consumer_does_not_match(self) -> None:
        nodes = [
            oh.make_node("Relu", ["activation_input"], ["out"], name="relu"),
            oh.make_node("Neg", ["activation_input"], ["out1"], name="neg"),
        ]
        model = _model(nodes, ["out", "out1"])
        assert match_fused_activation(model, _activation_input(model), "CONV_VINT8") is None

    def test_three_consumers_do_not_match(self) -> None:
        nodes = [
            oh.make_node(op_type, ["activation_input"], [f"out{index}"], name=f"n{index}")
            for index, op_type in enumerate(["Relu", "Neg", "Abs"])
        ]
        model = _model(nodes, ["out0", "out1", "out2"])
        assert match_fused_activation(model, _activation_input(model), "CONV_MX6") is None
