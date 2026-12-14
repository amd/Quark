# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Unit tests for the last-Conv walk (last_conv_selection)."""

import logging

import numpy as np
import onnx
import onnx.helper as oh
import onnx_ir as ir
import pytest
from onnx import TensorProto, numpy_helper

from quark.contrib.embedded_quant.utils.last_conv_selection import walk_last_convs
from quark.contrib.embedded_quant.utils.specs.specs_activation import FUSED_ACTIVATIONS

_RNG = np.random.default_rng(0)


def _init(name: str, array: np.ndarray) -> onnx.TensorProto:
    return numpy_helper.from_array(array, name)


def _conv_inits(prefix: str, cin: int = 4, cout: int = 4, kernel: int = 3) -> list[onnx.TensorProto]:
    weight = _RNG.standard_normal((cout, cin, kernel, kernel)).astype(np.float32) + 0.1
    return [_init(f"{prefix}_w", weight), _init(f"{prefix}_b", _RNG.standard_normal(cout).astype(np.float32))]


def _conv(prefix: str, input_name: str, output_name: str, kernel: int = 3, **attrs: object) -> onnx.NodeProto:
    pads = [kernel // 2] * 4
    return oh.make_node(
        "Conv", [input_name, f"{prefix}_w", f"{prefix}_b"], [output_name], name=prefix, pads=pads, **attrs
    )


def _model(
    nodes: list[onnx.NodeProto],
    inits: list[onnx.TensorProto],
    outputs: list[str],
    input_shape: tuple[int, ...] = (1, 4, 8, 8),
) -> onnx.ModelProto:
    graph = oh.make_graph(
        nodes,
        "g",
        [oh.make_tensor_value_info("input", TensorProto.FLOAT, list(input_shape))],
        [oh.make_tensor_value_info(name, TensorProto.UNDEFINED, None) for name in outputs],
        initializer=inits,
    )
    model = oh.make_model(graph, opset_imports=[oh.make_opsetid("", 17)], ir_version=8)
    return onnx.shape_inference.infer_shapes(model)


def _names(nodes: list[onnx.NodeProto]) -> list[str]:
    return [node.name for node in nodes]


class TestWalkStructure:
    def test_chain(self) -> None:
        shape = _init("shape", np.array([1, 4, 64], dtype=np.int64))
        nodes = [
            _conv("conv0", "input", "c0"),
            oh.make_node("Reshape", ["c0", "shape"], ["r"], name="reshape"),
            oh.make_node("Concat", ["r", "r"], ["out"], name="concat", axis=1),
        ]
        sel = walk_last_convs(_model(nodes, _conv_inits("conv0") + [shape], ["out"]))
        assert _names(sel.tail) == ["reshape", "concat"]
        assert _names(sel.last_conv_with_fused_act) == ["conv0"]

    def test_accepts_ir_model(self) -> None:
        nodes = [_conv("conv0", "input", "c0"), oh.make_node("Neg", ["c0"], ["out"], name="neg")]
        model = _model(nodes, _conv_inits("conv0"), ["out"])
        sel = walk_last_convs(ir.serde.deserialize_model(model))
        assert _names(sel.tail) == ["neg"]
        assert _names(sel.last_conv_with_fused_act) == ["conv0"]

    def test_branches_at_different_depths(self) -> None:
        nodes = [
            _conv("conv0", "input", "c0"),
            oh.make_node("Relu", ["c0"], ["r0"], name="relu0"),
            _conv("conv1", "r0", "c1"),
            oh.make_node("Add", ["c1", "r0"], ["out"], name="add"),
        ]
        sel = walk_last_convs(_model(nodes, _conv_inits("conv0") + _conv_inits("conv1"), ["out"]))
        assert _names(sel.tail) == ["add"]
        assert _names(sel.last_conv_with_fused_act) == ["conv0", "relu0", "conv1"]

    def test_node_reached_from_two_outputs_once(self) -> None:
        nodes = [
            _conv("conv0", "input", "c0"),
            oh.make_node("Softsign", ["c0"], ["s"], name="softsign"),
            oh.make_node("Neg", ["s"], ["out0"], name="neg"),
            oh.make_node("Abs", ["s"], ["out1"], name="abs"),
        ]
        sel = walk_last_convs(_model(nodes, _conv_inits("conv0"), ["out0", "out1"]))
        assert _names(sel.tail) == ["softsign", "neg", "abs"]

    def test_multi_output_split(self) -> None:
        split = _init("split", np.array([2, 2], dtype=np.int64))
        nodes = [
            _conv("conv0", "input", "c0"),
            oh.make_node("Split", ["c0", "split"], ["s0", "s1"], name="split_node", axis=1),
            oh.make_node("Mul", ["s0", "s1"], ["out"], name="mul"),
        ]
        sel = walk_last_convs(_model(nodes, _conv_inits("conv0") + [split], ["out"]))
        assert _names(sel.tail) == ["split_node", "mul"]

    def test_conv_feeding_output(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level(logging.WARNING):
            sel = walk_last_convs(_model([_conv("conv0", "input", "out")], _conv_inits("conv0"), ["out"]))
        assert sel.tail == []
        assert _names(sel.last_conv_with_fused_act) == ["conv0"]
        assert "empty" in caplog.text

    def test_no_stopping_node(self, caplog: pytest.LogCaptureFixture) -> None:
        nodes = [oh.make_node("Relu", ["input"], ["r"], name="relu"), oh.make_node("Neg", ["r"], ["out"], name="neg")]
        with caplog.at_level(logging.WARNING):
            sel = walk_last_convs(_model(nodes, [], ["out"]))
        assert _names(sel.tail) == ["relu", "neg"]
        assert "every node is in the tail" in caplog.text

    def test_depthwise_conv_stops(self) -> None:
        inits = [
            _init("dw_w", _RNG.standard_normal((4, 1, 3, 3)).astype(np.float32)),
            _init("dw_b", np.zeros(4, dtype=np.float32)),
        ]
        nodes = [_conv("dw", "input", "c", group=4), oh.make_node("Neg", ["c"], ["out"], name="neg")]
        sel = walk_last_convs(_model(nodes, inits, ["out"]))
        assert _names(sel.last_conv_with_fused_act) == ["dw"]

    def test_conv_transpose_stops(self) -> None:
        inits = [_init("ct_w", _RNG.standard_normal((4, 4, 2, 2)).astype(np.float32))]
        nodes = [
            oh.make_node("ConvTranspose", ["input", "ct_w"], ["c"], name="ct", strides=[2, 2]),
            oh.make_node("Neg", ["c"], ["out"], name="neg"),
        ]
        sel = walk_last_convs(_model(nodes, inits, ["out"]))
        assert _names(sel.last_conv_with_fused_act) == ["ct"]

    def test_gemm_and_constant_matmul_stop(self) -> None:
        inits = [
            _init("gw", _RNG.standard_normal((16, 8)).astype(np.float32)),
            _init("mw", _RNG.standard_normal((8, 8)).astype(np.float32)),
        ]
        nodes = [
            oh.make_node("Gemm", ["input", "gw"], ["g"], name="gemm"),
            oh.make_node("MatMul", ["g", "mw"], ["m"], name="matmul_const"),
            oh.make_node("MatMul", ["m", "m"], ["out"], name="matmul_act"),
        ]
        sel = walk_last_convs(_model(nodes, inits, ["out"], input_shape=(8, 16)))
        assert _names(sel.tail) == ["matmul_act"]
        assert _names(sel.last_conv_with_fused_act) == ["matmul_const"]

    def test_constant_node_weight_matmul_stops(self) -> None:
        weight = numpy_helper.from_array(_RNG.standard_normal((16, 8)).astype(np.float32))
        nodes = [
            oh.make_node("Constant", [], ["cw"], name="", value=weight),
            oh.make_node("MatMul", ["input", "cw"], ["m"], name="matmul"),
            oh.make_node("Neg", ["m"], ["out"], name="neg"),
        ]
        sel = walk_last_convs(_model(nodes, [], ["out"], input_shape=(8, 16)))
        assert _names(sel.last_conv_with_fused_act) == ["matmul"]


class TestFixedDecodingConv:
    def _dfl_model(self, weight: np.ndarray, bias: np.ndarray | None = None, **attrs: object) -> onnx.ModelProto:
        inits = _conv_inits("conv0") + [_init("dfl_w", weight)]
        inputs = ["c0", "dfl_w"]
        if bias is not None:
            inits.append(_init("dfl_b", bias))
            inputs.append("dfl_b")
        nodes = [
            _conv("conv0", "input", "c0"),
            oh.make_node("Conv", inputs, ["out"], name="dfl", **attrs),
        ]
        return _model(nodes, inits, ["out"])

    def test_arange_weights_pass(self) -> None:
        weight = np.arange(4, dtype=np.float32).reshape(1, 4, 1, 1)
        sel = walk_last_convs(self._dfl_model(weight))
        assert _names(sel.tail) == ["dfl"]
        assert _names(sel.last_conv_with_fused_act) == ["conv0"]

    def test_quarter_grid_projection_passes(self) -> None:
        """Known boundary: any 1x1 Conv on the 0.25 grid passes the walk."""
        weight = np.array([0.25, -0.5, 1.75, 0.0], dtype=np.float32).reshape(1, 4, 1, 1)
        sel = walk_last_convs(self._dfl_model(weight, np.array([0.75], dtype=np.float32)))
        assert "dfl" in _names(sel.tail)

    @pytest.mark.parametrize(
        "weight, attrs",
        [
            (np.full((1, 4, 1, 1), 0.3, dtype=np.float32), {}),
            (np.ones((1, 4, 3, 3), dtype=np.float32), {"pads": [1, 1, 1, 1]}),
            (np.ones((1, 4, 1, 1), dtype=np.float32), {"strides": [2, 2]}),
            (np.ones((1, 4, 1, 1), dtype=np.float32), {"auto_pad": "SAME_UPPER"}),
        ],
    )
    def test_other_convs_stop(self, weight: np.ndarray, attrs: dict[str, object]) -> None:
        sel = walk_last_convs(self._dfl_model(weight, **attrs))
        assert "dfl" in _names(sel.last_conv_with_fused_act)

    def test_off_grid_bias_stops(self) -> None:
        weight = np.ones((1, 4, 1, 1), dtype=np.float32)
        sel = walk_last_convs(self._dfl_model(weight, np.array([0.1], dtype=np.float32)))
        assert "dfl" in _names(sel.last_conv_with_fused_act)

    def test_activation_after_stops(self) -> None:
        weight = np.ones((1, 4, 1, 1), dtype=np.float32)
        inits = _conv_inits("conv0") + [_init("dfl_w", weight)]
        nodes = [
            _conv("conv0", "input", "c0"),
            oh.make_node("Conv", ["c0", "dfl_w"], ["d"], name="dfl"),
            oh.make_node("Relu", ["d"], ["out"], name="relu"),
        ]
        sel = walk_last_convs(_model(nodes, inits, ["out"]))
        assert _names(sel.last_conv_with_fused_act) == ["dfl", "relu"]

    @pytest.mark.parametrize("conv_precision", ["VINT8", "MX6"])
    @pytest.mark.parametrize("op_type", ["Softsign", "Selu"])
    def test_unfused_activation_after_passes(self, conv_precision: str, op_type: str) -> None:
        weight = np.ones((1, 4, 1, 1), dtype=np.float32)
        inits = _conv_inits("conv0") + [_init("dfl_w", weight)]
        nodes = [
            _conv("conv0", "input", "c0"),
            oh.make_node("Conv", ["c0", "dfl_w"], ["d"], name="dfl"),
            oh.make_node(op_type, ["d"], ["out"], name="act"),
        ]
        sel = walk_last_convs(_model(nodes, inits, ["out"]), conv_precision)
        assert _names(sel.tail) == ["dfl", "act"]
        assert _names(sel.last_conv_with_fused_act) == ["conv0"]

    def test_leaky_relu_after_stops_under_vint8(self) -> None:
        weight = np.ones((1, 4, 1, 1), dtype=np.float32)
        inits = _conv_inits("conv0") + [_init("dfl_w", weight)]
        nodes = [
            _conv("conv0", "input", "c0"),
            oh.make_node("Conv", ["c0", "dfl_w"], ["d"], name="dfl"),
            oh.make_node("LeakyRelu", ["d"], ["out"], name="act"),
        ]
        sel = walk_last_convs(_model(nodes, inits, ["out"]), "VINT8")
        assert _names(sel.last_conv_with_fused_act) == ["dfl", "act"]

    def test_activation_input_weight_stops(self) -> None:
        nodes = [
            _conv("conv0", "input", "c0"),
            oh.make_node("Conv", ["c0", "c0"], ["out"], name="dyn"),
        ]
        sel = walk_last_convs(_model(nodes, _conv_inits("conv0"), ["out"]))
        assert "dyn" in _names(sel.last_conv_with_fused_act)

    def test_dynamic_bias_stops(self) -> None:
        weight = np.ones((1, 4, 1, 1), dtype=np.float32)
        nodes = [
            _conv("conv0", "input", "c0"),
            oh.make_node("ReduceMean", ["c0"], ["dyn_b"], name="mean", keepdims=0),
            oh.make_node("Conv", ["c0", "dfl_w", "dyn_b"], ["out"], name="dfl"),
        ]
        sel = walk_last_convs(_model(nodes, _conv_inits("conv0") + [_init("dfl_w", weight)], ["out"]))
        assert "dfl" in _names(sel.last_conv_with_fused_act)

    def test_conv_without_weight_input_stops(self) -> None:
        nodes = [_conv("conv0", "input", "c0"), oh.make_node("Conv", ["c0"], ["out"], name="no_weight")]
        sel = walk_last_convs(_model(nodes, _conv_inits("conv0"), ["out"]))
        assert _names(sel.last_conv_with_fused_act) == ["no_weight"]


def _constant(name: str, value: np.ndarray) -> onnx.TensorProto:
    return _init(name, value)


def _gemm_model(stop_op: str, activation: str) -> onnx.ModelProto:
    inits = [_init("w", _RNG.standard_normal((16, 8)).astype(np.float32))]
    nodes = [
        oh.make_node(stop_op, ["input", "w"], ["g"], name="stop"),
        oh.make_node(activation, ["g"], ["a"], name="act"),
        oh.make_node("Neg", ["a"], ["out"], name="neg"),
    ]
    return _model(nodes, inits, ["out"], input_shape=(8, 16))


def _depthwise_model(activation: str) -> onnx.ModelProto:
    """input -> conv0 -> dw (depthwise) -> activation -> neg -> out."""
    inits = _conv_inits("conv0") + [
        _init("dw_w", _RNG.standard_normal((4, 1, 3, 3)).astype(np.float32)),
        _init("dw_b", np.zeros(4, dtype=np.float32)),
    ]
    nodes = [
        _conv("conv0", "input", "c0"),
        _conv("dw", "c0", "c1", group=4),
        oh.make_node(activation, ["c1"], ["a"], name="act"),
        oh.make_node("Neg", ["a"], ["out"], name="neg"),
    ]
    return _model(nodes, inits, ["out"])


class TestDepthwise:
    @pytest.mark.parametrize("depthwise_precision", ["VINT8", "BF16"])
    @pytest.mark.parametrize("activation", ["Relu", "LeakyRelu", "HardSwish"])
    def test_depthwise_fuses_non_mx6_activations(self, depthwise_precision: str, activation: str) -> None:
        """A depthwise Conv is never MX6, so LeakyRelu and HardSwish fuse into it under MX6 Convs."""
        sel = walk_last_convs(_depthwise_model(activation), "MX6", depthwise_precision)
        assert _names(sel.last_conv_with_fused_act) == ["dw", "act"]
        assert _names(sel.tail) == ["neg"]

    def test_fp32_depthwise_fuses_nothing(self) -> None:
        sel = walk_last_convs(_depthwise_model("Relu"), "MX6", "FP32")
        assert _names(sel.last_conv_with_fused_act) == ["dw"]
        assert _names(sel.tail) == ["act", "neg"]

    def test_depthwise_walked_as_mx6_raises(self) -> None:
        with pytest.raises(ValueError, match="CONV_DEPTHWISE_MX6"):
            walk_last_convs(_depthwise_model("Relu"), "MX6")


class TestFusedAct:
    @pytest.mark.parametrize(
        "conv_precision, op_type",
        [
            *[
                (precision, op_type)
                for precision in ("VINT8", "BF16")
                for op_type in ("Relu", "LeakyRelu", "Sigmoid", "HardSwish", "Tanh", "Clip")
            ],
            ("MX6", "Relu"),
            ("MX6", "Sigmoid"),
        ],
    )
    def test_fused_activation_joins_conv(self, conv_precision: str, op_type: str) -> None:
        nodes = [
            _conv("conv0", "input", "c0"),
            oh.make_node(op_type, ["c0"], ["a"], name="act"),
            oh.make_node("Neg", ["a"], ["out"], name="neg"),
        ]
        model = _model(nodes, _conv_inits("conv0"), ["out"])
        sel = walk_last_convs(model, conv_precision)
        assert _names(sel.tail) == ["neg"]
        assert _names(sel.last_conv_with_fused_act) == ["conv0", "act"]

    @pytest.mark.parametrize(
        "conv_precision, op_type",
        [
            *[(precision, op_type) for precision in ("VINT8", "BF16", "MX6") for op_type in ("Softsign", "Selu")],
            ("MX6", "LeakyRelu"),
            ("MX6", "HardSwish"),
            ("MX6", "Tanh"),
            ("MX6", "Clip"),
        ],
    )
    def test_unfused_activation_stays_in_tail(self, conv_precision: str, op_type: str) -> None:
        nodes = [_conv("conv0", "input", "c0"), oh.make_node(op_type, ["c0"], ["out"], name="act")]
        sel = walk_last_convs(_model(nodes, _conv_inits("conv0"), ["out"]), conv_precision)
        assert _names(sel.tail) == ["act"]
        assert _names(sel.last_conv_with_fused_act) == ["conv0"]

    @pytest.mark.parametrize("stop_op", ["Gemm", "MatMul"])
    @pytest.mark.parametrize("conv_precision", ["VINT8", "MX6"])
    def test_relu_fused_into_gemm(self, stop_op: str, conv_precision: str) -> None:
        sel = walk_last_convs(_gemm_model(stop_op, "Relu"), conv_precision)
        assert _names(sel.last_conv_with_fused_act) == ["stop", "act"]

    @pytest.mark.parametrize("stop_op", ["Gemm", "MatMul"])
    def test_activation_outside_gemm_spec_stays_in_tail(self, stop_op: str, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setitem(FUSED_ACTIVATIONS, "GEMM", ("RELU",))
        sel = walk_last_convs(_gemm_model(stop_op, "LeakyRelu"), "VINT8")
        assert _names(sel.tail) == ["act", "neg"]
        assert _names(sel.last_conv_with_fused_act) == ["stop"]

    def test_conv_transpose_fuses_conv_activations(self) -> None:
        inits = [_init("ct_w", _RNG.standard_normal((4, 4, 2, 2)).astype(np.float32))]
        nodes = [
            oh.make_node("ConvTranspose", ["input", "ct_w"], ["c"], name="ct", strides=[2, 2]),
            oh.make_node("LeakyRelu", ["c"], ["out"], name="act"),
        ]
        sel = walk_last_convs(_model(nodes, inits, ["out"]), "VINT8")
        assert _names(sel.last_conv_with_fused_act) == ["ct", "act"]

    @pytest.mark.parametrize(("reverse", "fused"), [(False, True), (True, False)], ids=["silu", "reversed_silu"])
    def test_silu_fused_into_mx6_conv(self, reverse: bool, fused: bool) -> None:
        mul_inputs = ["s", "c0"] if reverse else ["c0", "s"]
        nodes = [
            _conv("conv0", "input", "c0"),
            oh.make_node("Sigmoid", ["c0"], ["s"], name="sig"),
            oh.make_node("Mul", mul_inputs, ["a"], name="mul"),
            oh.make_node("Neg", ["a"], ["out"], name="neg"),
        ]
        sel = walk_last_convs(_model(nodes, _conv_inits("conv0"), ["out"]), "MX6")
        if fused:
            assert _names(sel.tail) == ["neg"]
            assert _names(sel.last_conv_with_fused_act) == ["conv0", "sig", "mul"]
        else:
            assert _names(sel.tail) == ["sig", "mul", "neg"]
            assert _names(sel.last_conv_with_fused_act) == ["conv0"]

    @pytest.mark.parametrize(
        ("gate", "fused"),
        [
            ([oh.make_node("HardSigmoid", ["c0"], ["g"], name="hsig")], False),
            (
                [
                    oh.make_node("Softplus", ["c0"], ["sp"], name="softplus"),
                    oh.make_node("Tanh", ["sp"], ["g"], name="tanh"),
                ],
                True,
            ),
        ],
        ids=["hard_swish", "mish"],
    )
    def test_decomposed_activation_joins_conv(self, gate: list[onnx.NodeProto], fused: bool) -> None:
        nodes = [_conv("conv0", "input", "c0"), *gate, oh.make_node("Mul", ["c0", "g"], ["out"], name="mul")]
        sel = walk_last_convs(_model(nodes, _conv_inits("conv0"), ["out"]), "VINT8")
        if fused:
            assert sel.tail == []
            assert _names(sel.last_conv_with_fused_act) == ["conv0", *_names(gate), "mul"]
        else:
            assert _names(sel.tail) == [*_names(gate), "mul"]
            assert _names(sel.last_conv_with_fused_act) == ["conv0"]

    def test_decomposed_gelu_joins_conv(self) -> None:
        constants = [
            _init(name, np.array(value, dtype=np.float32))
            for name, value in [("sqrt_two", 1.4142135), ("one", 1.0), ("half", 0.5)]
        ]
        nodes = [
            _conv("conv0", "input", "c0"),
            oh.make_node("Div", ["c0", "sqrt_two"], ["d"], name="div"),
            oh.make_node("Erf", ["d"], ["e"], name="erf"),
            oh.make_node("Add", ["e", "one"], ["a"], name="add"),
            oh.make_node("Mul", ["c0", "a"], ["m"], name="mul"),
            oh.make_node("Mul", ["m", "half"], ["out"], name="mul_half"),
        ]
        sel = walk_last_convs(_model(nodes, _conv_inits("conv0") + constants, ["out"]), "VINT8")
        assert sel.tail == []
        assert _names(sel.last_conv_with_fused_act) == ["conv0", "div", "erf", "add", "mul", "mul_half"]

    def test_silu_outside_conv_spec_stays_in_tail(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setitem(FUSED_ACTIVATIONS, "CONV_VINT8", ("RELU",))
        nodes = [
            _conv("conv0", "input", "c0"),
            oh.make_node("Sigmoid", ["c0"], ["s"], name="sig"),
            oh.make_node("Mul", ["c0", "s"], ["out"], name="mul"),
        ]
        sel = walk_last_convs(_model(nodes, _conv_inits("conv0"), ["out"]), "VINT8")
        assert _names(sel.tail) == ["sig", "mul"]
        assert _names(sel.last_conv_with_fused_act) == ["conv0"]

    @pytest.mark.parametrize(
        "nodes",
        [
            # Mul that does not read the Sigmoid output
            [
                oh.make_node("Sigmoid", ["c0"], ["s"], name="sig"),
                oh.make_node("Mul", ["c0", "c0"], ["m"], name="mul"),
                oh.make_node("Add", ["m", "s"], ["out"], name="add"),
            ],
            # Sigmoid whose output feeds another node too
            [
                oh.make_node("Sigmoid", ["c0"], ["s"], name="sig"),
                oh.make_node("Mul", ["c0", "s"], ["m"], name="mul"),
                oh.make_node("Add", ["m", "s"], ["out"], name="add"),
            ],
            # Two consumers, no Mul
            [
                oh.make_node("Relu", ["c0"], ["r"], name="relu"),
                oh.make_node("Add", ["c0", "r"], ["out"], name="add"),
            ],
            # Mul with an unsupported first node
            [
                oh.make_node("Neg", ["c0"], ["n"], name="neg"),
                oh.make_node("Mul", ["c0", "n"], ["out"], name="mul"),
            ],
        ],
    )
    def test_patterns_that_do_not_match(self, nodes: list[onnx.NodeProto]) -> None:
        model = _model([_conv("conv0", "input", "c0")] + nodes, _conv_inits("conv0"), ["out"])
        sel = walk_last_convs(model, "MX6")
        assert _names(sel.last_conv_with_fused_act) == ["conv0"]

    def test_conv_output_with_other_consumer(self) -> None:
        nodes = [
            _conv("conv0", "input", "c0"),
            oh.make_node("Relu", ["c0"], ["r"], name="relu"),
            oh.make_node("Neg", ["c0"], ["n"], name="neg"),
            oh.make_node("Add", ["r", "n"], ["out"], name="add"),
            oh.make_node("Abs", ["r"], ["out1"], name="abs"),
        ]
        sel = walk_last_convs(_model(nodes, _conv_inits("conv0"), ["out", "out1"]))
        assert _names(sel.last_conv_with_fused_act) == ["conv0"]
        assert "relu" in _names(sel.tail)

    def test_conv_output_is_graph_output(self) -> None:
        nodes = [_conv("conv0", "input", "c0"), oh.make_node("Relu", ["c0"], ["out"], name="relu")]
        sel = walk_last_convs(_model(nodes, _conv_inits("conv0"), ["out", "c0"]))
        assert _names(sel.tail) == ["relu"]
        assert _names(sel.last_conv_with_fused_act) == ["conv0"]


class TestLayoutBeforeActivation:
    def _detect_model(
        self, activation: str = "LeakyRelu", fork: bool = False, output_after_reshape: bool = False
    ) -> onnx.ModelProto:
        shape = _init("shape", np.array([1, 4, 64], dtype=np.int64))
        nodes = [
            _conv("conv0", "input", "c0"),
            oh.make_node("Reshape", ["c0", "shape"], ["r"], name="reshape"),
            oh.make_node("Transpose", ["r"], ["t"], name="transpose", perm=[0, 2, 1]),
            oh.make_node(activation, ["t"], ["a"], name="act"),
            oh.make_node("Neg", ["a"], ["out"], name="neg"),
        ]
        outputs = ["out"]
        if fork:
            nodes.append(oh.make_node("Abs", ["t"], ["out1"], name="abs"))
            outputs.append("out1")
        if output_after_reshape:
            outputs.append("r")
        return _model(nodes, _conv_inits("conv0") + [shape], outputs)

    def test_layout_and_fused_activation_join_conv(self) -> None:
        sel = walk_last_convs(self._detect_model(), "VINT8")
        assert _names(sel.tail) == ["neg"]
        assert _names(sel.last_conv_with_fused_act) == ["conv0", "reshape", "transpose", "act"]

    def test_layout_and_silu_join_mx6_conv(self) -> None:
        shape = _init("shape", np.array([1, 4, 64], dtype=np.int64))
        nodes = [
            _conv("conv0", "input", "c0"),
            oh.make_node("Reshape", ["c0", "shape"], ["r"], name="reshape"),
            oh.make_node("Sigmoid", ["r"], ["s"], name="sig"),
            oh.make_node("Mul", ["r", "s"], ["out"], name="mul"),
        ]
        sel = walk_last_convs(_model(nodes, _conv_inits("conv0") + [shape], ["out"]), "MX6")
        assert _names(sel.last_conv_with_fused_act) == ["conv0", "reshape", "sig", "mul"]

    def test_layout_before_unfused_activation_stays_in_tail(self) -> None:
        sel = walk_last_convs(self._detect_model(activation="Softsign"), "MX6")
        assert _names(sel.tail) == ["reshape", "transpose", "act", "neg"]
        assert _names(sel.last_conv_with_fused_act) == ["conv0"]

    def test_fork_on_layout_breaks_fusion(self) -> None:
        sel = walk_last_convs(self._detect_model(fork=True), "VINT8")
        assert _names(sel.last_conv_with_fused_act) == ["conv0"]

    def test_graph_output_on_layout_breaks_fusion(self) -> None:
        sel = walk_last_convs(self._detect_model(output_after_reshape=True), "VINT8")
        assert _names(sel.last_conv_with_fused_act) == ["conv0"]

    def test_layout_without_activation(self) -> None:
        shape = _init("shape", np.array([1, 4, 64], dtype=np.int64))
        nodes = [
            _conv("conv0", "input", "c0"),
            oh.make_node("Reshape", ["c0", "shape"], ["r"], name="reshape"),
            oh.make_node("Neg", ["r"], ["out"], name="neg"),
        ]
        sel = walk_last_convs(_model(nodes, _conv_inits("conv0") + [shape], ["out"]), "VINT8")
        assert _names(sel.tail) == ["reshape", "neg"]


class TestSkippedNodesAndNames:
    def test_constant_and_shape_nodes_skipped(self) -> None:
        nodes = [
            _conv("conv0", "input", "c0"),
            oh.make_node("Shape", ["c0"], ["shp"], name="shape"),
            oh.make_node("Constant", [], ["k"], name="", value=_constant("kv", np.array(2.0, dtype=np.float32))),
            oh.make_node("Mul", ["c0", "k"], ["m"], name="mul"),
            oh.make_node("Reshape", ["m", "shp"], ["out"], name="reshape"),
        ]
        sel = walk_last_convs(_model(nodes, _conv_inits("conv0"), ["out"]))
        assert _names(sel.tail) == ["mul", "reshape"]

    def test_empty_name_raises(self) -> None:
        nodes = [_conv("conv0", "input", "c0"), oh.make_node("Neg", ["c0"], ["out"], name="")]
        with pytest.raises(ValueError, match="has no name"):
            walk_last_convs(_model(nodes, _conv_inits("conv0"), ["out"]))

    def test_duplicate_name_raises(self) -> None:
        nodes = [
            _conv("conv0", "input", "c0"),
            oh.make_node("Neg", ["c0"], ["n"], name="dup"),
            oh.make_node("Abs", ["n"], ["out"], name="dup"),
        ]
        with pytest.raises(ValueError, match="several selected nodes"):
            walk_last_convs(_model(nodes, _conv_inits("conv0"), ["out"]))

    def test_unknown_conv_precision_raises(self) -> None:
        model = _model([_conv("conv0", "input", "out")], _conv_inits("conv0"), ["out"])
        with pytest.raises(ValueError, match="conv_precision"):
            walk_last_convs(model, "FP32")
