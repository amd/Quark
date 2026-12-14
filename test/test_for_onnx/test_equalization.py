#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Tests for ``quark.onnx.algorithm.cle.equalization``: small graphs built with onnx.helper.

Most of the file is equalization groups. CLE is an equivalence transform, so every case checks that the outputs do not
change. The cases where a valid equalization exists also check that CLE changed the weights and lowered the output
error of the model with its Conv/Gemm weights quantized to symmetric int8 per tensor, the quantization CLE is for. The
other cases contain an op, a graph output or a shared weight that a per-channel scale would change, so CLE must leave
those layers alone. The end of the file covers the weight-math helpers and the Clip(0, 6) rewrite.
"""

import copy
from collections.abc import Callable

import numpy as np
import onnx
import onnxruntime
import pytest
from onnx import TensorProto, helper, numpy_helper

from quark.onnx.algorithm.cle import equalization
from quark.onnx.algorithm.cle.equalization import (
    Equalization,
    _calc_scale,
    _combine_weight_and_bias,
    _equalize_depthwise_chain,
    _group_ranges,
    _plan,
    _scale_group,
    _Weights,
    cle_transforms,
)

C = 8
X4 = [1, C, 8, 8]


class _Graph:
    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)
        self.nodes: list[onnx.NodeProto] = []
        self.inits: list[onnx.TensorProto] = []
        self.count = 0

    def name(self, prefix: str) -> str:
        self.count += 1
        return f"{prefix}{self.count}"

    def weight(self, shape: tuple[int, ...], spread: bool = True) -> np.ndarray:
        """Random weight whose output channels span a factor 30 in range, so that equalization has work to do."""
        w = self.rng.standard_normal(shape).astype(np.float32)
        if spread:
            w *= np.logspace(0, 1.5, shape[0]).astype(np.float32).reshape((-1,) + (1,) * (len(shape) - 1))
        return w

    def init(self, array: np.ndarray, name: str | None = None) -> str:
        name = name or self.name("w")
        if name not in {i.name for i in self.inits}:
            self.inits.append(numpy_helper.from_array(np.asarray(array), name))
        return name

    def op(self, op_type: str, inputs: list[str], **attrs) -> str:
        out = self.name(op_type.lower())
        self.nodes.append(helper.make_node(op_type, inputs, [out], name=out, **attrs))
        return out

    def constant(self, array: np.ndarray) -> str:
        """A Constant node, as the PyTorch exporter writes the scalar inputs of Clip and Pad."""
        return self.op("Constant", [], value=numpy_helper.from_array(np.asarray(array)))

    def conv(
        self, x: str, shape: tuple[int, ...], group: int = 1, write_group: bool = True, weight: str | None = None
    ) -> str:
        attrs = {"pads": [shape[2] // 2] * (2 * (len(shape) - 2))}
        if write_group:
            attrs["group"] = group
        bias = self.init(self.weight((shape[0],), spread=False) * 0.5)
        return self.op("Conv", [x, self.init(self.weight(shape), weight), bias], **attrs)

    def gemm(self, x: str, shape: tuple[int, int], trans_b: int = 1, spread: bool = True) -> str:
        """``shape`` is (out, in); with ``trans_b=0`` the stored B is its transpose, (in, out)."""
        w = self.weight(shape, spread)
        w = w if trans_b else w.T.copy()
        bias = self.init(self.weight((shape[0],), spread=False) * 0.5)
        return self.op("Gemm", [x, self.init(w), bias], transB=trans_b)

    def model(self, x_shape: list[int], outputs: list[str]) -> onnx.ModelProto:
        graph = helper.make_graph(
            self.nodes,
            "cle",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, x_shape)],
            [helper.make_tensor_value_info(o, TensorProto.FLOAT, None) for o in outputs],
            self.inits,
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        model.ir_version = 8
        return model


_Case = Callable[[], onnx.ModelProto]


def _collector(cases: dict[str, _Case]) -> Callable[[_Case], _Case]:
    """A decorator that registers a case builder in ``cases`` under its name."""

    def case(fn: _Case) -> _Case:
        cases[fn.__name__] = fn
        return fn

    return case


def _equalized_cases() -> dict[str, _Case]:
    cases: dict[str, _Case] = {}
    case = _collector(cases)

    @case
    def conv_relu_conv():
        g = _Graph()
        return g.model(X4, [g.conv(g.op("Relu", [g.conv("x", (C, C, 3, 3))]), (C, C, 3, 3))])

    @case
    def conv_without_group_attribute():
        g = _Graph()
        t = g.op("Relu", [g.conv("x", (C, C, 3, 3), write_group=False)])
        return g.model(X4, [g.conv(t, (C, C, 3, 3), write_group=False)])

    @case
    def through_maxpool_and_zero_pad():
        g = _Graph()
        t = g.op("MaxPool", [g.op("Relu", [g.conv("x", (C, C, 3, 3))])], kernel_shape=[2, 2], strides=[2, 2])
        t = g.op("Pad", [t, g.init(np.array([0, 0, 1, 1, 0, 0, 1, 1], np.int64))])
        return g.model(X4, [g.conv(t, (C, C, 3, 3))])

    @case
    def through_clip_and_pad_with_constant_node_inputs():
        g = _Graph()
        t = g.op("Clip", [g.conv("x", (C, C, 3, 3)), g.op("Constant", [], value_float=0.0)])
        t = g.op("Pad", [t, g.constant(np.array([0, 0, 1, 1, 0, 0, 1, 1], np.int64))])
        return g.model(X4, [g.conv(t, (C, C, 3, 3))])

    @case
    def through_reflect_pad_and_reduce_over_negative_axes():
        g = _Graph()
        pads = g.init(np.array([0, 0, 1, 1, 0, 0, 1, 1], np.int64))
        t = g.op("Pad", [g.op("Relu", [g.conv("x", (C, C, 3, 3))]), pads], mode="reflect")
        t = g.op("ReduceSum", [t, g.init(np.array([-1], np.int64))], keepdims=1)
        return g.model(X4, [g.conv(t, (C, C, 3, 3))])

    @case
    def through_resize_to_sizes():
        g = _Graph()
        sizes = g.init(np.array([1, C, 16, 16], np.int64))
        t = g.op("Resize", [g.op("Relu", [g.conv("x", (C, C, 3, 3))]), "", "", sizes], mode="nearest")
        return g.model(X4, [g.conv(t, (C, C, 3, 3))])

    @case
    def concat_with_a_branch_that_cannot_be_scaled():
        g = _Graph()
        cat = g.op("Concat", [g.conv("x", (C, C, 3, 3)), g.op("Sigmoid", ["x"])], axis=1)
        return g.model(X4, [g.conv(g.op("Relu", [cat]), (C, 2 * C, 3, 3))])

    @case
    def through_resize_keeping_the_channels():
        g = _Graph()
        scales = g.init(np.array([1, 1, 2, 2], np.float32))
        t = g.op("Resize", [g.op("Relu", [g.conv("x", (C, C, 3, 3))]), "", scales], mode="nearest")
        return g.model(X4, [g.conv(t, (C, C, 3, 3))])

    @case
    def through_reduce_sum_with_axes_input():
        g = _Graph()
        axes = g.init(np.array([3], np.int64))
        t = g.op("ReduceSum", [g.op("Relu", [g.conv("x", (C, C, 3, 3))]), axes], keepdims=1)
        return g.model(X4, [g.conv(t, (C, C, 3, 3))])

    @case
    def flatten_then_relu_into_gemm():
        g = _Graph()
        t = g.op("Relu", [g.op("Flatten", [g.conv("x", (C, C, 3, 3))], axis=1)])
        return g.model([1, C, 4, 4], [g.gemm(t, (10, C * 16), spread=False)])

    @case
    def head_into_a_concat_and_the_concat_around_it():
        g = _Graph()
        a, b = g.conv("x", (4, C, 1, 1)), g.conv("x", (4, C, 1, 1))
        outer = g.op("Concat", [a, g.op("Concat", [a, b], axis=1)], axis=1)
        return g.model(X4, [g.conv(outer, (C, 12, 3, 3))])

    @case
    def nested_concats_of_branches():
        g = _Graph()
        a, b, d = (g.conv("x", (4, C, 1, 1)) for _ in range(3))
        outer = g.op("Concat", [a, g.op("Concat", [b, d], axis=1)], axis=1)
        return g.model(X4, [g.conv(outer, (C, 12, 3, 3))])

    @case
    def tails_sharing_a_bias():
        g = _Graph()
        t = g.op("Relu", [g.conv("x", (C, C, 3, 3))])
        bias = g.init(np.zeros(C, np.float32))
        tails = [g.op("Conv", [t, g.init(g.weight((C, C, 3, 3))), bias], pads=[1, 1, 1, 1]) for _ in range(2)]
        return g.model(X4, tails)

    @case
    def concat_with_an_input_that_cannot_be_scaled():
        g = _Graph()
        cat = g.op("Concat", [g.conv("x", (C, C, 3, 3)), "x"], axis=1)
        return g.model(X4, [g.conv(g.op("Relu", [cat]), (C, 2 * C, 3, 3))])

    @case
    def conv1d_into_depthwise_conv1d():
        g = _Graph()
        y = g.conv(g.op("Relu", [g.conv("x", (C, C, 3))]), (C, 1, 3), group=C)
        return g.model([1, C, 16], [y])

    @case
    def conv3d_into_depthwise_conv3d():
        g = _Graph()
        y = g.conv(g.op("Relu", [g.conv("x", (C, C, 3, 3, 3))]), (C, 1, 3, 3, 3), group=C)
        return g.model([1, C, 4, 4, 4], [y])

    @case
    def depthwise_chain():
        g = _Graph()
        t = g.op("Relu", [g.conv(g.op("Relu", [g.conv("x", (C, C, 1, 1))]), (C, 1, 3, 3), group=C)])
        return g.model(X4, [g.conv(t, (C, C, 1, 1))])

    @case
    def into_grouped_conv():
        g = _Graph()
        t = g.op("Relu", [g.conv(g.op("Relu", [g.conv("x", (C, C, 1, 1))]), (C, C // 2, 3, 3), group=2)])
        return g.model(X4, [g.conv(t, (C, C, 1, 1))])

    @case
    def gemm_relu_gemm_trans_b_0():
        g = _Graph()
        y = g.gemm(g.op("Relu", [g.gemm("x", (C, 16), trans_b=0)]), (12, C), trans_b=0)
        return g.model([4, 16], [y])

    @case
    def conv_flatten_gemm():
        g = _Graph()
        t = g.op("Flatten", [g.op("Relu", [g.conv("x", (C, C, 3, 3))])], axis=1)
        return g.model([1, C, 4, 4], [g.gemm(t, (10, C * 16), spread=False)])

    @case
    def fan_out_to_conv_and_pooled_conv():
        g = _Graph()
        t = g.op("Relu", [g.conv("x", (C, C, 3, 3))])
        p = g.op("MaxPool", [t], kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1])
        return g.model(X4, [g.conv(t, (C, C, 1, 1)), g.conv(p, (C, C, 1, 1))])

    @case
    def fan_in_through_concat():
        g = _Graph()
        cat = g.op("Concat", [g.conv("x", (C, C, 3, 3)), g.conv("x", (4, C, 1, 1))], axis=1)
        return g.model(X4, [g.conv(g.op("Relu", [cat]), (C, C + 4, 3, 3))])

    @case
    def inception_block():
        g = _Graph()
        t = g.op("Relu", [g.conv("x", (C, C, 3, 3))])
        pooled = g.op("MaxPool", [t], kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1])
        branches = [
            g.op("Relu", [g.conv(src, shape)])
            for src, shape in ((t, (4, C, 1, 1)), (t, (4, C, 3, 3)), (pooled, (4, C, 1, 1)))
        ]
        return g.model(X4, [g.conv(g.op("Concat", branches, axis=1), (C, 12, 1, 1))])

    return cases


def _kept_cases() -> dict[str, _Case]:
    cases: dict[str, _Case] = {}
    case = _collector(cases)

    @case
    def branch_into_add():
        g = _Graph()
        t = g.op("Relu", [g.conv("x", (C, C, 3, 3))])
        return g.model(X4, [g.op("Add", [g.conv(t, (C, C, 3, 3)), t])])

    @case
    def branch_is_a_graph_output():
        g = _Graph()
        t = g.op("Relu", [g.conv("x", (C, C, 3, 3))])
        return g.model(X4, [g.conv(t, (C, C, 3, 3)), t])

    @case
    def pad_with_nonzero_constant():
        g = _Graph()
        pads, value = g.init(np.array([0, 0, 1, 1, 0, 0, 1, 1], np.int64)), g.init(np.array(1.0, np.float32))
        t = g.op("Pad", [g.conv("x", (C, C, 3, 3)), pads, value], mode="constant")
        return g.model(X4, [g.conv(t, (C, C, 3, 3))])

    @case
    def pad_on_the_channels():
        g = _Graph()
        t = g.op("Pad", [g.conv("x", (C, C, 3, 3)), g.init(np.array([0, 1, 0, 0, 0, 1, 0, 0], np.int64))])
        return g.model(X4, [g.conv(t, (C, C + 2, 3, 3))])

    @case
    def pad_with_computed_pads():
        g = _Graph()
        half = g.constant(np.array([0, 0, 1, 1], np.int64))
        t = g.op("Pad", [g.conv("x", (C, C, 3, 3)), g.op("Concat", [half, half], axis=0)])
        return g.model(X4, [g.conv(t, (C, C, 3, 3))])

    @case
    def reduce_over_all_axes():
        g = _Graph()
        t = g.op("ReduceMean", [g.conv("x", (C, C, 3, 3))], keepdims=1)
        return g.model(X4, [g.conv(t, (C, 1, 1, 1))])

    @case
    def resize_that_crops():
        g = _Graph()
        roi = g.init(np.array([0, 0, 0, 0, 1, 1, 1, 1], np.float32))
        scales = g.init(np.array([1, 1, 1, 1], np.float32))
        t = g.op(
            "Resize", [g.conv("x", (C, C, 3, 3)), roi, scales], coordinate_transformation_mode="tf_crop_and_resize"
        )
        return g.model(X4, [g.conv(t, (C, C, 3, 3))])

    @case
    def maxpool_indices_used():
        g = _Graph()
        node = helper.make_node("MaxPool", [g.conv("x", (C, C, 3, 3))], ["pooled", "indices"], kernel_shape=[2, 2])
        g.nodes.append(node)
        return g.model(X4, [g.conv("pooled", (C, C, 3, 3)), g.op("Cast", ["indices"], to=TensorProto.FLOAT)])

    @case
    def gemm_head_with_trans_a():
        g = _Graph()
        w, b = g.init(g.weight((C, 16))), g.init(g.weight((C,), spread=False))
        t = g.op("Relu", [g.op("Gemm", ["x", w, b], transA=1, transB=1)])
        return g.model([16, 4], [g.gemm(t, (12, C))])

    @case
    def gemm_head_with_a_broadcast_bias():
        g = _Graph()
        w, b = g.init(g.weight((C, 16))), g.init(np.array([0.5], np.float32))
        t = g.op("Relu", [g.op("Gemm", ["x", w, b], transB=1)])
        return g.model([4, 16], [g.gemm(t, (12, C))])

    @case
    def relu6_with_constant_node_bounds():
        g = _Graph()
        low, high = g.constant(np.array(0.0, np.float32)), g.constant(np.array(6.0, np.float32))
        t = g.op("Clip", [g.conv("x", (C, C, 3, 3)), low, high])
        return g.model(X4, [g.conv(t, (C, C, 3, 3))])

    @case
    def head_output_read_in_a_subgraph():
        g = _Graph()
        t = g.conv("x", (C, C, 3, 3))
        branch = helper.make_graph(
            [helper.make_node("Neg", [t], ["neg"])],
            "branch",
            [],
            [helper.make_tensor_value_info("neg", TensorProto.FLOAT, None)],
        )
        cond = g.init(np.array(True))
        side = g.op("If", [cond], then_branch=branch, else_branch=branch)
        return g.model(X4, [g.conv(g.op("Relu", [t]), (C, C, 3, 3)), side])

    @case
    def sigmoid_between():
        g = _Graph()
        return g.model(X4, [g.conv(g.op("Sigmoid", [g.conv("x", (C, C, 3, 3))]), (C, C, 3, 3))])

    @case
    def reduce_mean_over_channels():
        g = _Graph()
        t = g.op("ReduceMean", [g.conv("x", (C, C, 3, 3))], axes=[1], keepdims=1)
        return g.model(X4, [g.conv(t, (C, 1, 3, 3))])

    @case
    def tail_weight_shared():
        g = _Graph()
        t = g.op("Relu", [g.conv("x", (C, C, 3, 3))])
        shared = g.init(g.weight((C, C, 3, 3)), "shared")
        bias = g.init(g.weight((C,), spread=False))
        tail = g.op("Conv", [t, shared, bias], group=1, pads=[1, 1, 1, 1])
        side = g.op("Conv", ["x", shared, bias], group=1, pads=[1, 1, 1, 1])
        return g.model(X4, [tail, side])

    @case
    def head_weight_shared():
        g = _Graph()
        t = g.op("Relu", [g.conv("x", (C, C, 3, 3), weight="shared")])
        side = g.op("Conv", ["x", "shared"], group=1, pads=[1, 1, 1, 1])
        return g.model(X4, [g.conv(t, (C, C, 3, 3)), side])

    return cases


_EQUALIZED = _equalized_cases()
_KEPT = _kept_cases()


def _random_input(model: onnx.ModelProto) -> np.ndarray:
    """A batch for the model's single input, whose shape its graph already carries."""
    shape = [d.dim_value for d in model.graph.input[0].type.tensor_type.shape.dim]
    return np.random.default_rng(1).standard_normal(shape).astype(np.float32)


def _run(model: onnx.ModelProto, x: np.ndarray) -> list[np.ndarray]:
    # These graphs are tiny, so a default session spends all its time building a thread pool: on a many-core
    # machine that is 14 ms of the 14.4 ms a run takes, and this file makes a hundred of them.
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = onnxruntime.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
    return session.run(None, {"x": x})


def _per_tensor_int8_weights(model: onnx.ModelProto) -> onnx.ModelProto:
    model = copy.deepcopy(model)
    names = {n.input[1] for n in model.graph.node if n.op_type in ("Conv", "Gemm")}
    for init in model.graph.initializer:
        if init.name in names:
            w = numpy_helper.to_array(init)
            step = np.abs(w).max() / 127
            init.CopyFrom(numpy_helper.from_array((np.round(w / step) * step).astype(np.float32), init.name))
    return model


def _relative_error(reference: list[np.ndarray], other: list[np.ndarray]) -> float:
    return max(float(np.abs(a - b).max() / np.abs(a).max()) for a, b in zip(reference, other, strict=False))


def _relative_mse(reference: list[np.ndarray], other: list[np.ndarray]) -> float:
    return sum(float(np.mean((a - b) ** 2)) for a, b in zip(reference, other, strict=False)) / sum(
        float(np.mean(a**2)) for a in reference
    )


# A depthwise tail has one input channel per output: equalizing its input changes little for per-tensor quantization.
_SMALL_GAIN = {"conv1d_into_depthwise_conv1d", "conv3d_into_depthwise_conv3d"}


def _equalization(model: onnx.ModelProto) -> Equalization:
    return Equalization(copy.deepcopy(model), ["Conv", "Gemm"], [], [])


def _cle(model: onnx.ModelProto, steps: int = 2) -> onnx.ModelProto:
    return cle_transforms(copy.deepcopy(model), ["Conv", "Gemm"], [], [], cle_steps=steps)


def _changed_initializers(model: onnx.ModelProto, out: onnx.ModelProto) -> set[str]:
    before = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
    return {i.name for i in out.graph.initializer if not np.array_equal(before[i.name], numpy_helper.to_array(i))}


def _scale_every_group(model: onnx.ModelProto) -> tuple[onnx.ModelProto, int]:
    """The model with each channel of every equalization group scaled by a random factor in [1/8, 8]."""
    equalization = Equalization(copy.deepcopy(model), ["Conv", "Gemm"], [], [])
    groups = equalization.find_groups()
    weights = _Weights(equalization.model)
    rng = np.random.default_rng(0)
    for group in groups:
        views = _group_ranges(group, weights, append_bias=False)[2]
        _scale_group(group, weights, views, 2.0 ** rng.uniform(-3, 3, group.channels))
    weights.write_back()
    return equalization.model, len(groups)


@pytest.mark.parametrize("name", _EQUALIZED.keys())
def test_every_group_can_be_scaled_without_changing_the_outputs(name: str) -> None:
    model = _EQUALIZED[name]()
    out, groups = _scale_every_group(model)
    x = _random_input(model)
    assert groups and _changed_initializers(model, out)
    assert _relative_error(_run(model, x), _run(out, x)) < 1e-5


# The cases whose groups the pattern matcher of earlier versions matched: one head and one tail, linked through Relu,
# LeakyRelu, Pad or ReduceMean only. Without calibration data, CLE equalizes those and leaves the other groups alone.
_PAIRS = [
    "conv_relu_conv",
    "conv_without_group_attribute",
    "conv1d_into_depthwise_conv1d",
    "conv3d_into_depthwise_conv3d",
    "depthwise_chain",
    "into_grouped_conv",
    "gemm_relu_gemm_trans_b_0",
]


@pytest.mark.parametrize("name", sorted(set(_EQUALIZED) - set(_PAIRS)))
def test_without_data_cle_leaves_the_other_groups_alone(name: str) -> None:
    model = _EQUALIZED[name]()
    assert not _changed_initializers(model, _cle(model))


@pytest.mark.parametrize("name", _PAIRS)
def test_cle_equalizes_and_keeps_the_outputs(name: str) -> None:
    model = _EQUALIZED[name]()
    x = _random_input(model)
    out = _cle(model)
    reference = _run(model, x)
    assert _relative_error(reference, _run(out, x)) < 1e-5
    assert _changed_initializers(model, out)
    if name not in _SMALL_GAIN:
        error_before = _relative_mse(reference, _run(_per_tensor_int8_weights(model), x))
        error_after = _relative_mse(reference, _run(_per_tensor_int8_weights(out), x))
        assert error_after < error_before


@pytest.mark.parametrize("name", _KEPT.keys())
def test_cle_does_not_scale_through_what_would_change_the_outputs(name: str) -> None:
    model = _KEPT[name]()
    x = _random_input(model)
    out = _cle(model)
    assert _relative_error(_run(model, x), _run(out, x)) < 1e-5
    assert not _changed_initializers(model, out)


def test_tail_whose_input_channels_do_not_match_is_left_alone() -> None:
    """A tail that does not take the channels of its input (an inconsistent model) is not equalized, and CLE does not
    fail on it."""
    g = _Graph()
    t = g.op("Relu", [g.conv("x", (C, C, 3, 3))])
    model = g.model(X4, [g.conv(t, (C, C // 2, 3, 3))])
    assert not _changed_initializers(model, _cle(model))


def test_each_head_is_in_one_group() -> None:
    model = _EQUALIZED["nested_concats_of_branches"]()
    equalization = _equalization(model)
    heads = [head.name for group in equalization.find_groups() for head, _ in group.heads]
    assert len(heads) == 3 and len(set(heads)) == 3


def test_other_balance_methods_fall_back_to_max() -> None:
    """Only "max" is implemented; another CLEBalanceMethod is ignored, as it always was."""
    model = _EQUALIZED["conv_relu_conv"]()
    reference = _cle(model)
    out = cle_transforms(copy.deepcopy(model), ["Conv", "Gemm"], [], [], cle_steps=2, cle_balance_method="mean")
    assert not _changed_initializers(reference, out)


def test_adaptive_steps_stop_at_the_cap(monkeypatch) -> None:
    """The cap ends the adaptive mode: the depthwise chain would take ten steps, the cap allows two."""
    model = _EQUALIZED["depthwise_chain"]()
    monkeypatch.setattr(equalization, "_MAX_ADAPTIVE_STEPS", 2)
    assert not _changed_initializers(_cle(model, steps=2), _cle(model, steps=-1))


def test_a_fixed_step_count_is_not_cut_short_by_the_adaptive_cap(monkeypatch) -> None:
    """``_MAX_ADAPTIVE_STEPS`` bounds the adaptive mode only; a fixed count runs its steps.

    The depthwise chain takes 10 steps to settle, so five fixed steps really are five and
    a cap below that would be visible in the weights.
    """
    model = _EQUALIZED["depthwise_chain"]()
    five = _cle(model, steps=5)
    assert _changed_initializers(_cle(model, steps=4), five), (
        "the fixture must still change on the fifth step for this test to mean anything"
    )
    monkeypatch.setattr(equalization, "_MAX_ADAPTIVE_STEPS", 2)
    assert not _changed_initializers(five, _cle(model, steps=5))


def test_adaptive_steps_stop() -> None:
    """``cle_steps=-1`` stops once the weights no longer change, and at the latest after 100 steps."""
    model = _EQUALIZED["conv_relu_conv"]()
    out = _cle(model, steps=-1)
    x = _random_input(model)
    assert _relative_error(_run(model, x), _run(out, x)) < 1e-5


def test_the_depthwise_chain_rule_gives_the_three_layers_the_same_ranges() -> None:
    model = _EQUALIZED["depthwise_chain"]()
    equalization = _equalization(model)
    weights = _Weights(equalization.model)
    first, second = next(
        item for item in _plan(equalization.model, equalization.find_groups(), weights) if len(item) == 2
    )
    _equalize_depthwise_chain(first, second, weights)
    head = _group_ranges(first, weights, append_bias=False)[0]
    middle, tail, _ = _group_ranges(second, weights, append_bias=False)
    np.testing.assert_allclose(head, middle, rtol=1e-6)
    np.testing.assert_allclose(middle, tail, rtol=1e-6)


def test_a_step_runs_in_the_order_of_earlier_versions() -> None:
    """For Conv -> depthwise -> Conv: the first pair, the chain, the second pair, and the first pair again."""
    model = _EQUALIZED["depthwise_chain"]()
    equalization = _equalization(model)
    plan = _plan(equalization.model, equalization.find_groups(), _Weights(equalization.model))
    first, second = next(tuple(g.heads[0][0].name for g in item) for item in plan if len(item) == 2)
    assert [tuple(g.heads[0][0].name for g in item) for item in plan] == [
        (first,),
        (first, second),
        (second,),
        (first,),
    ]


# --- the weight-math helpers ------------------------------------------------


def test_calc_scale_threshold_forces_unity() -> None:
    """Tiny ranges below ``cle_weight_threshold`` leave the channel unscaled."""
    ranges = np.full((3, 4), 0.01, np.float32)
    assert np.allclose(_calc_scale(ranges, ranges, weight_threshold=0.5, calc_scale_use_threshold=True), 1.0)


def test_calc_scale_handles_zero_range() -> None:
    """A zero range leaves the scale at 1.0 rather than dividing by zero."""
    head = np.zeros((2, 4), np.float32)
    tail = np.full((2, 4), 3.0, np.float32)
    scale = _calc_scale(head, tail, calc_scale_use_threshold=False)
    assert np.all(np.isfinite(scale))
    assert np.allclose(scale, 1.0)


def test_calc_scale_balances_the_two_ranges() -> None:
    """The scale brings the head and the tail range of a channel to their geometric mean."""
    head = np.array([4.0, 1.0], np.float32)
    tail = np.array([1.0, 4.0], np.float32)
    scale = _calc_scale(head, tail, calc_scale_use_threshold=False)
    assert np.allclose(scale, [0.5, 2.0])
    assert np.allclose(head * scale, tail / scale)


def test_combine_weight_and_bias_without_a_bias() -> None:
    weights = np.ones((4, 9), np.float32)
    assert _combine_weight_and_bias(weights, None).shape == (4, 9)


# With weights of 1 the ratio of every channel is the bias itself, which selects the four shrink factors.
@pytest.mark.parametrize(("bias_value", "column"), [(1.0, 0.5), (10.0, 2.0), (20.0, 2.0), (100.0, 5.0)])
def test_combine_weight_and_bias_shrinks_the_bias_column(bias_value: float, column: float) -> None:
    """The bias is appended as a column divided by the shrink factor its ratio to the weights selects."""
    weights = np.ones((4, 9), np.float32)
    out = _combine_weight_and_bias(weights, np.full(4, bias_value, np.float32))
    assert np.allclose(out[:, :9], weights)
    assert np.allclose(out[:, 9], column)


def test_combine_weight_and_bias_with_zero_channels() -> None:
    """A channel of all zeros loses its bias; one of partial zeros takes the masked clamp path."""
    weights = np.ones((4, 9), np.float32)
    weights[0] = 0.0
    weights[1, :5] = 0.0
    out = _combine_weight_and_bias(weights, np.full(4, 2.0, np.float32))
    assert np.all(np.isfinite(out))
    assert out[0, 9] == 0.0  # an all-zero channel has no range for the bias to take part in
    assert out[1, 9] != 0.0


# --- a weight that is not an initializer ------------------------------------


def test_a_head_whose_weight_is_computed_is_not_a_head() -> None:
    """The Conv weight comes from a node, so the layer cannot be scaled and CLE leaves the model alone."""
    g = _Graph()
    weight = g.op("Identity", [g.init(g.weight((C, C, 3, 3)))])
    y = g.op("Conv", ["x", weight], group=1, pads=[1, 1, 1, 1])
    model = g.model(X4, [y])
    assert _equalization(model).find_groups() == []
    assert not _changed_initializers(model, _cle(model))


# --- Clip(0, 6) -> Relu, which the ReplaceClip6Relu option runs first --------


def _clip_relu_model(maximum: float = 6.0, extra_consumer: bool = False) -> onnx.ModelProto:
    """``x -> Clip(0, maximum) -> out``; with ``extra_consumer`` an Add reads the bound as well."""
    g = _Graph()
    low, high = g.init(np.array(0.0, np.float32), "cmin"), g.init(np.array(maximum, np.float32), "cmax")
    out = g.op("Clip", ["x", low, high])
    outputs = [g.op("Add", [out, high])] if extra_consumer else [out]
    return g.model(X4, outputs)


def test_replace_all_clip_relu_removes_the_clip_and_its_bounds() -> None:
    eq = _equalization(_clip_relu_model())
    eq.replace_all_clip_relu()
    assert all(n.op_type != "Clip" for n in eq.model.graph.node)
    assert any(n.op_type == "Relu" for n in eq.model.graph.node)
    assert {"cmin", "cmax"}.isdisjoint({i.name for i in eq.model.graph.initializer})


def test_replace_all_clip_relu_keeps_another_clip() -> None:
    eq = _equalization(_clip_relu_model(maximum=3.0))
    eq.replace_all_clip_relu()
    assert any(n.op_type == "Clip" for n in eq.model.graph.node)
    assert {"cmin", "cmax"} <= {i.name for i in eq.model.graph.initializer}


def test_replace_all_clip_relu_keeps_a_bound_another_node_reads() -> None:
    eq = _equalization(_clip_relu_model(extra_consumer=True))
    eq.replace_all_clip_relu()
    assert "cmax" in {i.name for i in eq.model.graph.initializer}
