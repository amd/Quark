#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Unit tests for quark.onnx.postprocess.simulation.simulate_dpu.SimulateDPU.

These build minimal ONNX graphs in memory and call each SimulateDPU conversion
method directly, so the per-operator DPU-simulation transforms, their shape /
scale branches and warning paths are exercised without going through the full
quantization pipeline.
"""

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper
from onnx import numpy_helper as nh

from quark.onnx.postprocess.simulation.simulate_dpu import SimulateDPU, simulate_transforms

FLOAT = TensorProto.FLOAT


# ---------------------------------------------------------------------------
# Graph / simulator construction helpers
# ---------------------------------------------------------------------------
def _model(nodes, inputs, outputs, inits=None, value_info=None, opset=17) -> onnx.ModelProto:
    graph = helper.make_graph(nodes, "g", inputs, outputs, initializer=inits or [], value_info=value_info or [])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)], ir_version=10)


def _vi(name, shape, dtype=FLOAT):
    return helper.make_tensor_value_info(name, dtype, shape)


def _f32(name, arr):
    return nh.from_array(np.asarray(arr, dtype=np.float32), name)


def _op_types(model):
    return [n.op_type for n in model.graph.node]


def _has_op(model, op_type):
    return any(n.op_type == op_type for n in model.graph.node)


def _count_op(model, op_type):
    return sum(1 for n in model.graph.node if n.op_type == op_type)


def _make_simulator(model, should_quantize_node=None, nodes_to_quantize=None, nodes_to_exclude=None) -> SimulateDPU:
    """SimulateDPU with an all-pass should_quantize_node callback by default."""
    return SimulateDPU(
        model,
        should_quantize_node=should_quantize_node if should_quantize_node is not None else (lambda n: True),
        nodes_to_quantize=nodes_to_quantize,
        nodes_to_exclude=nodes_to_exclude,
    )


# ===========================================================================
# Target: SimulateDPU.should_simulate_node
# ===========================================================================
class TestShouldSimulateNode:
    def _node(self):
        return helper.make_node("Relu", ["x"], ["y"], name="r0")

    def test_true_when_no_filters(self):
        sim = _make_simulator(_model([], [], []), nodes_to_quantize=None, nodes_to_exclude=None)
        assert sim.should_simulate_node(self._node()) is True

    @pytest.mark.parametrize(
        "nodes_to_quantize,nodes_to_exclude",
        [
            pytest.param(["other"], None, id="not_in_nodes_to_quantize"),
            pytest.param(None, ["r0"], id="in_nodes_to_exclude"),
        ],
    )
    def test_false_paths(self, nodes_to_quantize, nodes_to_exclude):
        sim = _make_simulator(
            _model([], [], []), nodes_to_quantize=nodes_to_quantize, nodes_to_exclude=nodes_to_exclude
        )
        assert sim.should_simulate_node(self._node()) is False


# ===========================================================================
# Target: SimulateDPU.convert_leaky_relu_to_dpu_version
# ===========================================================================
class TestConvertLeakyRelu:
    def test_alpha_rounded_to_dpu_value(self):
        X, Y = _vi("x", [1, 3, 4, 4]), _vi("y", [1, 3, 4, 4])
        node = helper.make_node("LeakyRelu", ["x"], ["y"], name="lr", alpha=0.1)
        sim = _make_simulator(_model([node], [X], [Y]))
        sim.convert_leaky_relu_to_dpu_version()
        alpha = next(a.f for a in sim.model.graph.node[0].attribute if a.name == "alpha")
        assert alpha == round(0.1 * 256) / 256  # dpu_leaky_relu_alpha

    def test_no_alpha_attribute_is_left_unchanged(self):
        X, Y = _vi("x", [1, 3, 4, 4]), _vi("y", [1, 3, 4, 4])
        node = helper.make_node("LeakyRelu", ["x"], ["y"], name="lr")
        sim = _make_simulator(_model([node], [X], [Y]))
        sim.convert_leaky_relu_to_dpu_version()
        assert not any(a.name == "alpha" for a in sim.model.graph.node[0].attribute)


# ===========================================================================
# Target: SimulateDPU.convert_sigmoid_to_hard_sigmoid
# ===========================================================================
class TestConvertSigmoid:
    def test_sigmoid_becomes_hard_sigmoid(self):
        X, Y = _vi("x", [1, 3, 4, 4]), _vi("y", [1, 3, 4, 4])
        node = helper.make_node("Sigmoid", ["x"], ["y"], name="sig")
        sim = _make_simulator(_model([node], [X], [Y]))
        sim.convert_sigmoid_to_hard_sigmoid()
        assert _op_types(sim.model) == ["HardSigmoid"]
        alpha = next(a.f for a in sim.model.graph.node[0].attribute if a.name == "alpha")
        assert np.isclose(alpha, 1.0 / 6.0)


# ===========================================================================
# Target: SimulateDPU.convert_hard_sigmoid_to_dpu_version / insert_mul
# ===========================================================================
class TestConvertHardSigmoid:
    def test_hard_sigmoid_gets_mul_rescale(self):
        # alpha=1/6 satisfies check_hard_sigmoid_condition -> insert_mul adds Constant+Mul.
        X, Y = _vi("x", [1, 3, 4, 4]), _vi("y", [1, 3, 4, 4])
        node = helper.make_node("HardSigmoid", ["x"], ["y"], name="hs", alpha=1.0 / 6.0)
        sim = _make_simulator(_model([node], [X], [Y]))
        sim.convert_hard_sigmoid_to_dpu_version()
        assert _has_op(sim.model, "Mul")
        assert _has_op(sim.model, "Constant")

    def test_insert_mul_names_unnamed_node_from_output(self):
        # A node without a name hits the `if not node.name` branch in insert_mul.
        X, Y = _vi("x", [1, 3, 4, 4]), _vi("y", [1, 3, 4, 4])
        node = helper.make_node("HardSigmoid", ["x"], ["y"], alpha=1.0 / 6.0)  # no name
        sim = _make_simulator(_model([node], [X], [Y]))
        sim.convert_hard_sigmoid_to_dpu_version()
        hs = next(n for n in sim.model.graph.node if n.op_type == "HardSigmoid")
        assert hs.name  # name was assigned from output


# ===========================================================================
# Target: SimulateDPU.convert_avg_pool_to_dpu_version
# ===========================================================================
class TestConvertAvgPool:
    def _avgpool_model(self, kernel, shape=(1, 3, 32, 32), with_vi=False, dq_predecessor=False):
        X = _vi("x", list(shape))
        Y = _vi("y", [1, shape[1], 1, 1])
        nodes = []
        inits = []
        value_info = []
        pool_in = "x"
        if dq_predecessor:
            inits.append(_f32("s", [0.1]))
            inits.append(nh.from_array(np.array([0], dtype=np.int8), "z"))
            nodes.append(helper.make_node("DequantizeLinear", ["xq", "s", "z"], ["dq_out"], name="dq"))
            pool_in = "dq_out"
        nodes.append(helper.make_node("AveragePool", [pool_in], ["y"], name="ap", kernel_shape=list(kernel)))
        if with_vi:
            value_info = [_vi(pool_in if not dq_predecessor else "xq", list(shape))]
        return _model(nodes, [X], [Y], inits=inits, value_info=value_info)

    @pytest.mark.parametrize(
        "k", [3, 5, 6, 7, 14, 8, 300], ids=["3x3", "5x5", "6x6", "7x7", "14x14", "generic", "over_255"]
    )
    def test_avgpool_rescaled_for_square_kernels(self, k):
        # Each square kernel size hits a distinct scale branch: 3/5/6/7/14 fixed, the
        # generic power-of-two search, and >255 which returns scale 1.0.
        model = self._avgpool_model((k, k))
        sim = _make_simulator(model)
        sim.convert_avg_pool_to_dpu_version()
        assert _has_op(sim.model, "Mul")

    def test_avgpool_two_level_dq_predecessor(self):
        # x -> Relu -> DequantizeLinear -> AveragePool: the DQ walk descends two levels
        # (DQ input -> producer node) to resolve the real input name.
        X, Y = _vi("xq", [1, 3, 8, 8]), _vi("y", [1, 3, 1, 1])
        inits = [_f32("s", [0.1]), nh.from_array(np.array([0], dtype=np.int8), "z")]
        nodes = [
            helper.make_node("Relu", ["xq"], ["r"], name="relu"),
            helper.make_node("DequantizeLinear", ["r", "s", "z"], ["dq"], name="dq"),
            helper.make_node("AveragePool", ["dq"], ["y"], name="ap", kernel_shape=[3, 3]),
        ]
        sim = _make_simulator(_model(nodes, [X], [Y], inits=inits, value_info=[_vi("xq", [1, 3, 8, 8])]))
        sim.convert_avg_pool_to_dpu_version()
        assert _has_op(sim.model, "Mul")

    def test_global_avg_pool_with_value_info_rescaled(self):
        X = _vi("x", [1, 3, 7, 7])
        Y = _vi("y", [1, 3, 1, 1])
        gap = helper.make_node("GlobalAveragePool", ["x"], ["y"], name="gap")
        model = _model([gap], [X], [Y], value_info=[_vi("x", [1, 3, 7, 7])])
        sim = _make_simulator(model)
        sim.convert_avg_pool_to_dpu_version()
        assert _has_op(sim.model, "Mul")

    def test_global_avg_pool_without_shape_is_skipped(self):
        # No value_info -> input shape cannot be resolved -> warning + continue.
        X = _vi("x", [1, 3, 7, 7])
        Y = _vi("y", [1, 3, 1, 1])
        gap = helper.make_node("GlobalAveragePool", ["x"], ["y"], name="gap")
        sim = _make_simulator(_model([gap], [X], [Y]))
        sim.convert_avg_pool_to_dpu_version()
        assert not _has_op(sim.model, "Mul")

    def test_avgpool_with_dq_predecessor_rescaled(self):
        # The DequantizeLinear predecessor walk resolves the real input name.
        model = self._avgpool_model((3, 3), dq_predecessor=True)
        sim = _make_simulator(model)
        sim.convert_avg_pool_to_dpu_version()
        assert _has_op(sim.model, "Mul")

    def test_avgpool_non_square_kernel_is_skipped(self):
        model = self._avgpool_model((3, 5))
        sim = _make_simulator(model)
        sim.convert_avg_pool_to_dpu_version()
        assert not _has_op(sim.model, "Mul")

    def test_avgpool_non_dq_predecessor_breaks_walk(self):
        # Predecessor is a Relu (not DequantizeLinear) -> the walk hits the else-break
        # and resolves the input name from the Relu output.
        X, Y = _vi("x", [1, 3, 8, 8]), _vi("y", [1, 3, 1, 1])
        nodes = [
            helper.make_node("Relu", ["x"], ["r"], name="relu"),
            helper.make_node("AveragePool", ["r"], ["y"], name="ap", kernel_shape=[3, 3]),
        ]
        sim = _make_simulator(_model(nodes, [X], [Y], value_info=[_vi("r", [1, 3, 8, 8])]))
        sim.convert_avg_pool_to_dpu_version()
        assert _has_op(sim.model, "Mul")

    def test_global_avg_pool_non_square_shape_is_skipped(self):
        # value_info present but the H/W dims are not equal -> shape_to_check stays False.
        X = _vi("x", [1, 3, 7, 5])
        Y = _vi("y", [1, 3, 1, 1])
        gap = helper.make_node("GlobalAveragePool", ["x"], ["y"], name="gap")
        sim = _make_simulator(_model([gap], [X], [Y], value_info=[_vi("x", [1, 3, 7, 5])]))
        sim.convert_avg_pool_to_dpu_version()
        assert not _has_op(sim.model, "Mul")

    def test_avgpool_without_kernel_shape_is_skipped(self):
        # AveragePool with no kernel_shape attribute -> shape_to_check stays False.
        X = _vi("x", [1, 3, 8, 8])
        Y = _vi("y", [1, 3, 1, 1])
        ap = helper.make_node("AveragePool", ["x"], ["y"], name="ap")
        sim = _make_simulator(_model([ap], [X], [Y]))
        sim.convert_avg_pool_to_dpu_version()
        assert not _has_op(sim.model, "Mul")

    def test_global_avg_pool_skips_non_matching_value_info(self):
        # A decoy value_info precedes the matching one -> the lookup loop iterates past it.
        X = _vi("x", [1, 3, 7, 7])
        Y = _vi("y", [1, 3, 1, 1])
        gap = helper.make_node("GlobalAveragePool", ["x"], ["y"], name="gap")
        value_info = [_vi("decoy", [1, 1]), _vi("x", [1, 3, 7, 7])]
        sim = _make_simulator(_model([gap], [X], [Y], value_info=value_info))
        sim.convert_avg_pool_to_dpu_version()
        assert _has_op(sim.model, "Mul")


# ===========================================================================
# Target: SimulateDPU.convert_reduce_mean_to_dpu_version
# ===========================================================================
class TestConvertReduceMean:
    def _reduce_mean_model(self, two_inputs, with_vi=True, dq_predecessor=False, opset=17):
        shape = [1, 3, 8, 8]
        X = _vi("x", shape)
        Y = _vi("y", [1, 3, 1, 1])
        nodes = []
        inits = []
        value_info = []
        rm_in = "x"
        if dq_predecessor:
            inits.append(_f32("s", [0.1]))
            inits.append(nh.from_array(np.array([0], dtype=np.int8), "z"))
            nodes.append(helper.make_node("DequantizeLinear", ["xq", "s", "z"], ["dq_out"], name="dq"))
            rm_in = "dq_out"
            vi_name = "xq"
        else:
            vi_name = "x"
        if two_inputs:
            inits.append(nh.from_array(np.array([2, 3], dtype=np.int64), "axes"))
            nodes.append(helper.make_node("ReduceMean", [rm_in, "axes"], ["y"], name="rm", keepdims=1))
        else:
            nodes.append(helper.make_node("ReduceMean", [rm_in], ["y"], name="rm", axes=[2, 3], keepdims=1))
        if with_vi:
            value_info = [_vi(vi_name, shape)]
        return _model(nodes, [X], [Y], inits=inits, value_info=value_info, opset=opset)

    @pytest.mark.parametrize(
        "two_inputs,dq",
        [
            pytest.param(False, False, id="axes_attr"),
            pytest.param(True, False, id="axes_initializer"),
            pytest.param(False, True, id="dq_predecessor"),
        ],
    )
    def test_reduce_mean_rescaled(self, two_inputs, dq):
        model = self._reduce_mean_model(two_inputs=two_inputs, dq_predecessor=dq, opset=13 if two_inputs else 17)
        sim = _make_simulator(model)
        sim.convert_reduce_mean_to_dpu_version()
        assert _has_op(sim.model, "Mul")

    def test_reduce_mean_without_shape_is_skipped(self):
        # No value_info -> input_shape None -> warning branch, no rescale.
        X = _vi("x", [1, 3, 8, 8])
        Y = _vi("y", [1, 3, 1, 1])
        rm = helper.make_node("ReduceMean", ["x"], ["y"], name="rm", axes=[2, 3], keepdims=1)
        sim = _make_simulator(_model([rm], [X], [Y]))
        sim.convert_reduce_mean_to_dpu_version()
        assert not _has_op(sim.model, "Mul")

    def test_reduce_mean_zero_size_axis_is_skipped(self):
        # Reducing over a zero-size dim gives rec == 0 -> unsupported warning, no rescale.
        X = _vi("x", [0, 3, 8, 8])
        Y = _vi("y", [1, 3, 8, 8])
        rm = helper.make_node("ReduceMean", ["x"], ["y"], name="rm", axes=[0], keepdims=1)
        sim = _make_simulator(_model([rm], [X], [Y], value_info=[_vi("x", [0, 3, 8, 8])]))
        sim.convert_reduce_mean_to_dpu_version()
        assert not _has_op(sim.model, "Mul")

    def test_reduce_mean_two_level_dq_predecessor(self):
        # x -> Relu -> DequantizeLinear -> ReduceMean: the DQ walk descends two levels.
        X, Y = _vi("xq", [1, 3, 8, 8]), _vi("y", [1, 3, 1, 1])
        inits = [_f32("s", [0.1]), nh.from_array(np.array([0], dtype=np.int8), "z")]
        nodes = [
            helper.make_node("Relu", ["xq"], ["r"], name="relu"),
            helper.make_node("DequantizeLinear", ["r", "s", "z"], ["dq"], name="dq"),
            helper.make_node("ReduceMean", ["dq"], ["y"], name="rm", axes=[2, 3], keepdims=1),
        ]
        sim = _make_simulator(_model(nodes, [X], [Y], inits=inits, value_info=[_vi("xq", [1, 3, 8, 8])]))
        sim.convert_reduce_mean_to_dpu_version()
        assert _has_op(sim.model, "Mul")

    def test_reduce_mean_non_dq_predecessor_breaks_walk(self):
        # Predecessor is a Relu (not DequantizeLinear) -> the walk hits the else-break.
        X, Y = _vi("x", [1, 3, 8, 8]), _vi("y", [1, 3, 1, 1])
        nodes = [
            helper.make_node("Relu", ["x"], ["r"], name="relu"),
            helper.make_node("ReduceMean", ["r"], ["y"], name="rm", axes=[2, 3], keepdims=1),
        ]
        sim = _make_simulator(_model(nodes, [X], [Y], value_info=[_vi("r", [1, 3, 8, 8])]))
        sim.convert_reduce_mean_to_dpu_version()
        assert _has_op(sim.model, "Mul")

    def test_reduce_mean_skips_non_matching_value_info(self):
        # A decoy value_info precedes the matching one -> the lookup loop iterates past it.
        X, Y = _vi("x", [1, 3, 8, 8]), _vi("y", [1, 3, 1, 1])
        rm = helper.make_node("ReduceMean", ["x"], ["y"], name="rm", axes=[2, 3], keepdims=1)
        value_info = [_vi("decoy", [1, 1]), _vi("x", [1, 3, 8, 8])]
        sim = _make_simulator(_model([rm], [X], [Y], value_info=value_info))
        sim.convert_reduce_mean_to_dpu_version()
        assert _has_op(sim.model, "Mul")

    def test_reduce_mean_two_input_skips_non_matching_initializer(self):
        # A decoy initializer precedes the axes initializer -> the axes lookup iterates past it.
        X, Y = _vi("x", [1, 3, 8, 8]), _vi("y", [1, 3, 1, 1])
        inits = [_f32("decoy", [1.0]), nh.from_array(np.array([2, 3], dtype=np.int64), "axes")]
        rm = helper.make_node("ReduceMean", ["x", "axes"], ["y"], name="rm", keepdims=1)
        sim = _make_simulator(_model([rm], [X], [Y], inits=inits, value_info=[_vi("x", [1, 3, 8, 8])], opset=13))
        sim.convert_reduce_mean_to_dpu_version()
        assert _has_op(sim.model, "Mul")


# ===========================================================================
# Target: SimulateDPU.convert_softmax_to_dpu_version
# ===========================================================================
class TestConvertSoftmax:
    def test_softmax_expanded_into_dpu_ops(self):
        X, Y = _vi("x", [1, 10]), _vi("y", [1, 10])
        node = helper.make_node("Softmax", ["x"], ["y"], name="sm", axis=1)
        sim = _make_simulator(_model([node], [X], [Y], opset=13), nodes_to_exclude=[])
        sim.convert_softmax_to_dpu_version()
        # SimulateDPUSoftmax replaces Softmax with a sequence of ops.
        assert not _has_op(sim.model, "Softmax")
        assert len(sim.model.graph.node) > 1
        assert len(sim.nodes_to_exclude) > 0  # intermediate nodes excluded

    def test_missing_ai_onnx_domain_raises(self):
        # A model without the ai.onnx (default "") opset domain fails get_opset_version.
        X, Y = _vi("x", [1, 10]), _vi("y", [1, 10])
        node = helper.make_node("Softmax", ["x"], ["y"], name="sm", axis=1)
        graph = helper.make_graph([node], "g", [X], [Y])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("com.microsoft", 1)], ir_version=10)
        sim = _make_simulator(model, nodes_to_exclude=[])
        with pytest.raises(ValueError):
            sim.convert_softmax_to_dpu_version()

    def test_softmax_empty_simulation_is_warned_and_kept(self):
        # opset < 7 makes SimulateDPUSoftmax.simulate return [] -> the Softmax is kept
        # and the failure-warning branch runs.
        X, Y = _vi("x", [1, 10]), _vi("y", [1, 10])
        node = helper.make_node("Softmax", ["x"], ["y"], name="sm", axis=1)
        sim = _make_simulator(_model([node], [X], [Y], opset=6), nodes_to_exclude=[])
        sim.convert_softmax_to_dpu_version()
        assert _has_op(sim.model, "Softmax")


# ===========================================================================
# Target: SimulateDPU.convert_instance_norm_to_dpu_version
# ===========================================================================
class TestConvertInstanceNorm:
    def test_instance_norm_becomes_custom_op(self):
        from quark.onnx.quantization.quant_utils import COP_IN_OP_NAME

        X, Y = _vi("x", [1, 3, 4, 4]), _vi("y", [1, 3, 4, 4])
        inits = [_f32("scale", np.ones(3)), _f32("b", np.zeros(3))]
        node = helper.make_node("InstanceNormalization", ["x", "scale", "b"], ["y"], name="in", epsilon=1e-5)
        sim = _make_simulator(_model([node], [X], [Y], inits=inits))
        sim.convert_instance_norm_to_dpu_version()
        assert not _has_op(sim.model, "InstanceNormalization")
        assert _has_op(sim.model, COP_IN_OP_NAME)


# ===========================================================================
# Target: SimulateDPU.convert_clip_to_dpu_version
# ===========================================================================
class TestConvertClip:
    def _clip_model(self, inputs, inits):
        X, Y = _vi("x", [1, 3, 4, 4]), _vi("y", [1, 3, 4, 4])
        node = helper.make_node("Clip", inputs, ["y"], name="c")
        return _model([node], [X], [Y], inits=inits)

    def test_clip_with_initializers_is_clamped(self):
        # min/max from initializers (para_type 1) are clamped to [-128, 127].
        model = self._clip_model(["x", "cmin", "cmax"], [_f32("cmin", 0.0), _f32("cmax", 200.0)])
        sim = _make_simulator(model)
        sim.convert_clip_to_dpu_version()
        cmax = next(i for i in sim.model.graph.initializer if i.name == "cmax")
        assert float(onnx.numpy_helper.to_array(cmax)) == 127.0  # clamped from 200

    def test_clip_skips_non_matching_initializer(self):
        # A decoy initializer precedes cmin/cmax -> the clamp-update loop iterates past it.
        model = self._clip_model(["x", "cmin", "cmax"], [_f32("decoy", 9.0), _f32("cmin", -200.0), _f32("cmax", 6.0)])
        sim = _make_simulator(model)
        sim.convert_clip_to_dpu_version()
        cmin = next(i for i in sim.model.graph.initializer if i.name == "cmin")
        assert float(onnx.numpy_helper.to_array(cmin)) == -128.0  # clamped from -200

    def test_clip_missing_max_gets_default(self):
        # input[2] == "" -> max None -> a default max initializer is appended.
        model = self._clip_model(["x", "cmin", ""], [_f32("cmin", 0.0)])
        sim = _make_simulator(model)
        sim.convert_clip_to_dpu_version()
        assert any(i.name.endswith("_dpu_max") for i in sim.model.graph.initializer)

    def test_clip_missing_min_gets_default(self):
        # input[1] == "" -> min None -> a default min initializer is appended.
        model = self._clip_model(["x", "", "cmax"], [_f32("cmax", 6.0)])
        sim = _make_simulator(model)
        sim.convert_clip_to_dpu_version()
        assert any(i.name.endswith("_dpu_min") for i in sim.model.graph.initializer)

    def test_clip_from_nodes_is_skipped(self):
        # min/max produced by Constant nodes -> para_type 2 -> warning + continue.
        X, Y = _vi("x", [1, 3, 4, 4]), _vi("y", [1, 3, 4, 4])
        cmin = helper.make_node("Constant", [], ["cmin"], name="cmin", value=helper.make_tensor("v", FLOAT, [], [0.0]))
        clip = helper.make_node("Clip", ["x", "cmin"], ["y"], name="c")
        sim = _make_simulator(_model([cmin, clip], [X], [Y]))
        sim.convert_clip_to_dpu_version()
        # No _dpu_min/_dpu_max initializer added, Clip untouched.
        assert not any(i.name.endswith(("_dpu_min", "_dpu_max")) for i in sim.model.graph.initializer)


# ===========================================================================
# Target: simulate_transforms
# ===========================================================================
class TestSimulateTransforms:
    def test_all_transforms_run_end_to_end(self):
        # A graph with several target ops; the default (all True) flags run every pass.
        X = _vi("x", [1, 3, 4, 4])
        Y = _vi("y", [1, 3, 4, 4])
        inits = [_f32("cmin", 0.0), _f32("cmax", 6.0)]
        nodes = [
            helper.make_node("LeakyRelu", ["x"], ["a"], name="lr", alpha=0.1),
            helper.make_node("Sigmoid", ["a"], ["b"], name="sig"),
            helper.make_node("Clip", ["b", "cmin", "cmax"], ["y"], name="c"),
        ]
        model = _model(nodes, [X], [Y], inits=inits)
        out_model, exclude = simulate_transforms(model, lambda n: True, None, [])
        assert not _has_op(out_model, "Sigmoid")  # became HardSigmoid
        assert _has_op(out_model, "HardSigmoid")

    def test_flags_disable_individual_passes(self):
        # Turning a flag off skips that pass: Sigmoid stays when its flag is False.
        X, Y = _vi("x", [1, 3, 4, 4]), _vi("y", [1, 3, 4, 4])
        node = helper.make_node("Sigmoid", ["x"], ["y"], name="sig")
        model = _model([node], [X], [Y])
        out_model, _ = simulate_transforms(
            model,
            lambda n: True,
            None,
            [],
            convert_sigmoid_to_hard_sigmoid=False,
        )
        assert _has_op(out_model, "Sigmoid")

    def test_all_flags_off_is_a_noop(self):
        # Every conversion flag disabled -> the graph is returned untouched.
        X, Y = _vi("x", [1, 3, 4, 4]), _vi("y", [1, 3, 4, 4])
        node = helper.make_node("Sigmoid", ["x"], ["y"], name="sig")
        model = _model([node], [X], [Y])
        out_model, _ = simulate_transforms(
            model,
            lambda n: True,
            None,
            [],
            convert_leaky_relu_to_dpu_version=False,
            convert_sigmoid_to_hard_sigmoid=False,
            convert_hard_sigmoid_to_dpu_version=False,
            convert_avg_pool_to_dpu_version=False,
            convert_reduce_mean_to_dpu_version=False,
            convert_softmax_to_dpu_version=False,
            convert_instance_norm_to_dpu_version=False,
            convert_clip_to_dpu_version=False,
        )
        assert _op_types(out_model) == ["Sigmoid"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
