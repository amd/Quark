#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Unit tests for quark.onnx.optimizations.optimize.Optimizer.

These build minimal ONNX graphs in memory and call each Optimizer method
directly, so pattern-match branches, warning/skip paths and error handling are
exercised without going through the full quantization pipeline (which the
existing test_optimize_all* suites already cover end-to-end).
"""

import logging

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper
from onnx import numpy_helper as nh

from quark.onnx.optimizations.optimize import Optimizer

FLOAT = TensorProto.FLOAT


# ---------------------------------------------------------------------------
# Graph / optimizer construction helpers
# ---------------------------------------------------------------------------
def _make_optimizer(model, op_types_to_quantize=None, nodes_to_quantize=None, nodes_to_exclude=None) -> Optimizer:
    """Optimizer over `model`; op_types defaults to [] so should_quantize_node is False."""
    return Optimizer(
        model,
        op_types_to_quantize=list(op_types_to_quantize) if op_types_to_quantize else [],
        nodes_to_quantize=nodes_to_quantize,
        nodes_to_exclude=nodes_to_exclude,
    )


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


def _bn5(channels, prefix=""):
    """gamma/beta/mean/var initializers for a BatchNormalization node."""
    return [
        _f32(prefix + "g", np.ones(channels)),
        _f32(prefix + "b", np.zeros(channels)),
        _f32(prefix + "mm", np.zeros(channels)),
        _f32(prefix + "mv", np.ones(channels)),
    ]


# ===========================================================================
# Target: Optimizer.should_quantize_node
# ===========================================================================
class TestShouldQuantizeNode:
    def _relu(self):
        model = _model(
            [helper.make_node("Relu", ["x"], ["y"], name="r0")], [_vi("x", [1, 3, 4, 4])], [_vi("y", [1, 3, 4, 4])]
        )
        return _make_optimizer(model, op_types_to_quantize=["Relu"]), model.graph.node[0]

    def test_true_when_type_matches_and_no_filters(self):
        opt, node = self._relu()
        assert opt.should_quantize_node(node) is True

    @pytest.mark.parametrize(
        "kwargs",
        [
            pytest.param(
                {"op_types_to_quantize": ["Relu"], "nodes_to_quantize": ["other"]}, id="not_in_nodes_to_quantize"
            ),
            pytest.param({"op_types_to_quantize": ["Relu"], "nodes_to_exclude": ["r0"]}, id="in_nodes_to_exclude"),
        ],
    )
    def test_false_paths(self, kwargs):
        model = _model(
            [helper.make_node("Relu", ["x"], ["y"], name="r0")], [_vi("x", [1, 3, 4, 4])], [_vi("y", [1, 3, 4, 4])]
        )
        opt = _make_optimizer(model, **kwargs)
        assert opt.should_quantize_node(model.graph.node[0]) is False


# ===========================================================================
# Target: Optimizer.convert_bn_to_conv
# ===========================================================================
class TestConvertBnToConv:
    def _model(self, inits, x_vi=True, extra_inputs=()):
        C = 3
        value_info = [_vi("X", [1, C, 4, 4])] if x_vi else []
        bn = helper.make_node("BatchNormalization", ["X", "g", "b", "mm", "mv"], ["Y"], name="bn", epsilon=1e-5)
        return _model(
            [bn],
            [_vi("X", [1, C, 4, 4]), *extra_inputs],
            [_vi("Y", [1, C, 4, 4])],
            inits=inits,
            value_info=value_info,
        )

    def test_bn_folded_to_conv(self):
        opt = _make_optimizer(self._model(_bn5(3)), op_types_to_quantize=["Conv"])
        opt.convert_bn_to_conv()
        assert _op_types(opt.model) == ["Conv"]

    def test_missing_initializer_is_skipped(self):
        # beta/mean/var are graph inputs (not initializers) -> missing_initializer_names
        # is truthy -> warning + continue, while the graph stays a valid DAG.
        model = self._model([_f32("g", np.ones(3))], extra_inputs=[_vi("b", [3]), _vi("mm", [3]), _vi("mv", [3])])
        opt = _make_optimizer(model, op_types_to_quantize=["Conv"])
        opt.convert_bn_to_conv()
        assert _has_op(opt.model, "BatchNormalization")

    def test_bad_input_shape_is_skipped(self):
        # No 4D value_info for X -> input_shape stays [] -> len != 4 -> warning branch.
        opt = _make_optimizer(self._model(_bn5(3), x_vi=False), op_types_to_quantize=["Conv"])
        opt.convert_bn_to_conv()
        assert _has_op(opt.model, "BatchNormalization")

    def test_weight_generation_failure_is_caught(self):
        # Mismatched gamma/beta lengths make the folded-weight math raise, hitting the
        # try/except guard; the BN is left in place.
        inits = [_f32("g", np.ones(5)), _f32("b", np.zeros(3)), _f32("mm", np.zeros(3)), _f32("mv", np.ones(3))]
        opt = _make_optimizer(self._model(inits), op_types_to_quantize=["Conv"])
        opt.convert_bn_to_conv()
        assert _has_op(opt.model, "BatchNormalization")


# ===========================================================================
# Target: Optimizer.convert_reduce_mean_to_global_avg_pool
# ===========================================================================
class TestConvertReduceMean:
    @pytest.mark.parametrize("opset,two_inputs", [(13, False), (18, True)], ids=["single_input", "two_input_opset18"])
    def test_reduce_mean_becomes_global_avg_pool(self, opset, two_inputs):
        X, Y = _vi("X", [1, 3, 4, 4]), _vi("Y", [1, 3, 1, 1])
        if two_inputs:
            axes = nh.from_array(np.array([2, 3], dtype=np.int64), "axes")
            rm = helper.make_node("ReduceMean", ["X", "axes"], ["Y"], name="rm", keepdims=1)
            model = _model([rm], [X], [Y], inits=[axes], opset=opset)
        else:
            rm = helper.make_node("ReduceMean", ["X"], ["Y"], name="rm", axes=[2, 3], keepdims=1)
            model = _model([rm], [X], [Y], opset=opset)
        opt = _make_optimizer(model, op_types_to_quantize=["ReduceMean"])
        opt.convert_reduce_mean_to_global_avg_pool()
        assert _op_types(opt.model) == ["GlobalAveragePool"]


# ===========================================================================
# Target: Optimizer.split_large_kernel_pool
# ===========================================================================
class TestSplitLargeKernelPool:
    def _gap_model(self, shape, name="gap", with_vi=True):
        vi = [_vi("X", shape)] if with_vi else []
        gap = helper.make_node("GlobalAveragePool", ["X"], ["Y"], name=name)
        out_shape = [1, shape[1], 1, 1] if len(shape) == 4 else [1, 1]
        return _model([gap], [_vi("X", shape)], [_vi("Y", out_shape)], value_info=vi)

    def test_large_kernel_is_split(self):
        # 24*24 = 576 > 512; factors(24) -> (4, 6), 4*6 = 24 <= 512 -> split happens.
        opt = _make_optimizer(self._gap_model([1, 3, 24, 24]), op_types_to_quantize=["GlobalAveragePool"])
        opt.split_large_kernel_pool()
        assert _has_op(opt.model, "AveragePool")

    def test_unnamed_node_is_still_split(self):
        # Empty node name -> the `if not node.name` branch assigns it from output[0].
        opt = _make_optimizer(self._gap_model([1, 3, 24, 24], name=""), op_types_to_quantize=["GlobalAveragePool"])
        opt.split_large_kernel_pool()
        assert _has_op(opt.model, "AveragePool")

    @pytest.mark.parametrize(
        "shape,with_vi",
        [
            pytest.param([1, 3, 4, 4], True, id="small_kernel"),
            pytest.param([1, 3, 24, 24], False, id="missing_shape"),
            pytest.param([1, 512], True, id="not_4d"),
            pytest.param([1, 3, 23, 23], True, id="prime_still_too_large"),
        ],
    )
    def test_not_split(self, shape, with_vi):
        # small: under threshold. missing_shape: no value_info -> kw/kh None. not_4d:
        # value_info present but not rank-4. prime 23*23=529>512 but factors(23)->(1,23)
        # leave a 23*23 sub-kernel still > 512, so the "still too large" branch skips.
        opt = _make_optimizer(self._gap_model(shape, with_vi=with_vi), op_types_to_quantize=["GlobalAveragePool"])
        opt.split_large_kernel_pool()
        assert not _has_op(opt.model, "AveragePool")


# ===========================================================================
# Target: Optimizer.convert_split_to_slice
# ===========================================================================
class TestConvertSplitToSlice:
    def test_split_with_attr_single_input(self):
        outs = [_vi("o0", [1, 2, 4, 4]), _vi("o1", [1, 2, 4, 4])]
        sp = helper.make_node("Split", ["X"], ["o0", "o1"], name="sp", axis=1, split=[2, 2])
        opt = _make_optimizer(_model([sp], [_vi("X", [1, 4, 4, 4])], outs, opset=12), op_types_to_quantize=["Split"])
        opt.convert_split_to_slice()
        assert _has_op(opt.model, "Slice") and not _has_op(opt.model, "Split")

    def test_split_with_initializer_two_inputs(self):
        outs = [_vi("o0", [1, 2, 4, 4]), _vi("o1", [1, 2, 4, 4])]
        splits = nh.from_array(np.array([2, 2], dtype=np.int64), "splits")
        sp = helper.make_node("Split", ["X", "splits"], ["o0", "o1"], name="sp", axis=1)
        opt = _make_optimizer(
            _model([sp], [_vi("X", [1, 4, 4, 4])], outs, inits=[splits]), op_types_to_quantize=["Split"]
        )
        opt.convert_split_to_slice()
        assert _has_op(opt.model, "Slice")

    @pytest.mark.parametrize(
        "inputs,extra_graph_inputs,inits",
        [
            # single input, no `split` attribute -> warning + break
            pytest.param(["X"], [], [], id="attr_missing"),
            # 2 inputs but split tensor is a graph input, not an initializer -> break
            pytest.param(["X", "splits"], [_vi("splits", [2], TensorProto.INT64)], [], id="split_not_initializer"),
            # 3 inputs -> unsupported input count -> break
            pytest.param(
                ["X", "a", "b"],
                [],
                [
                    nh.from_array(np.array([2, 2], dtype=np.int64), "a"),
                    nh.from_array(np.array([1], dtype=np.int64), "b"),
                ],
                id="too_many_inputs",
            ),
        ],
    )
    def test_split_skipped_paths(self, inputs, extra_graph_inputs, inits):
        outs = [_vi("o0", [1, 2, 4, 4]), _vi("o1", [1, 2, 4, 4])]
        sp = helper.make_node("Split", inputs, ["o0", "o1"], name="sp", axis=1)
        opt = _make_optimizer(
            _model([sp], [_vi("X", [1, 4, 4, 4]), *extra_graph_inputs], outs, inits=inits, opset=12),
            op_types_to_quantize=["Split"],
        )
        opt.convert_split_to_slice()
        assert _has_op(opt.model, "Split")


# ===========================================================================
# Target: Optimizer.convert_clip_to_relu
# ===========================================================================
class TestConvertClipToRelu:
    @pytest.mark.parametrize("cmin,expected", [(0.0, "Relu"), (-1.0, "Clip")], ids=["min_zero", "negative_min"])
    def test_clip_from_initializers(self, cmin, expected):
        # min >= 0 converts to Relu (para_type 1); a negative min is left as Clip.
        clip = helper.make_node("Clip", ["X", "cmin", "cmax"], ["Y"], name="clip")
        inits = [_f32("cmin", cmin), _f32("cmax", 6.0)]
        opt = _make_optimizer(
            _model([clip], [_vi("X", [1, 3, 4, 4])], [_vi("Y", [1, 3, 4, 4])], inits=inits),
            op_types_to_quantize=["Clip"],
        )
        opt.convert_clip_to_relu()
        assert _op_types(opt.model) == [expected]

    @pytest.mark.parametrize("producer", ["Constant", "Identity"], ids=["from_constant", "from_identity"])
    def test_clip_min_max_from_nodes(self, producer):
        # para_type == 2: min/max are produced by other nodes (Constant or Identity)
        # rather than by initializers; both producer kinds must be cleaned up.
        X, Y = _vi("X", [1, 3, 4, 4]), _vi("Y", [1, 3, 4, 4])
        if producer == "Constant":
            nodes = [
                helper.make_node(
                    "Constant", [], ["cmin"], name="cmin_node", value=helper.make_tensor("v", FLOAT, [], [0.0])
                ),
                helper.make_node(
                    "Constant", [], ["cmax"], name="cmax_node", value=helper.make_tensor("v2", FLOAT, [], [6.0])
                ),
            ]
            inits = []
        else:
            nodes = [
                helper.make_node("Identity", ["mn_src"], ["cmin"], name="idmin"),
                helper.make_node("Identity", ["mx_src"], ["cmax"], name="idmax"),
            ]
            inits = [_f32("mn_src", 0.0), _f32("mx_src", 6.0)]
        nodes.append(helper.make_node("Clip", ["X", "cmin", "cmax"], ["Y"], name="clip"))
        opt = _make_optimizer(_model(nodes, [X], [Y], inits=inits), op_types_to_quantize=["Clip"])
        opt.convert_clip_to_relu()
        assert _has_op(opt.model, "Relu") and not _has_op(opt.model, "Clip")


# ===========================================================================
# Target: Optimizer.fuse_instance_norm
# ===========================================================================
class TestFuseInstanceNorm:
    # (name, op_type, inputs, outputs) for the full InstanceNorm subgraph, in build order.
    _SPECS = [
        ("gap_mean", "GlobalAveragePool", ["X"], ["gap_mean"]),
        ("sub1", "Sub", ["X", "gap_mean"], ["sub1_out"]),
        ("mul2", "Mul", ["sub1_out", "sub1_out"], ["mul2_out"]),
        ("gap0", "GlobalAveragePool", ["mul2_out"], ["gap0_out"]),
        ("add1", "Add", ["gap0_out", "eps"], ["add1_out"]),
        ("sqr0", "Sqrt", ["add1_out"], ["sqrt_out"]),
        ("rec0", "Reciprocal", ["sqrt_out"], ["rec_out"]),
        ("mul1", "Mul", ["rec_out", "weight"], ["mul1_out"]),
        ("gap_mean2", "GlobalAveragePool", ["X"], ["gap_mean2"]),
        ("mul0", "Mul", ["gap_mean2", "mul1_out"], ["mul0_out"]),
        ("sub0", "Sub", ["bias", "mul0_out"], ["sub0_out"]),
        ("mulA", "Mul", ["X", "mul1_out"], ["mulA_out"]),
        ("add0", "Add", ["mulA_out", "sub0_out"], ["Y"]),
    ]

    def _instance_norm_model(self, break_at=None):
        # break_at replaces one node with a Relu so the chained op-type checks fail there.
        C = 3
        inits = [
            _f32("bias", np.random.rand(1, C, 1, 1)),
            _f32("weight", np.random.rand(1, C, 1, 1)),
            _f32("eps", np.array(1e-5)),
        ]
        nodes = []
        for name, op_type, ins, outs in self._SPECS:
            if name == break_at:
                nodes.append(helper.make_node("Relu", [ins[0]], outs, name=name))
            else:
                nodes.append(helper.make_node(op_type, ins, outs, name=name))
        return _model(nodes, [_vi("X", [1, C, 4, 4])], [_vi("Y", [1, C, 4, 4])], inits=inits)

    def test_full_pattern_is_fused(self):
        opt = _make_optimizer(self._instance_norm_model())
        opt.fuse_instance_norm()
        assert _has_op(opt.model, "InstanceNormalization")

    @pytest.mark.parametrize(
        "break_at",
        ["sub1", "mul2", "gap0", "add1", "sqr0", "rec0", "mul1", "mul0"],
    )
    def test_partial_match_bails_out(self, break_at):
        # Breaking any interior node of the chain makes one of the nested op-type checks
        # fail, so matching bails out and nothing is fused. Each break point covers a
        # distinct bail-out branch.
        opt = _make_optimizer(self._instance_norm_model(break_at=break_at))
        opt.fuse_instance_norm()
        assert not _has_op(opt.model, "InstanceNormalization")

    def test_non_matching_graph_is_unchanged(self):
        # An Add whose input is an initializer (its dict entry has no .op_type) is caught
        # by the try/except guard; nothing fuses.
        X, Y = _vi("X", [1, 3]), _vi("Y", [1, 3])
        add = helper.make_node("Add", ["X", "w"], ["Y"], name="add")
        opt = _make_optimizer(_model([add], [X], [Y], inits=[_f32("w", np.ones(3))]))
        opt.fuse_instance_norm()
        assert not _has_op(opt.model, "InstanceNormalization")


# ===========================================================================
# Target: Optimizer.fuse_l2_norm
# ===========================================================================
class TestFuseL2Norm:
    # Build order for the L2-norm subgraph; break_at swaps a node's op type to fail a check.
    _SPECS = [
        ("uns", "Unsqueeze", ["X", "ax0"], ["uns_out"]),
        ("mul", "Mul", ["uns_out", "uns_out"], ["mul_out"]),
        ("red", "ReduceSum", ["mul_out", "ax1"], ["red_out"]),
        ("max", "Max", ["red_out", "eps"], ["max_out"]),
        ("sqrt", "Sqrt", ["max_out"], ["sqrt_out"]),
        ("rec", "Reciprocal", ["sqrt_out"], ["rec_out"]),
        ("l2mul", "Mul", ["uns_out", "rec_out"], ["Y"]),
    ]

    def _l2_norm_model(self, break_at=None):
        inits = [
            _f32("eps", np.array([1e-12])),
            nh.from_array(np.array([1], dtype=np.int64), "ax0"),
            nh.from_array(np.array([2], dtype=np.int64), "ax1"),
        ]
        nodes = []
        for name, op_type, ins, outs in self._SPECS:
            if name == break_at:
                nodes.append(helper.make_node("Relu", [ins[0]], outs, name=name))
            else:
                nodes.append(helper.make_node(op_type, ins, outs, name=name))
        return _model(nodes, [_vi("X", [1, 4])], [_vi("Y", [1, 1, 4])], inits=inits)

    def test_full_pattern_is_fused(self):
        opt = _make_optimizer(self._l2_norm_model())
        opt.fuse_l2_norm()
        assert _has_op(opt.model, "LpNormalization")

    @pytest.mark.parametrize("break_at", ["mul", "max", "sqrt"])
    def test_partial_match_bails_out(self, break_at):
        # Breaking an interior node fails one of the nested checks; nothing is fused.
        opt = _make_optimizer(self._l2_norm_model(break_at=break_at))
        opt.fuse_l2_norm()
        assert not _has_op(opt.model, "LpNormalization")

    def test_mul_input_from_initializer_hits_exception_guard(self):
        # A Mul input is an initializer -> its dict entry has no .op_type -> the
        # try/except guard swallows it; graph unchanged.
        X, Y = _vi("X", [1, 4]), _vi("Y", [1, 4])
        mul = helper.make_node("Mul", ["X", "w"], ["Y"], name="mul")
        opt = _make_optimizer(_model([mul], [X], [Y], inits=[_f32("w", np.ones(4))]))
        opt.fuse_l2_norm()
        assert not _has_op(opt.model, "LpNormalization") and _has_op(opt.model, "Mul")

    def test_max_input_not_reducesum_does_not_reference_unbound_local(self):
        # Bug-A guard: when Max's first input is not ReduceSum, red_inp_0_node must
        # never be referenced before assignment. Before the fix the `if red_inp_0_node`
        # check sat outside the ReduceSum block and raised an UnboundLocalError that the
        # outer try/except swallowed into a debug log. quark's ScreenLogger uses its own
        # non-propagating handler, so we attach a capture handler to distinguish the two
        # paths -- the final graph state alone is identical.
        from quark.onnx.optimizations import optimize as optimize_mod

        messages: list[str] = []

        class _Capture(logging.Handler):
            def emit(self, record):
                messages.append(record.getMessage())

        module_logger = optimize_mod.logger.logger
        handler = _Capture()
        module_logger.addHandler(handler)
        prev_level = module_logger.level
        module_logger.setLevel(logging.DEBUG)
        try:
            X, Y = _vi("X", [1, 4]), _vi("Y", [1, 4])
            inits = [_f32("eps", np.array([1e-12])), nh.from_array(np.array([1], dtype=np.int64), "ax0")]
            n = [
                helper.make_node("Unsqueeze", ["X", "ax0"], ["uns_out"], name="uns"),
                helper.make_node("Identity", ["uns_out"], ["idt_out"], name="idt"),
                helper.make_node("Max", ["idt_out", "eps"], ["max_out"], name="max"),
                helper.make_node("Sqrt", ["max_out"], ["sqrt_out"], name="sqrt"),
                helper.make_node("Reciprocal", ["sqrt_out"], ["rec_out"], name="rec"),
                helper.make_node("Mul", ["uns_out", "rec_out"], ["Y"], name="l2mul"),
            ]
            opt = _make_optimizer(_model(n, [X], [Y], inits=inits))
            opt.fuse_l2_norm()
        finally:
            module_logger.removeHandler(handler)
            module_logger.setLevel(prev_level)

        assert not _has_op(opt.model, "LpNormalization")
        assert _has_op(opt.model, "Max")  # graph left intact
        joined = "\n".join(messages)
        assert "not associated with a value" not in joined
        assert "red_inp_0_node" not in joined


# ===========================================================================
# Target: Optimizer.fold_batch_norm
# ===========================================================================
class TestFoldBatchNorm:
    # weight shape and channel count per target op type.
    _CFG = {"Gemm": ((4, 4), 4, [1, 4]), "ConvTranspose": ((2, 3, 1, 1), 3, [1, 2, 4, 4])}

    def _target_bn(
        self, target="Gemm", attrs=None, has_bias=False, absent=None, weight_as_init=True, wrong_bn_inputs=False
    ):
        """A <target> -> BatchNormalization graph, with knobs for the fold branches."""
        w_shape, ch, x_shape = self._CFG[target]
        X, Y = _vi("X", x_shape), _vi("Y", [1, ch] + x_shape[2:])
        graph_inputs = [X]
        inits = []
        if weight_as_init:
            inits.append(_f32("w", np.random.rand(*w_shape)))
        else:
            graph_inputs.append(_vi("w", list(w_shape)))
        target_inputs = ["X", "w"]
        if has_bias:
            inits.append(_f32("tb", np.random.rand(ch)))
            target_inputs.append("tb")
        # gamma/beta/mean/var: `absent` makes one of them a graph input instead of an
        # initializer; wrong_bn_inputs drops mean/var entirely (a 3-input BN).
        bn_names = ["g", "b"] if wrong_bn_inputs else ["g", "b", "mm", "mv"]
        defaults = {"g": np.ones(ch), "b": np.zeros(ch), "mm": np.zeros(ch), "mv": np.ones(ch)}
        for name in bn_names:
            if name == absent:
                graph_inputs.append(_vi(name, [ch]))
            else:
                inits.append(_f32(name, defaults[name]))
        attrs = dict(attrs or {})
        if target == "Gemm":
            attrs.setdefault("transB", 1)  # folding assumes weight is [out, in]
        target_node = helper.make_node(target, target_inputs, ["t_out"], name="t", **attrs)
        bn = helper.make_node("BatchNormalization", ["t_out", *bn_names], ["Y"], name="bn", epsilon=1e-5)
        return _model([target_node, bn], graph_inputs, [Y], inits=inits)

    @pytest.mark.parametrize(
        "target,kwargs",
        [
            pytest.param("Gemm", {"has_bias": True}, id="gemm_with_bias"),
            pytest.param("ConvTranspose", {"absent": "g"}, id="convtranspose_gamma_none"),
            pytest.param("ConvTranspose", {"absent": "b"}, id="convtranspose_beta_none"),
        ],
    )
    def test_target_bn_is_folded(self, target, kwargs):
        # Folds across Gemm (with bias -> zero-bias creation skipped) and ConvTranspose
        # (absent gamma/beta -> the `is None` math branch). test_target_with_extra_consumer
        # additionally covers the plain Gemm fold path.
        opt = _make_optimizer(self._target_bn(target, **kwargs), op_types_to_quantize=["Conv"])
        opt.fold_batch_norm()
        assert not _has_op(opt.model, "BatchNormalization") and _has_op(opt.model, target)

    def test_target_with_extra_consumer_reroutes_inputs(self):
        # Gemm feeds both BN and another Relu -> the child-rerouting loop runs.
        X, Y, Y2 = _vi("X", [1, 4]), _vi("Y", [1, 4]), _vi("Y2", [1, 4])
        inits = [_f32("w", np.random.rand(4, 4)), *_bn5(4)]
        gemm = helper.make_node("Gemm", ["X", "w"], ["t_out"], name="t", transB=1)
        bn = helper.make_node("BatchNormalization", ["t_out", "g", "b", "mm", "mv"], ["Y"], name="bn", epsilon=1e-5)
        extra = helper.make_node("Relu", ["t_out"], ["Y2"], name="extra")
        opt = _make_optimizer(_model([gemm, bn, extra], [X], [Y, Y2], inits=inits), op_types_to_quantize=["Conv"])
        opt.fold_batch_norm()
        assert not _has_op(opt.model, "BatchNormalization") and _has_op(opt.model, "Gemm")

    @pytest.mark.parametrize(
        "target,kwargs",
        [
            pytest.param("Gemm", {"attrs": {"transB": 0}}, id="gemm_transB0"),
            pytest.param("Gemm", {"weight_as_init": False}, id="weight_not_initializer"),
            pytest.param("Gemm", {"absent": "mm"}, id="missing_mean"),
            pytest.param("Gemm", {"wrong_bn_inputs": True}, id="wrong_bn_input_count"),
            pytest.param("ConvTranspose", {"attrs": {"group": 2}}, id="convtranspose_group"),
        ],
    )
    def test_unfoldable_target_is_skipped(self, target, kwargs):
        # transB=0, a non-initializer weight, missing mean/var, a 3-input BN, or a grouped
        # ConvTranspose are all unsupported -> BN kept.
        opt = _make_optimizer(self._target_bn(target, **kwargs), op_types_to_quantize=["Conv"])
        opt.fold_batch_norm()
        assert _has_op(opt.model, "BatchNormalization")

    @pytest.mark.parametrize(
        "parent_producer",
        [pytest.param("Relu", id="non_target_parent"), pytest.param(None, id="isolated")],
    )
    def test_non_foldable_parent_is_skipped(self, parent_producer):
        X, Y = _vi("X", [1, 3, 4, 4]), _vi("Y", [1, 3, 4, 4])
        inits = _bn5(3)
        if parent_producer is None:
            # BN reads a graph input directly -> get_parent None.
            nodes = [helper.make_node("BatchNormalization", ["X", "g", "b", "mm", "mv"], ["Y"], name="bn")]
        else:
            nodes = [
                helper.make_node(parent_producer, ["X"], ["r"], name="relu"),
                helper.make_node("BatchNormalization", ["r", "g", "b", "mm", "mv"], ["Y"], name="bn"),
            ]
        opt = _make_optimizer(_model(nodes, [X], [Y], inits=inits), op_types_to_quantize=["Conv"])
        opt.fold_batch_norm()
        assert _has_op(opt.model, "BatchNormalization")


# ===========================================================================
# Target: Optimizer.fold_batch_norm_after_concat
# ===========================================================================
class TestFoldBatchNormAfterConcat:
    def _concat_bn(self, grandparents, bn_inits=None, extra_consumer=False, out_channels=4):
        """grandparents: list of (op_type, extra_kwargs, has_bias) feeding a Concat -> BN."""
        X = _vi("X", [1, 2, 4, 4])
        Y = _vi("Y", [1, out_channels, 4, 4])
        inits = list(bn_inits if bn_inits is not None else _bn5(out_channels))
        nodes = []
        concat_inputs = []
        for i, (op_type, kwargs, has_bias) in enumerate(grandparents):
            w_name = f"w{i}"
            if op_type == "ConvTranspose":
                inits.append(_f32(w_name, np.random.rand(2, 2, 1, 1)))
            elif op_type == "Gemm":
                inits.append(_f32(w_name, np.random.rand(4, 4)))
            else:  # Conv / Relu
                inits.append(_f32(w_name, np.random.rand(2, 2, 1, 1)))
            node_inputs = ["X", w_name] if op_type != "Relu" else ["X"]
            if has_bias:
                inits.append(_f32(f"b{i}", np.zeros(2)))
                node_inputs.append(f"b{i}")
            nodes.append(helper.make_node(op_type, node_inputs, [f"c{i}"], name=f"gp{i}", **kwargs))
            concat_inputs.append(f"c{i}")
        nodes.append(helper.make_node("Concat", concat_inputs, ["cat"], name="cat", axis=1))
        nodes.append(
            helper.make_node("BatchNormalization", ["cat", "g", "b", "mm", "mv"], ["Y"], name="bn", epsilon=1e-5)
        )
        outputs = [Y]
        if extra_consumer:
            nodes.append(helper.make_node("Relu", ["cat"], ["Y2"], name="extra"))
            outputs.append(_vi("Y2", [1, out_channels, 4, 4]))
        return _model(nodes, [X], outputs, inits=inits)

    @pytest.mark.parametrize(
        "grandparents,out_channels,absent,extra_consumer",
        [
            pytest.param([("ConvTranspose", {}, False)] * 2, 4, None, False, id="convtranspose"),
            pytest.param([("Gemm", {"transB": 1}, False)] * 2, 8, None, False, id="gemm"),
            pytest.param([("Conv", {}, False)] * 2, 4, "g", False, id="conv_gamma_none"),
            pytest.param([("Conv", {}, False)] * 2, 4, "b", False, id="conv_beta_none"),
            pytest.param([("Conv", {}, True)] * 2, 4, None, True, id="conv_bias_extra_consumer"),
        ],
    )
    def test_concat_bn_is_folded(self, grandparents, out_channels, absent, extra_consumer):
        # Conv / ConvTranspose / Gemm grandparents all fold; absent gamma/beta hits the
        # `is None` math branch; pre-existing bias skips zero-bias creation; an extra
        # Concat consumer exercises the child-rerouting loop.
        bn_inits = None
        if absent is not None:
            defaults = {
                "g": np.ones(out_channels),
                "b": np.zeros(out_channels),
                "mm": np.zeros(out_channels),
                "mv": np.ones(out_channels),
            }
            bn_inits = [_f32(name, defaults[name]) for name in ["g", "b", "mm", "mv"] if name != absent]
        model = self._concat_bn(
            grandparents, bn_inits=bn_inits, extra_consumer=extra_consumer, out_channels=out_channels
        )
        if absent is not None:
            model.graph.input.append(_vi(absent, [out_channels]))
        opt = _make_optimizer(model, op_types_to_quantize=["Relu2NONE"])
        opt.fold_batch_norm_after_concat()
        assert not _has_op(opt.model, "BatchNormalization") and _has_op(opt.model, "Concat")

    @pytest.mark.parametrize(
        "grandparents,bn_inits",
        [
            pytest.param([("Conv", {}, False), ("Relu", {}, False)], None, id="non_target_grandparent"),
            pytest.param(
                [("ConvTranspose", {"group": 2}, False), ("ConvTranspose", {}, False)], None, id="convT_group"
            ),
            pytest.param(
                [("Conv", {}, False), ("Conv", {}, False)],
                [_f32("g", np.ones(4)), _f32("b", np.zeros(4))],
                id="missing_mean_var",
            ),
        ],
    )
    def test_unfoldable_concat_is_skipped(self, grandparents, bn_inits):
        model = self._concat_bn(grandparents, bn_inits=bn_inits)
        if bn_inits is not None:
            model.graph.input.extend([_vi("mm", [4]), _vi("mv", [4])])
        opt = _make_optimizer(model, op_types_to_quantize=["Relu2NONE"])
        opt.fold_batch_norm_after_concat()
        assert _has_op(opt.model, "BatchNormalization")

    def test_grandparent_weight_not_initializer_is_skipped(self):
        # A Concat grandparent whose weight is a graph input (not an initializer) makes
        # target_weight None -> is_foldable False -> BN kept.
        X, Y = _vi("X", [1, 2, 4, 4]), _vi("Y", [1, 4, 4, 4])
        inits = [_f32("w0", np.random.rand(2, 2, 1, 1)), *_bn5(4)]
        nodes = [
            helper.make_node("Conv", ["X", "w0"], ["c0"], name="gp0"),
            helper.make_node("Conv", ["X", "w1"], ["c1"], name="gp1"),  # w1 is a graph input
            helper.make_node("Concat", ["c0", "c1"], ["cat"], name="cat", axis=1),
            helper.make_node("BatchNormalization", ["cat", "g", "b", "mm", "mv"], ["Y"], name="bn", epsilon=1e-5),
        ]
        model = _model(nodes, [X, _vi("w1", [2, 2, 1, 1])], [Y], inits=inits)
        opt = _make_optimizer(model, op_types_to_quantize=["Relu"])
        opt.fold_batch_norm_after_concat()
        assert _has_op(opt.model, "BatchNormalization")

    @pytest.mark.parametrize(
        "weight_shape,folds",
        [((4, 8), False), ((4, 4), True)],
        ids=["non_square_kept", "square_folded"],
    )
    def test_gemm_transb0_folds_only_when_square(self, weight_shape, folds):
        # transB=0 (or a missing transB attribute, e.g. a no-bias nn.Linear export read
        # as 0) is unsupported for non-square weights, but a square weight can still be
        # folded safely, so the BN is removed only in the square case.
        out_ch = weight_shape[1] * 2
        X, Y = _vi("X", [1, 4]), _vi("Y", [1, out_ch])
        rng = np.random.default_rng(0)
        inits = [
            _f32("w0", rng.random(weight_shape)),
            _f32("w1", rng.random(weight_shape)),
            _f32("g", rng.random(out_ch)),
            _f32("b", rng.random(out_ch)),
            _f32("mm", rng.random(out_ch)),
            _f32("mv", rng.random(out_ch) + 0.5),
        ]
        nodes = [
            helper.make_node("Gemm", ["X", "w0"], ["c0"], name="gp0", transB=0),
            helper.make_node("Gemm", ["X", "w1"], ["c1"], name="gp1", transB=0),
            helper.make_node("Concat", ["c0", "c1"], ["cat"], name="cat", axis=1),
            helper.make_node("BatchNormalization", ["cat", "g", "b", "mm", "mv"], ["Y"], name="bn", epsilon=1e-5),
        ]
        opt = _make_optimizer(_model(nodes, [X], [Y], inits=inits), op_types_to_quantize=["Relu"])
        opt.fold_batch_norm_after_concat()
        assert _has_op(opt.model, "BatchNormalization") == (not folds)

    @pytest.mark.parametrize(
        "make_nodes",
        [
            pytest.param("wrong_input_count", id="wrong_input_count"),
            pytest.param("isolated", id="isolated"),
            pytest.param("non_concat_parent", id="non_concat_parent"),
        ],
    )
    def test_bn_shape_and_parent_guards(self, make_nodes):
        X, Y = _vi("X", [1, 3, 4, 4]), _vi("Y", [1, 3, 4, 4])
        if make_nodes == "wrong_input_count":
            inits = [_f32("g", np.ones(4)), _f32("b", np.zeros(4))]
            nodes = [helper.make_node("BatchNormalization", ["X", "g", "b"], ["Y"], name="bn")]
        elif make_nodes == "isolated":
            inits = _bn5(3)
            nodes = [helper.make_node("BatchNormalization", ["X", "g", "b", "mm", "mv"], ["Y"], name="bn")]
        else:  # non_concat_parent: parent is Conv, not Concat
            inits = [_f32("w", np.random.rand(3, 3, 1, 1)), *_bn5(3)]
            nodes = [
                helper.make_node("Conv", ["X", "w"], ["c1"], name="conv1"),
                helper.make_node("BatchNormalization", ["c1", "g", "b", "mm", "mv"], ["Y"], name="bn", epsilon=1e-5),
            ]
        opt = _make_optimizer(_model(nodes, [X], [Y], inits=inits), op_types_to_quantize=["Relu"])
        opt.fold_batch_norm_after_concat()
        assert _has_op(opt.model, "BatchNormalization")


# ===========================================================================
# Target: Optimizer.dedicate_dq_node
# ===========================================================================
class TestDedicateDqNode:
    def _q_dq(self, q_input="X", consumers=2, graph_output=False, parent_op="QuantizeLinear", value_info=False):
        # parent_op: "QuantizeLinear" -> Q feeds DQ; a str -> that op feeds DQ; None -> DQ
        # reads a graph input directly (no producer).
        X = _vi("X", [1, 3, 4, 4])
        inits = [_f32("s", np.array([0.1])), nh.from_array(np.array([0], dtype=np.int8), "z")]
        graph_inputs = [X]
        nodes = []
        outputs = []
        if q_input == "W":
            inits.append(_f32("W", np.random.rand(3, 3, 1, 1)))
        if parent_op is None:
            graph_inputs.append(_vi("dqin", [1, 3, 4, 4]))
            dq_in = "dqin"
        elif parent_op == "QuantizeLinear":
            nodes.append(helper.make_node("QuantizeLinear", [q_input, "s", "z"], ["q_out"], name="Q"))
            dq_in = "q_out"
        else:
            nodes.append(helper.make_node(parent_op, [q_input], ["p_out"], name="P"))
            dq_in = "p_out"
        nodes.append(helper.make_node("DequantizeLinear", [dq_in, "s", "z"], ["dq_out"], name="DQ"))
        for i in range(consumers):
            nodes.append(helper.make_node("Conv", ["X", "dq_out"], [f"Y{i}"], name=f"c{i}"))
            outputs.append(_vi(f"Y{i}", [1, 3, 4, 4]))
        if graph_output:
            outputs.append(_vi("dq_out", [1, 3, 4, 4]))
        if not outputs:
            # No consumer / graph output for dq_out: expose the producer's tensor so the
            # graph still has a valid output while dq_out dangles.
            outputs.append(_vi(dq_in, [1, 3, 4, 4]))
        vi = [_vi("q_out", [3, 3, 1, 1]), _vi("dq_out", [3, 3, 1, 1])] if value_info else []
        return _model(nodes, graph_inputs, outputs, inits=inits, value_info=vi)

    @pytest.mark.parametrize(
        "kwargs,exp_dq,exp_q,exp_vi_delta",
        [
            # shared weight (Q reads an initializer) -> both Q and DQ are duplicated.
            pytest.param({"q_input": "W", "consumers": 2}, 2, 2, 0, id="shared_weight"),
            # shared weight + value_info -> shape-copy branches add 2 value_info entries.
            pytest.param({"q_input": "W", "consumers": 2, "value_info": True}, 2, 2, 2, id="shared_weight_value_info"),
            # activation input (only DQ duplicated, Q stays single) reached via one real
            # consumer + graph output hitting the >= 2 threshold.
            pytest.param({"q_input": "X", "consumers": 1, "graph_output": True}, 2, 1, 0, id="graph_output_consumer"),
        ],
    )
    def test_dq_is_dedicated(self, kwargs, exp_dq, exp_q, exp_vi_delta):
        model = self._q_dq(**kwargs)
        before_vi = len(model.graph.value_info)
        opt = _make_optimizer(model)
        opt.dedicate_dq_node()
        assert _count_op(opt.model, "DequantizeLinear") == exp_dq
        assert _count_op(opt.model, "QuantizeLinear") == exp_q
        assert len(opt.model.graph.value_info) - before_vi == exp_vi_delta

    @pytest.mark.parametrize(
        "kwargs",
        [
            pytest.param({"consumers": 1}, id="single_consumer"),
            pytest.param({"parent_op": "Relu", "consumers": 2}, id="parent_not_quant_op"),
            pytest.param({"consumers": 0}, id="no_consumer"),
            pytest.param({"parent_op": None, "consumers": 2}, id="input_without_producer"),
        ],
    )
    def test_dq_left_unchanged(self, kwargs):
        # Lone consumer, non-Quant parent, no consumer at all, or a DQ reading a graph
        # input directly (no producer) -- none are dedicated.
        opt = _make_optimizer(self._q_dq(q_input="X", **kwargs))
        opt.dedicate_dq_node()
        assert _count_op(opt.model, "DequantizeLinear") == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
