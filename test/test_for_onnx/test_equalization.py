#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Coverage tests for ``quark.onnx.algorithm.cle.equalization``.

All ONNX models are built directly with the ONNX helper API (no PyTorch export).
The tests cover the pure weight-math helpers (``_combine_weight_and_bias``,
``_calc_scale``, ``check_conv_layers_group``) and the ``Equalization`` methods
that drive pattern bookkeeping (``get_head_tail_conv``,
``check_conv_layers_support``, ``replace_clip_relu_with_pattern``,
``replace_all_clip_relu``). The ``Optimizer`` base only stores its args, so an
``Equalization`` can be built around a tiny model and its methods exercised
directly.
"""

import numpy as np
import onnx
import onnx.helper
import onnx.numpy_helper
import pytest
from onnx import TensorProto

from quark.onnx.algorithm.cle.equalization import (
    CLE_PAIR_TYPE,
    Equalization,
    _calc_scale,
    _combine_weight_and_bias,
    _get_trans_b,
    check_conv_layers_group,
)
from quark.onnx.quantization.quant_utils import (
    get_model_node_output_node_name_dict,
    get_model_weight_name_dict,
)


def _conv_node(name="Conv", inputs=("x", "w", "b"), group=1):
    return onnx.helper.make_node("Conv", list(inputs), [f"{name}_out"], name=name, group=group)


def _dicts_for(nodes, inits):
    """Build the (output_name_dict, weight_name_dict) pair the CLE helpers expect."""
    graph = onnx.helper.make_graph(nodes, "g", [], [], initializer=inits)
    return get_model_node_output_node_name_dict(graph), get_model_weight_name_dict(graph)


def _equalization(model) -> Equalization:
    return Equalization(model, ["Conv", "Gemm"], None, None)


def _clip_relu_model(min_val=0.0, max_val=6.0, extra_consumer_of_max=False):
    """input -> Clip(cmin, cmax) -> out, cmin/cmax as initializers.

    When ``extra_consumer_of_max`` is set, an Add node also consumes ``cmax`` so
    the initializer is *not* removed by ``replace_all_clip_relu``.
    """
    inits = [
        onnx.numpy_helper.from_array(np.array(min_val, np.float32), "cmin"),
        onnx.numpy_helper.from_array(np.array(max_val, np.float32), "cmax"),
    ]
    nodes = [onnx.helper.make_node("Clip", ["input", "cmin", "cmax"], ["cout"], name="Clip")]
    outputs = [onnx.helper.make_tensor_value_info("cout", TensorProto.FLOAT, [1, 4])]
    if extra_consumer_of_max:
        nodes.append(onnx.helper.make_node("Add", ["cout", "cmax"], ["aout"], name="Add"))
        outputs = [onnx.helper.make_tensor_value_info("aout", TensorProto.FLOAT, [1, 4])]
    graph = onnx.helper.make_graph(
        nodes,
        "clip",
        [onnx.helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 4])],
        outputs,
        initializer=inits,
    )
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)])
    model.ir_version = 8
    return model


# --- check_conv_layers_group ------------------------------------------------


def test_check_conv_layers_group_plain_conv():
    conv = _conv_node(group=1)
    w = onnx.numpy_helper.from_array(np.zeros((4, 3, 3, 3), np.float32), "w")
    out_d, wt_d = _dicts_for([conv], [w])
    assert check_conv_layers_group(conv, out_d, wt_d) == (True, 1)


def test_check_conv_layers_group_depthwise_supported():
    # group == out_channels and weight in-dim == 1 -> depthwise, supported.
    conv = _conv_node(group=4)
    w = onnx.numpy_helper.from_array(np.zeros((4, 1, 3, 3), np.float32), "w")
    out_d, wt_d = _dicts_for([conv], [w])
    assert check_conv_layers_group(conv, out_d, wt_d) == (True, 4)


def test_check_conv_layers_group_grouped_unsupported():
    # group != 1 but not depthwise (weight in-dim != 1) -> unsupported (hits the False branch).
    conv = _conv_node(group=2)
    w = onnx.numpy_helper.from_array(np.zeros((4, 3, 3, 3), np.float32), "w")
    out_d, wt_d = _dicts_for([conv], [w])
    assert check_conv_layers_group(conv, out_d, wt_d) == (False, 2)


def test_check_conv_layers_group_gemm():
    gemm = onnx.helper.make_node("Gemm", ["x", "w"], ["y"], name="Gemm")
    assert check_conv_layers_group(gemm, {}, {}) == (True, 1)


def test_check_conv_layers_group_unsupported_op():
    relu = onnx.helper.make_node("Relu", ["x"], ["y"], name="Relu")
    assert check_conv_layers_group(relu, {}, {}) == (False, 0)


# --- _get_trans_b -----------------------------------------------------------


def test_get_trans_b_default_and_explicit():
    assert _get_trans_b(onnx.helper.make_node("Gemm", ["a", "b"], ["c"])) == 0
    assert _get_trans_b(onnx.helper.make_node("Gemm", ["a", "b"], ["c"], transB=1)) == 1


# --- _calc_scale ------------------------------------------------------------


def test_calc_scale_threshold_forces_unity():
    # Tiny ranges below weight_threshold collapse the scale back to 1.
    head = np.full((3, 4), 0.01, np.float32)
    tail = np.full((3, 4), 0.01, np.float32)
    scale = _calc_scale(head, tail, weight_threshold=0.5, calc_scale_use_threshold=True)
    assert np.allclose(scale, 1.0)


def test_calc_scale_handles_zero_range():
    # A zero head range leaves the corresponding scale at the default 1.0 (no div-by-zero).
    head = np.zeros((2, 4), np.float32)
    tail = np.full((2, 4), 3.0, np.float32)
    scale = _calc_scale(head, tail, calc_scale_use_threshold=False)
    assert np.all(np.isfinite(scale))


# --- _combine_weight_and_bias -----------------------------------------------


def test_combine_weight_and_bias_none_bias():
    w = np.ones((4, 9), np.float32)
    out = _combine_weight_and_bias(w, None)
    assert out.shape == (4, 9)  # unchanged when there is no bias


def test_combine_weight_and_bias_dense_small_bias():
    # Dense weights, small bias -> concatenates a shrunk bias column.
    w = np.ones((4, 9), np.float32)
    bias = np.array([1.0, 1.0, 1.0, 1.0], np.float32)
    out = _combine_weight_and_bias(w, bias)
    assert out.shape == (4, 10)


def test_combine_weight_and_bias_zero_channels():
    # Channel 0 all-zero, channel 1 partially-zero -> exercises the masked clamp path.
    w = np.ones((4, 9), np.float32)
    w[0] = 0.0
    w[1, :5] = 0.0
    bias = np.array([2.0, 2.0, 2.0, 2.0], np.float32)
    out = _combine_weight_and_bias(w, bias)
    assert out.shape == (4, 10)
    assert np.all(np.isfinite(out))


@pytest.mark.parametrize(
    "bias_val, weight_val",
    # large bias magnitude drives the high-shrink branches (20 / 10 / 5).
    [(100.0, 1.0), (20.0, 1.0), (10.0, 1.0)],
)
def test_combine_weight_and_bias_large_bias_shrink(bias_val, weight_val):
    w = np.full((4, 9), weight_val, np.float32)
    bias = np.full((4,), bias_val, np.float32)
    out = _combine_weight_and_bias(w, bias)
    assert out.shape == (4, 10)


# --- Equalization.get_head_tail_conv ----------------------------------------


def test_get_head_tail_conv_all_pattern_types():
    model = _clip_relu_model()
    eq = _equalization(model)
    h, t = "H", "T"
    assert eq.get_head_tail_conv((CLE_PAIR_TYPE.CONVCONV, h, t)) == (h, t)
    assert eq.get_head_tail_conv((CLE_PAIR_TYPE.CONVRELUCONV, h, "x", t)) == (h, t)
    assert eq.get_head_tail_conv((CLE_PAIR_TYPE.CONVPADRELUCONV, h, "x", "y", t)) == (h, t)
    assert eq.get_head_tail_conv((CLE_PAIR_TYPE.CONVRELUMEANMEANCONV, h, "a", "b", "c", t)) == (h, t)


def test_get_head_tail_conv_unsupported_pattern_raises():
    eq = _equalization(_clip_relu_model())
    with pytest.raises(ValueError):
        eq.get_head_tail_conv((CLE_PAIR_TYPE.OTHER, "H", "T"))


# --- Equalization.check_conv_layers_support ---------------------------------


def test_check_conv_layers_support_true_for_conv_and_gemm():
    conv = _conv_node(group=1)
    gemm = onnx.helper.make_node("Gemm", ["x", "w2"], ["y"], name="Gemm")
    w = onnx.numpy_helper.from_array(np.zeros((4, 3, 3, 3), np.float32), "w")
    eq = _equalization(_clip_relu_model())
    _, wt_d = _dicts_for([conv], [w])
    assert eq.check_conv_layers_support([conv, gemm], {}, wt_d) is True


def test_check_conv_layers_support_true_for_depthwise():
    # group == out_channels and weight in-dim == 1 -> depthwise is still supported.
    conv = _conv_node(group=4)
    w = onnx.numpy_helper.from_array(np.zeros((4, 1, 3, 3), np.float32), "w")
    eq = _equalization(_clip_relu_model())
    _, wt_d = _dicts_for([conv], [w])
    assert eq.check_conv_layers_support([conv], {}, wt_d) is True


def test_check_conv_layers_support_false_for_grouped_conv():
    conv = _conv_node(group=2)
    w = onnx.numpy_helper.from_array(np.zeros((4, 3, 3, 3), np.float32), "w")
    eq = _equalization(_clip_relu_model())
    _, wt_d = _dicts_for([conv], [w])
    assert eq.check_conv_layers_support([conv], {}, wt_d) is False


def test_check_conv_layers_support_false_for_other_op():
    relu = onnx.helper.make_node("Relu", ["x"], ["y"], name="Relu")
    eq = _equalization(_clip_relu_model())
    assert eq.check_conv_layers_support([relu], {}, {}) is False


# --- Equalization.replace_clip_relu_with_pattern ----------------------------


def test_replace_clip_relu_with_pattern_converts_clip6():
    model = _clip_relu_model(0.0, 6.0)
    eq = _equalization(model)
    clip = next(n for n in model.graph.node if n.op_type == "Clip")
    patterns = [(CLE_PAIR_TYPE.CONVCLIPCONV, "conv1", clip, "conv2")]
    out = eq.replace_clip_relu_with_pattern(patterns)
    # The Clip(0,6) pattern is rewritten to a CONVRELUCONV pattern.
    assert out[0][0] == CLE_PAIR_TYPE.CONVRELUCONV
    assert any(n.op_type == "Relu" for n in eq.model.graph.node)


def test_replace_clip_relu_with_pattern_keeps_non_clip6():
    model = _clip_relu_model(0.0, 3.0)  # max != 6 -> not a Relu6
    eq = _equalization(model)
    clip = next(n for n in model.graph.node if n.op_type == "Clip")
    patterns = [(CLE_PAIR_TYPE.CONVCLIPCONV, "conv1", clip, "conv2")]
    out = eq.replace_clip_relu_with_pattern(patterns)
    assert out[0][0] == CLE_PAIR_TYPE.CONVCLIPCONV  # unchanged


# --- Equalization.replace_all_clip_relu -------------------------------------


def test_replace_all_clip_relu_removes_clip_and_inits():
    model = _clip_relu_model(0.0, 6.0)
    eq = _equalization(model)
    eq.replace_all_clip_relu()
    assert all(n.op_type != "Clip" for n in eq.model.graph.node)
    assert any(n.op_type == "Relu" for n in eq.model.graph.node)
    # Both min/max initializers were only used by the Clip, so they are removed.
    assert {"cmin", "cmax"}.isdisjoint({i.name for i in eq.model.graph.initializer})


def test_process_cle_transforms_skips_node_without_initializer_weight():
    # A Conv whose weight is produced by a node (not an initializer) yields an empty
    # weight list from get_weights_node_of_node; the diff loop must skip it rather than
    # IndexError on weight[0]. No pattern is equalized; we only exercise the guard.
    wsrc = onnx.numpy_helper.from_array(np.zeros((4, 3, 3, 3), np.float32), "w_src")
    wgen = onnx.helper.make_node("Identity", ["w_src"], ["w"], name="WGen")
    conv = onnx.helper.make_node("Conv", ["input", "w"], ["out"], name="Conv")
    graph = onnx.helper.make_graph(
        [wgen, conv],
        "dyn_w",
        [onnx.helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 8, 8])],
        [onnx.helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 4, 8, 8])],
        initializer=[wsrc],
    )
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)])
    model.ir_version = 8
    eq = _equalization(model)
    # Must not raise: the Conv's weight is not an initializer -> empty weight list.
    eq.process_cle_transforms(
        [],
        cle_steps=1,
        cle_balance_method="max",
        cle_weight_threshold=0.5,
        cle_scale_append_bias=True,
        cle_scale_use_threshold=True,
    )


def test_replace_all_clip_relu_keeps_shared_initializer():
    # cmax is also consumed by an Add node, so it must survive the Clip->Relu rewrite.
    model = _clip_relu_model(0.0, 6.0, extra_consumer_of_max=True)
    eq = _equalization(model)
    eq.replace_all_clip_relu()
    init_names = {i.name for i in eq.model.graph.initializer}
    assert "cmax" in init_names  # still referenced by Add -> not removed
