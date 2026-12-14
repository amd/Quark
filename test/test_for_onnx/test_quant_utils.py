#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Coverage tests for ``quark.onnx.quantization.quant_utils``.

All ONNX models are built directly with the ONNX helper API (no PyTorch export)
so the pure graph-analysis / quantization helpers can be exercised deterministically
on the CPU. Multi-scenario cases use ``pytest.mark.parametrize``.
"""

import math

import numpy as np
import onnx
import onnx.helper
import onnx.numpy_helper
import onnxruntime  # noqa: F401  # imported so quant_utils' QuantType matches ORT's enum identity
import pytest
from onnx import TensorProto
from onnxruntime.quantization.quant_utils import QuantType

from quark.onnx.quantization.quant_utils import (
    ExtendedQuantFormat,
    ExtendedQuantType,
    VitisQuantFormat,
    VitisQuantType,
    _check_type,
    add_or_update_opset_import,
    check_relu_like_node,
    find_int16_scale,
    fp32_nodes,
    get_all_target_nodes,
    get_clip_min_max,
    get_datatype_shape,
    get_exclude_nodes,
    get_matmul_nodes_without_weights,
    get_model_node_name_dict,
    get_model_node_output_node_name_dict,
    get_model_weight_name_dict,
    get_node_from_node_name,
    get_opset_version,
    get_qmin_qmax_for_qType,
    get_qrange_for_qType,
    get_shape_from_tensor,
    get_tensor_type_from_qType,
    get_weight_from_weight_name,
    is_approximately_equal,
    is_leaky_relu_with_alpha,
    is_version_below,
    make_batch_size_dynamic,
    make_batch_size_fixed,
    remove_initializer_from_input,
    skip_node_with_inf_tensor,
)


def _relu_chain_model(names=("r1", "r2", "r3", "r4")) -> onnx.ModelProto:
    """A linear input -> r1 -> r2 -> r3 -> r4 -> out chain of Relu nodes."""
    tensors = ["input", *[f"{n}_out" for n in names]]
    nodes = [onnx.helper.make_node("Relu", [tensors[i]], [tensors[i + 1]], name=names[i]) for i in range(len(names))]
    graph = onnx.helper.make_graph(
        nodes,
        "chain",
        [onnx.helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 4])],
        [onnx.helper.make_tensor_value_info(tensors[-1], TensorProto.FLOAT, [1, 4])],
    )
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)])
    model.ir_version = 8
    return model


# --- small model / node factories -------------------------------------------


def _conv_model(input_shape=[1, 3, 8, 8], oc=4, opset=17) -> onnx.ModelProto:
    w = onnx.numpy_helper.from_array(
        np.random.default_rng(0).normal(0, 0.1, (oc, input_shape[1], 3, 3)).astype(np.float32), "w"
    )
    nodes = [onnx.helper.make_node("Conv", ["input", "w"], ["output"], name="Conv", pads=[1, 1, 1, 1])]
    out_shape = [input_shape[0], oc, input_shape[2], input_shape[3]]
    graph = onnx.helper.make_graph(
        nodes,
        "conv",
        [onnx.helper.make_tensor_value_info("input", TensorProto.FLOAT, input_shape)],
        [onnx.helper.make_tensor_value_info("output", TensorProto.FLOAT, out_shape)],
        initializer=[w],
    )
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", opset)])
    model.ir_version = 8
    return model


def _clip_model_with_initializers(min_val=0.0, max_val=6.0) -> tuple:
    """input -> Clip(min,max) -> out, with min/max as initializers."""
    inits = [
        onnx.numpy_helper.from_array(np.array(min_val, np.float32), "cmin"),
        onnx.numpy_helper.from_array(np.array(max_val, np.float32), "cmax"),
    ]
    clip = onnx.helper.make_node("Clip", ["input", "cmin", "cmax"], ["out"], name="Clip")
    graph = onnx.helper.make_graph(
        [clip],
        "clip",
        [onnx.helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 4])],
        [onnx.helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 4])],
        initializer=inits,
    )
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)])
    model.ir_version = 8
    return model, clip


# --- is_version_below -------------------------------------------------------


def test_is_version_below_true_false():
    assert is_version_below(onnx, "9999.0.0") is True
    assert is_version_below(onnx, "0.0.1") is False


def test_is_version_below_rejects_non_module():
    with pytest.raises(TypeError):
        is_version_below("onnx", "1.0.0")


# --- enum helpers -----------------------------------------------------------


def test_extended_quant_type_from_string_and_str():
    assert ExtendedQuantType.from_string("QInt8") == ExtendedQuantType.QInt8
    assert str(ExtendedQuantType.QUInt16) == "QUInt16"


@pytest.mark.parametrize(
    "member, expected",
    [
        (ExtendedQuantType.QUInt8, TensorProto.UINT8),
        (ExtendedQuantType.QInt8, TensorProto.INT8),
        (ExtendedQuantType.QUInt16, TensorProto.UINT16),
        (ExtendedQuantType.QInt16, TensorProto.INT16),
        (ExtendedQuantType.QInt32, TensorProto.INT32),
        (ExtendedQuantType.QUInt32, TensorProto.UINT32),
        (ExtendedQuantType.QFloat16, TensorProto.FLOAT16),
        (ExtendedQuantType.QBFloat16, TensorProto.BFLOAT16),
        (ExtendedQuantType.QBFP, TensorProto.UNDEFINED),
        (ExtendedQuantType.QMX, TensorProto.UNDEFINED),
    ],
)
def test_extended_quant_type_tensor_type(member, expected):
    assert member.tensor_type == expected


def test_vitis_quant_type_str_and_from_string():
    assert str(VitisQuantType.QInt8) == "QInt8"
    assert VitisQuantType.from_string("QUInt8") == VitisQuantType.QUInt8


def test_extended_quant_format_from_string_and_str():
    assert ExtendedQuantFormat.from_string("QDQ") == ExtendedQuantFormat.QDQ
    assert str(ExtendedQuantFormat.QOperator) == "QOperator"


def test_vitis_quant_format_str_and_from_string():
    assert str(VitisQuantFormat.QDQ) == "QDQ"
    assert VitisQuantFormat.from_string("FixNeuron") == VitisQuantFormat.FixNeuron


# --- _check_type ------------------------------------------------------------


def test_check_type_scalar_and_array_and_tuple():
    assert isinstance(_check_type(5), np.ndarray)  # python scalar -> array
    arr = np.ones((2,), np.float32)
    out = _check_type(arr, 3)  # multiple -> tuple
    assert isinstance(out, tuple) and len(out) == 2


def test_check_type_rejects_non_number():
    with pytest.raises(TypeError):
        _check_type("not-a-number")


# --- get_tensor_type_from_qType ---------------------------------------------


@pytest.mark.parametrize(
    "qtype, expected",
    [
        (QuantType.QUInt8, TensorProto.UINT8),
        (QuantType.QInt8, TensorProto.INT8),
        (ExtendedQuantType.QUInt16, TensorProto.UINT16),
        (ExtendedQuantType.QInt16, TensorProto.INT16),
        (ExtendedQuantType.QUInt32, TensorProto.UINT32),
        (ExtendedQuantType.QInt32, TensorProto.INT32),
        (ExtendedQuantType.QFloat16, TensorProto.FLOAT16),
        (ExtendedQuantType.QBFloat16, TensorProto.BFLOAT16),
        (ExtendedQuantType.QBFP, TensorProto.UNDEFINED),
    ],
)
def test_get_tensor_type_from_qType(qtype, expected):
    assert get_tensor_type_from_qType(qtype) == expected


# --- get_qmin_qmax_for_qType / get_qrange_for_qType -------------------------


def test_get_qmin_qmax_reduce_range_int():
    # reduce_range routes INT8 through the reduced table (-64, 64).
    qmin, qmax = get_qmin_qmax_for_qType(TensorProto.INT8, reduce_range=True)
    assert (int(qmin), int(qmax)) == (-64, 64)


def test_get_qmin_qmax_symmetric_int8():
    qmin, qmax = get_qmin_qmax_for_qType(TensorProto.INT8, symmetric=True)
    assert (int(qmin), int(qmax)) == (-127, 127)


def test_get_qrange_for_qType():
    # range == qmax - qmin for UINT8 is 255.
    assert int(get_qrange_for_qType(TensorProto.UINT8)) == 255


# --- get_datatype_shape / get_shape_from_tensor -----------------------------


def test_get_datatype_shape():
    vi = onnx.helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, None, 8])
    dtype, shape = get_datatype_shape(vi)
    assert dtype == "float32"  # "float" normalized to "float32"
    assert shape == [1, 3, -1, 8]  # dynamic dim -> -1


def test_get_shape_from_tensor():
    vi = onnx.helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, None, 8])
    # dynamic dim (dim_value 0) -> 1
    assert get_shape_from_tensor(vi) == [1, 3, 1, 8]


# --- is_approximately_equal -------------------------------------------------


@pytest.mark.parametrize(
    "a, b, expected",
    [(1.0, 1.0 + 1e-7, True), (1.0, 1.1, False), (None, 1.0, False), (1.0, None, False)],
)
def test_is_approximately_equal(a, b, expected):
    assert is_approximately_equal(a, b) is expected


# --- is_leaky_relu_with_alpha -----------------------------------------------


def test_is_leaky_relu_with_alpha():
    node = onnx.helper.make_node("LeakyRelu", ["x"], ["y"], alpha=0.1)
    assert is_leaky_relu_with_alpha(node, 0.1) is True
    other = onnx.helper.make_node("LeakyRelu", ["x"], ["y"], alpha=0.2)
    assert is_leaky_relu_with_alpha(other, 0.1) is False
    assert is_leaky_relu_with_alpha(onnx.helper.make_node("Relu", ["x"], ["y"]), 0.1) is False


# --- check_relu_like_node ---------------------------------------------------


def test_check_relu_like_node():
    model, _ = _clip_model_with_initializers(0.0, 6.0)
    relu = onnx.helper.make_node("Relu", ["x"], ["y"])
    assert check_relu_like_node(model, relu) is True
    clip = next(n for n in model.graph.node if n.op_type == "Clip")
    assert check_relu_like_node(model, clip) is True  # Clip with min 0
    add = onnx.helper.make_node("Add", ["x", "y"], ["z"])
    assert check_relu_like_node(model, add) is False


# --- get_clip_min_max -------------------------------------------------------


def test_get_clip_min_max_from_initializers():
    model, clip = _clip_model_with_initializers(0.0, 6.0)
    min_v, max_v, kind = get_clip_min_max(model, clip)
    assert (min_v, max_v, kind) == (0.0, 6.0, 1)  # 1 == initializer


def test_get_clip_min_max_from_attributes():
    # Legacy opset-6 Clip carries min/max as attributes (para type 0).
    clip = onnx.helper.make_node("Clip", ["input"], ["out"], name="Clip", min=0.0, max=6.0)
    graph = onnx.helper.make_graph(
        [clip],
        "clip_attr",
        [onnx.helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 4])],
        [onnx.helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 4])],
    )
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 6)])
    model.ir_version = 8
    min_v, max_v, kind = get_clip_min_max(model, clip)
    assert (min_v, max_v, kind) == (0.0, 6.0, 0)  # 0 == attribute


def test_get_clip_min_max_from_constant_node():
    # min comes from a Constant node, max from an Identity-of-initializer (para type 2).
    cmin = onnx.helper.make_node(
        "Constant", [], ["cmin"], value=onnx.helper.make_tensor("v", TensorProto.FLOAT, [], [0.0])
    )
    init = onnx.numpy_helper.from_array(np.array(6.0, np.float32), "raw_max")
    ident = onnx.helper.make_node("Identity", ["raw_max"], ["cmax"], name="Id")
    clip = onnx.helper.make_node("Clip", ["input", "cmin", "cmax"], ["out"], name="Clip")
    graph = onnx.helper.make_graph(
        [cmin, ident, clip],
        "clip_const",
        [onnx.helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 4])],
        [onnx.helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 4])],
        initializer=[init],
    )
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)])
    model.ir_version = 8
    min_v, max_v, kind = get_clip_min_max(model, clip)
    assert kind == 2  # resolved via other nodes
    assert min_v == 0.0 and max_v == 6.0


def test_get_clip_min_max_non_clip_returns_none():
    model = _conv_model()
    relu = onnx.helper.make_node("Relu", ["x"], ["y"])
    assert get_clip_min_max(model, relu) == (None, None, None)


def test_get_clip_min_max_shape1_initializer_returns_scalar():
    # Clip bounds are commonly stored as shape [1] (not 0-D). The value must come back
    # as a Python scalar; a list would break downstream numeric comparisons (min < 0).
    cmin = onnx.numpy_helper.from_array(np.array([0.0], np.float32), "cmin")
    cmax = onnx.numpy_helper.from_array(np.array([6.0], np.float32), "cmax")
    clip = onnx.helper.make_node("Clip", ["input", "cmin", "cmax"], ["out"], name="Clip")
    graph = onnx.helper.make_graph(
        [clip],
        "clip1",
        [onnx.helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 4])],
        [onnx.helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 4])],
        initializer=[cmin, cmax],
    )
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)])
    model.ir_version = 8
    min_v, max_v, kind = get_clip_min_max(model, clip)
    assert (min_v, max_v, kind) == (0.0, 6.0, 1)
    assert min_v < 1.0  # a scalar supports numeric comparison; a list would raise


# --- find_int16_scale -------------------------------------------------------


def test_find_int16_scale_zero():
    assert find_int16_scale(0.0) == (0, 0, 0)


def test_find_int16_scale_nonzero_is_close():
    m, n, diff = find_int16_scale(0.1)
    assert abs(m / 2**n - 0.1) == pytest.approx(diff)
    assert diff < 1e-3  # a 16-bit M/2^N representation is close


def test_find_int16_scale_large_value():
    # Large x: small n values overflow int16 and are skipped, but a valid (m,n) is still found.
    m, n, diff = find_int16_scale(5000.0)
    assert not math.isinf(diff)


# --- make_batch_size_fixed --------------------------------------------------


def test_make_batch_size_fixed():
    model = _conv_model([1, 3, 8, 8])
    out = make_batch_size_fixed(model, 4)
    assert out.graph.input[0].type.tensor_type.shape.dim[0].dim_value == 4
    assert out.graph.output[0].type.tensor_type.shape.dim[0].dim_value == 4


# --- get_opset_version ------------------------------------------------------


def test_get_opset_version():
    assert get_opset_version(_conv_model(opset=17)) == 17


def test_get_opset_version_no_ai_onnx_raises():
    # A model whose only opset is a custom domain has no ai.onnx entry.
    graph = onnx.helper.make_graph([], "empty", [], [])
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("custom.domain", 1)])
    with pytest.raises(ValueError):
        get_opset_version(model)


# --- get_all_target_nodes ---------------------------------------------------


def test_get_all_target_nodes_empty():
    assert get_all_target_nodes(_conv_model(), []) == []


def test_get_all_target_nodes_single_and_regex():
    model = _conv_model()
    # Exact node name plus a ".*" regex that matches "Conv".
    result = get_all_target_nodes(model, ["Conv", "^Co.*"])
    assert "Conv" in result


def test_get_all_target_nodes_regex_without_wildcard_is_dropped():
    # A regex pattern lacking ".*" is warned about and removed; with no other
    # matches this leaves only the single node.
    model = _conv_model()
    result = get_all_target_nodes(model, ["Conv", "^bad"])
    assert result == ["Conv"]


def test_get_all_target_nodes_rejects_bad_type():
    with pytest.raises(TypeError):
        get_all_target_nodes(_conv_model(), [123])


# --- get_model_*_dict helpers -----------------------------------------------


def test_get_model_node_name_dict_unnamed_node_uses_output():
    named = onnx.helper.make_node("Relu", ["a"], ["b"], name="R")
    unnamed = onnx.helper.make_node("Relu", ["b"], ["c"], name="")
    graph = onnx.helper.make_graph([named, unnamed], "g", [], [])
    d = get_model_node_name_dict(graph)
    assert "R" in d  # named by name
    assert "c" in d  # unnamed keyed by its output


def test_get_model_node_name_dict_unnamed_without_output_warns():
    # A node with neither a name nor a usable output[0] only warns (nothing added).
    named = onnx.helper.make_node("Relu", ["a"], ["b"], name="R")
    nameless = onnx.helper.make_node("Relu", ["b"], [""], name="")
    graph = onnx.helper.make_graph([named, nameless], "g", [], [])
    d = get_model_node_name_dict(graph)
    assert set(d) == {"R"}  # only the named node is recorded


def test_get_model_weight_name_dict_duplicate_warns_keeps_first():
    w0 = onnx.numpy_helper.from_array(np.zeros((1,), np.float32), "w")
    w1 = onnx.numpy_helper.from_array(np.ones((1,), np.float32), "w")
    graph = onnx.helper.make_graph([], "g", [], [], initializer=[w0, w1])
    d = get_model_weight_name_dict(graph)
    # First initializer wins; the duplicate only warns (make_graph copies protos,
    # so compare against the stored object / value rather than the local w0).
    assert d["w"] is graph.initializer[0]
    assert onnx.numpy_helper.to_array(d["w"]).item() == 0.0


def test_get_model_node_output_node_name_dict_skips_empty_and_raises_dup():
    # Empty output name is skipped.
    n = onnx.helper.make_node("Dropout", ["x"], ["y", ""], name="Drop")
    graph = onnx.helper.make_graph([n], "g", [], [])
    d = get_model_node_output_node_name_dict(graph)
    assert d == {"y": "y"}

    # Two nodes producing the same output tensor -> ValueError.
    a = onnx.helper.make_node("Relu", ["x"], ["dup"], name="A")
    b = onnx.helper.make_node("Relu", ["x"], ["dup"], name="B")
    dup_graph = onnx.helper.make_graph([a, b], "g", [], [])
    with pytest.raises(ValueError):
        get_model_node_output_node_name_dict(dup_graph)


def test_get_node_from_node_name():
    node = onnx.helper.make_node("Relu", ["x"], ["y"], name="R")
    d = {"R": node}
    assert get_node_from_node_name("R", d) is node
    with pytest.raises(ValueError):
        get_node_from_node_name("missing", d)


def test_get_weight_from_weight_name():
    w = onnx.numpy_helper.from_array(np.zeros((1,), np.float32), "w")
    d = {"w": w}
    assert get_weight_from_weight_name("w", d) is w
    assert get_weight_from_weight_name("missing", d) is None  # warns, returns None


# --- misc model utilities ---------------------------------------------------


def test_add_or_update_opset_import_bumps_and_appends():
    model = _conv_model(opset=17)
    add_or_update_opset_import(model, "", 21)  # existing ai.onnx bumped up
    ai = next(o for o in model.opset_import if o.domain in ("", "ai.onnx"))
    assert ai.version == 21
    add_or_update_opset_import(model, "custom.domain", 3)  # brand-new domain appended
    assert any(o.domain == "custom.domain" and o.version == 3 for o in model.opset_import)


def test_add_or_update_opset_import_keeps_higher_version():
    model = _conv_model(opset=20)
    add_or_update_opset_import(model, "", 17)  # lower request leaves it untouched
    ai = next(o for o in model.opset_import if o.domain in ("", "ai.onnx"))
    assert ai.version == 20


def test_remove_initializer_from_input_old_ir_version():
    model = _conv_model()
    # Mirror a pre-ir4 model that listed initializers as graph inputs.
    model.ir_version = 3
    model.graph.input.append(onnx.helper.make_tensor_value_info("w", TensorProto.FLOAT, [4, 3, 3, 3]))
    out = remove_initializer_from_input(model)
    assert out.ir_version == 7  # bumped
    assert "w" not in [i.name for i in out.graph.input]


def test_fp32_nodes_counts_op_types():
    counts = fp32_nodes(_conv_model())
    assert counts == {"Conv": 1}


def test_fp32_nodes_invalid_input_returns_empty():
    assert fp32_nodes("/nonexistent/model.onnx") == {}


def test_get_exclude_nodes_by_input_node():
    # Quantizing starts at r3 -> everything before it (r1, r2) is excluded.
    model = _relu_chain_model()
    excluded = get_exclude_nodes(model, ["r3"], None)
    assert set(excluded) == {"r1", "r2"}


def test_get_exclude_nodes_by_output_node():
    # Quantizing ends at r2 -> everything after it (r3, r4) is excluded.
    model = _relu_chain_model()
    excluded = get_exclude_nodes(model, None, ["r2"])
    assert set(excluded) == {"r3", "r4"}


def test_get_exclude_nodes_unknown_name_is_ignored():
    model = _relu_chain_model()
    assert get_exclude_nodes(model, ["nope"], None) == []


def test_get_matmul_nodes_without_weights():
    # MatMul whose second input is a graph input (not an initializer) is reported.
    node = onnx.helper.make_node("MatMul", ["input", "other"], ["out"], name="MM")
    graph = onnx.helper.make_graph(
        [node],
        "mm",
        [
            onnx.helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 4]),
            onnx.helper.make_tensor_value_info("other", TensorProto.FLOAT, [4, 4]),
        ],
        [onnx.helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 4])],
    )
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)])
    model.ir_version = 8
    assert get_matmul_nodes_without_weights(model) == ["MM"]


def test_make_batch_size_dynamic():
    model = _conv_model([1, 3, 8, 8])
    out = make_batch_size_dynamic(model, 8)
    assert out.graph.input[0].type.tensor_type.shape.dim[0].dim_value == 8
    assert out.graph.output[0].type.tensor_type.shape.dim[0].dim_value == 8


def test_skip_node_with_inf_tensor():
    inf_init = onnx.numpy_helper.from_array(np.array(np.inf, np.float32), "inf_w")
    node = onnx.helper.make_node("Add", ["input", "inf_w"], ["out"], name="AddInf")
    graph = onnx.helper.make_graph(
        [node],
        "g",
        [onnx.helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 4])],
        [onnx.helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 4])],
        initializer=[inf_init],
    )
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)])
    model.ir_version = 8
    assert "AddInf" in skip_node_with_inf_tensor(model)


def test_skip_node_with_inf_tensor_unconsumed_initializer():
    # An inf initializer consumed by no node must be skipped, not raise KeyError.
    inf_init = onnx.numpy_helper.from_array(np.array(np.inf, np.float32), "lonely_inf")
    relu = onnx.helper.make_node("Relu", ["input"], ["out"], name="R")
    graph = onnx.helper.make_graph(
        [relu],
        "g",
        [onnx.helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 4])],
        [onnx.helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 4])],
        initializer=[inf_init],
    )
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)])
    model.ir_version = 8
    assert skip_node_with_inf_tensor(model) == []  # unconsumed inf -> nothing reported
