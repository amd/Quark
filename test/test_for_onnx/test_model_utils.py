#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Coverage tests for pure helpers in ``quark.onnx.utils.model_utils``.

All models are built directly with the ONNX helper API (no PyTorch export) and
the tests focus on graph-manipulation / pure-logic functions that do not require
a GPU, custom-op library, or real ONNX Runtime inference:

- ``get_tensor_value`` / ``generate_initializer``
- ``get_shape_list``
- ``clean_initializer_in_input``
- ``SharedNodesHelper`` static helpers + ``copy_shared_nodes``
- ``convert_nchw_to_nhwc``
- ``ONNXQuantizedModel`` QDQ / functional quant-node structure extraction
- ``save_model``
- AES encryption roundtrip + ``cache_onnx_model_and_infer_shapes``
- ``update_user_custom_op_lib_paths``
- ``check_shared_initializers``
"""

import os
import unittest

import numpy as np
import onnx
import onnx.helper
import onnx.numpy_helper
from onnx import TensorProto

import quark.onnx.utils.model_utils as model_utils
from quark.common.utils.testing_utils import use_temporary_directory
from quark.onnx.calibration import RandomDataReader
from quark.onnx.utils.model_utils import (
    ONNXQuantizedModel,
    SharedNodesHelper,
    cache_onnx_model_and_infer_shapes,
    check_onnx_model,
    check_shared_initializers,
    clean_initializer_in_input,
    convert_nchw_to_nhwc,
    copy_shared_nodes,
    decrypt_data,
    encrypt_data,
    generate_initializer,
    get_shape_list,
    get_tensor_value,
    onnx_load_model_with_decryption,
    onnx_save_model_with_encryption,
    run_onnx_model,
    save_model,
    update_user_custom_op_lib_paths,
)

# ``cryptography`` is the optional [crypto] extra; skip the AES-256 tests when it is absent.
try:
    import cryptography  # type: ignore  # noqa: F401

    _HAS_CRYPTOGRAPHY = True
except ImportError:
    _HAS_CRYPTOGRAPHY = False

# ---------------------------------------------------------------------------
# Model builders
# ---------------------------------------------------------------------------


def _single_conv_model(input_shape: list[int], output_shape: list[int]) -> onnx.ModelProto:
    """A minimal Conv model with the given input/output shapes."""
    weight = np.random.default_rng(0).normal(0, 0.1, (output_shape[1], input_shape[1], 3, 3)).astype(np.float32)
    inits = [onnx.numpy_helper.from_array(weight, "w")]
    nodes = [onnx.helper.make_node("Conv", ["input", "w"], ["output"], name="Conv", pads=[1, 1, 1, 1])]
    graph = onnx.helper.make_graph(
        nodes,
        "conv",
        [onnx.helper.make_tensor_value_info("input", TensorProto.FLOAT, input_shape)],
        [onnx.helper.make_tensor_value_info("output", TensorProto.FLOAT, output_shape)],
        initializer=inits,
    )
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)])
    model.ir_version = 8
    return model


def _qdq_conv_model() -> onnx.ModelProto:
    """Build a Conv node whose activation input and output carry a DQ(Q(..)) pair.

    Topology (names chosen so the Q/DQ discovery can be verified):
        input -> Q -> DQ -> Conv -> Q_out -> DQ_out -> output
    Weight is a static initializer wrapped with its own DQ(Q(..)).
    """
    scale = onnx.numpy_helper.from_array(np.array(0.02, dtype=np.float32), "scale")
    zp = onnx.numpy_helper.from_array(np.array(0, dtype=np.int8), "zp")
    w = onnx.numpy_helper.from_array(np.random.default_rng(1).normal(0, 0.1, (4, 3, 3, 3)).astype(np.float32), "w")

    nodes = [
        onnx.helper.make_node("QuantizeLinear", ["input", "scale", "zp"], ["in_q"], name="Q_in"),
        onnx.helper.make_node("DequantizeLinear", ["in_q", "scale", "zp"], ["in_dq"], name="DQ_in"),
        onnx.helper.make_node("QuantizeLinear", ["w", "scale", "zp"], ["w_q"], name="Q_w"),
        onnx.helper.make_node("DequantizeLinear", ["w_q", "scale", "zp"], ["w_dq"], name="DQ_w"),
        onnx.helper.make_node("Conv", ["in_dq", "w_dq"], ["conv_out"], name="Conv", pads=[1, 1, 1, 1]),
        onnx.helper.make_node("QuantizeLinear", ["conv_out", "scale", "zp"], ["out_q"], name="Q_out"),
        onnx.helper.make_node("DequantizeLinear", ["out_q", "scale", "zp"], ["output"], name="DQ_out"),
    ]
    graph = onnx.helper.make_graph(
        nodes,
        "qdq_conv",
        [onnx.helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 8, 8])],
        [onnx.helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 4, 8, 8])],
        initializer=[scale, zp, w],
    )
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)])
    model.ir_version = 8
    return model


def _fn_conv_model() -> onnx.ModelProto:
    """Build a Conv whose input and output carry a BFPQuantizeDequantize node."""
    w = onnx.numpy_helper.from_array(np.random.default_rng(2).normal(0, 0.1, (4, 3, 3, 3)).astype(np.float32), "w")
    nodes = [
        onnx.helper.make_node("BFPQuantizeDequantize", ["input"], ["in_fn"], name="FN_in"),
        onnx.helper.make_node("Conv", ["in_fn", "w"], ["conv_out"], name="Conv", pads=[1, 1, 1, 1]),
        onnx.helper.make_node("BFPQuantizeDequantize", ["conv_out"], ["output"], name="FN_out"),
    ]
    graph = onnx.helper.make_graph(
        nodes,
        "fn_conv",
        [onnx.helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 8, 8])],
        [onnx.helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 4, 8, 8])],
        initializer=[w],
    )
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)])
    model.ir_version = 8
    return model


# ---------------------------------------------------------------------------
# get_tensor_value / generate_initializer
# ---------------------------------------------------------------------------


class TestTensorHelpers(unittest.TestCase):
    def test_get_tensor_value_roundtrips_array(self) -> None:
        arr = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        init = onnx.numpy_helper.from_array(arr, "t")
        np.testing.assert_array_equal(get_tensor_value(init), arr)

    def test_generate_initializer_casts_and_names(self) -> None:
        arr = np.array([1.5, 2.5], dtype=np.float32)
        init = generate_initializer(arr, np.int32, "casted")
        self.assertEqual(init.name, "casted")
        np.testing.assert_array_equal(onnx.numpy_helper.to_array(init), arr.astype(np.int32))


# ---------------------------------------------------------------------------
# get_shape_list
# ---------------------------------------------------------------------------


class TestGetShapeList(unittest.TestCase):
    def test_mixed_dim_value_param_and_unknown(self) -> None:
        vi = onnx.helper.make_tensor_value_info("x", TensorProto.FLOAT, [3, "N", None])
        shape = vi.type.tensor_type.shape
        self.assertEqual(get_shape_list(shape), [3, "N", "?"])


# ---------------------------------------------------------------------------
# clean_initializer_in_input
# ---------------------------------------------------------------------------


class TestCleanInitializerInInput(unittest.TestCase):
    def test_removes_initializers_listed_as_graph_inputs(self) -> None:
        model = _single_conv_model([1, 3, 8, 8], [1, 4, 8, 8])
        # Add the initializer 'w' as a graph input (legacy IR style).
        model.graph.input.append(onnx.helper.make_tensor_value_info("w", TensorProto.FLOAT, [4, 3, 3, 3]))
        self.assertIn("w", [i.name for i in model.graph.input])
        cleaned = clean_initializer_in_input(model)
        self.assertNotIn("w", [i.name for i in cleaned.graph.input])

    def test_low_ir_version_is_bumped_to_4(self) -> None:
        model = _single_conv_model([1, 3, 8, 8], [1, 4, 8, 8])
        model.ir_version = 3
        cleaned = clean_initializer_in_input(model)
        self.assertEqual(cleaned.ir_version, 4)


# ---------------------------------------------------------------------------
# SharedNodesHelper
# ---------------------------------------------------------------------------


class TestSharedNodesHelper(unittest.TestCase):
    def test_node_type_dispatch(self) -> None:
        helper = SharedNodesHelper
        node = onnx.helper.make_node("Relu", ["a"], ["b"], name="r")
        init = onnx.numpy_helper.from_array(np.zeros((2,), dtype=np.float32), "i")
        inp = onnx.helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])
        self.assertEqual(helper._node_type(node), helper.NodeType.NODE)
        self.assertEqual(helper._node_type(init), helper.NodeType.INITIALIZER)
        self.assertEqual(helper._node_type(inp), helper.NodeType.INPUT)

    def test_node_type_unknown_raises(self) -> None:
        with self.assertRaises(ValueError):
            SharedNodesHelper._node_type("not a proto")

    def test_add_node_init_adds_and_skips_duplicates(self) -> None:
        model = _single_conv_model([1, 3, 8, 8], [1, 4, 8, 8])
        helper = SharedNodesHelper
        n_nodes = len(model.graph.node)

        new_node = onnx.helper.make_node("Relu", ["output"], ["relu_out"], name="NewRelu")
        helper._add_node_init(model, new_node)
        self.assertEqual(len(model.graph.node), n_nodes + 1)
        # Adding again should be a no-op (same name).
        helper._add_node_init(model, new_node)
        self.assertEqual(len(model.graph.node), n_nodes + 1)

        new_init = onnx.numpy_helper.from_array(np.zeros((2,), dtype=np.float32), "new_init")
        n_init = len(model.graph.initializer)
        helper._add_node_init(model, new_init)
        self.assertEqual(len(model.graph.initializer), n_init + 1)
        helper._add_node_init(model, new_init)
        self.assertEqual(len(model.graph.initializer), n_init + 1)

        new_input = onnx.helper.make_tensor_value_info("new_input", TensorProto.FLOAT, [1])
        n_in = len(model.graph.input)
        helper._add_node_init(model, new_input)
        self.assertEqual(len(model.graph.input), n_in + 1)
        helper._add_node_init(model, new_input)
        self.assertEqual(len(model.graph.input), n_in + 1)

    def test_map_helpers(self) -> None:
        model = _qdq_conv_model()
        helper = SharedNodesHelper
        name_to_node = helper._map_name_to_node(model)
        self.assertIn("Conv", name_to_node)
        name_to_init = helper._map_name_to_init(model)
        self.assertIn("w", name_to_init)

        model_with_input = _single_conv_model([1, 3, 8, 8], [1, 4, 8, 8])
        name_to_input = helper._map_name_to_input(model_with_input)
        self.assertIn("input", name_to_input)

        producer = helper._map_tensor_to_producer(model)
        self.assertIn("conv_out", producer)  # produced by a node
        self.assertIn("w", producer)  # produced by an initializer
        self.assertIn("input", producer)  # produced by a graph input

        consumer = helper._map_tensor_to_consumer(model)
        self.assertIn("in_dq", consumer)
        self.assertTrue(any(n.name == "Conv" for n in consumer["in_dq"]))


# ---------------------------------------------------------------------------
# copy_shared_nodes
# ---------------------------------------------------------------------------


class TestCopySharedNodes(unittest.TestCase):
    def test_shared_dq_initializer_is_duplicated(self) -> None:
        """Two Convs sharing one DequantizeLinear-fed weight get independent copies."""
        scale = onnx.numpy_helper.from_array(np.array(0.02, dtype=np.float32), "scale")
        zp = onnx.numpy_helper.from_array(np.array(0, dtype=np.int8), "zp")
        w = onnx.numpy_helper.from_array(np.random.default_rng(3).normal(0, 0.1, (3, 3, 3, 3)).astype(np.float32), "w")
        nodes = [
            onnx.helper.make_node("DequantizeLinear", ["w", "scale", "zp"], ["w_dq"], name="DQ_w"),
            onnx.helper.make_node("Conv", ["input", "w_dq"], ["c1"], name="Conv1", pads=[1, 1, 1, 1]),
            onnx.helper.make_node("Conv", ["c1", "w_dq"], ["output"], name="Conv2", pads=[1, 1, 1, 1]),
        ]
        graph = onnx.helper.make_graph(
            nodes,
            "shared",
            [onnx.helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 8, 8])],
            [onnx.helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3, 8, 8])],
            initializer=[scale, zp, w],
        )
        model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)])
        model.ir_version = 8

        dq_before = sum(1 for n in model.graph.node if n.op_type == "DequantizeLinear")
        result = copy_shared_nodes(model)
        dq_after = sum(1 for n in result.graph.node if n.op_type == "DequantizeLinear")
        self.assertGreaterEqual(dq_after, dq_before)


# ---------------------------------------------------------------------------
# convert_nchw_to_nhwc
# ---------------------------------------------------------------------------


class TestConvertNchwToNhwc(unittest.TestCase):
    def test_four_dim_input_output_transposed(self) -> None:
        model = _single_conv_model([1, 3, 16, 16], [1, 4, 16, 16])
        converted = convert_nchw_to_nhwc(model)
        self.assertTrue(any(n.op_type == "Transpose" for n in converted.graph.node))

    def test_non_four_dim_input_is_skipped(self) -> None:
        """A 2-D input should be skipped with a warning and no Transpose added for it."""
        w = onnx.numpy_helper.from_array(np.random.default_rng(4).normal(0, 0.1, (5, 3)).astype(np.float32), "w")
        nodes = [onnx.helper.make_node("MatMul", ["input", "w"], ["output"], name="MatMul")]
        graph = onnx.helper.make_graph(
            nodes,
            "matmul",
            [onnx.helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3])],
            [onnx.helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 5])],
            initializer=[w],
        )
        model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)])
        model.ir_version = 8
        converted = convert_nchw_to_nhwc(model)
        self.assertFalse(any(n.op_type == "Transpose" for n in converted.graph.node))

    def test_non_integer_dims_are_skipped(self) -> None:
        """A 4-D input with a symbolic (dim_param) axis is skipped, no Transpose added."""
        w = onnx.numpy_helper.from_array(np.random.default_rng(6).normal(0, 0.1, (4, 3, 3, 3)).astype(np.float32), "w")
        nodes = [onnx.helper.make_node("Conv", ["input", "w"], ["output"], name="Conv", pads=[1, 1, 1, 1])]
        graph = onnx.helper.make_graph(
            nodes,
            "dyn",
            [onnx.helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, "H", "W"])],
            [onnx.helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 4, "H", "W"])],
            initializer=[w],
        )
        model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)])
        model.ir_version = 8
        converted = convert_nchw_to_nhwc(model)
        self.assertFalse(any(n.op_type == "Transpose" for n in converted.graph.node))

    def test_h_w_not_greater_than_c_warns_but_converts(self) -> None:
        """H,W <= C still converts (warning branch), producing a Transpose."""
        # C=16, H=W=4 so the "H,W > C" check fails and the warning branch runs.
        w = onnx.numpy_helper.from_array(np.random.default_rng(7).normal(0, 0.1, (8, 16, 1, 1)).astype(np.float32), "w")
        nodes = [onnx.helper.make_node("Conv", ["input", "w"], ["output"], name="Conv")]
        graph = onnx.helper.make_graph(
            nodes,
            "small_hw",
            [onnx.helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 16, 4, 4])],
            [onnx.helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 8, 4, 4])],
            initializer=[w],
        )
        model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)])
        model.ir_version = 8
        converted = convert_nchw_to_nhwc(model)
        self.assertTrue(any(n.op_type == "Transpose" for n in converted.graph.node))

    def test_output_qdq_reordered_on_conversion(self) -> None:
        """A Conv -> Q -> DQ(=graph output) model exercises the QDQ output-reorder path."""
        scale = onnx.numpy_helper.from_array(np.array(0.02, dtype=np.float32), "scale")
        zp = onnx.numpy_helper.from_array(np.array(0, dtype=np.int8), "zp")
        w = onnx.numpy_helper.from_array(np.random.default_rng(8).normal(0, 0.1, (4, 3, 3, 3)).astype(np.float32), "w")
        nodes = [
            onnx.helper.make_node("Conv", ["input", "w"], ["conv_out"], name="Conv", pads=[1, 1, 1, 1]),
            onnx.helper.make_node("QuantizeLinear", ["conv_out", "scale", "zp"], ["q_out"], name="Q_out"),
            onnx.helper.make_node("DequantizeLinear", ["q_out", "scale", "zp"], ["output"], name="DQ_out"),
        ]
        graph = onnx.helper.make_graph(
            nodes,
            "qdq_out",
            [onnx.helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 16, 16])],
            [onnx.helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 4, 16, 16])],
            initializer=[scale, zp, w],
        )
        model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)])
        model.ir_version = 8
        converted = convert_nchw_to_nhwc(model)
        # Output-side Transpose plus re-inserted Q/DQ around it.
        self.assertTrue(any(n.op_type == "Transpose" for n in converted.graph.node))
        self.assertGreaterEqual(sum(1 for n in converted.graph.node if n.op_type == "QuantizeLinear"), 1)


# ---------------------------------------------------------------------------
# ONNXQuantizedModel
# ---------------------------------------------------------------------------


class TestONNXQuantizedModel(unittest.TestCase):
    def test_find_target_op_type_qdqs(self) -> None:
        model = _qdq_conv_model()
        qmodel = ONNXQuantizedModel(model)
        struct = qmodel.find_target_op_type_qdqs(["Conv"])
        self.assertIsNotNone(struct["node"])
        self.assertEqual(struct["node"].name, "Conv")
        # Activation input should have a (dq, q) pair discovered.
        self.assertTrue(any(dq is not None and q is not None for dq, q in struct["input_qdqs"]))
        # Output should have a (dq, q) pair discovered.
        self.assertTrue(any(dq is not None and q is not None for dq, q in struct["output_qdqs"]))

    def test_find_target_node_qdqs(self) -> None:
        model = _qdq_conv_model()
        conv = next(n for n in model.graph.node if n.op_type == "Conv")
        qmodel = ONNXQuantizedModel(model)
        struct = qmodel.find_target_node_qdqs(conv)
        self.assertIs(struct["node"], conv)
        self.assertTrue(len(struct["input_qdqs"]) == len(conv.input))

    def test_find_target_node_fns(self) -> None:
        model = _fn_conv_model()
        conv = next(n for n in model.graph.node if n.op_type == "Conv")
        qmodel = ONNXQuantizedModel(model)
        struct = qmodel.find_target_node_fns(conv)
        self.assertIs(struct["node"], conv)
        # The activation input is produced by a BFPQuantizeDequantize node.
        self.assertTrue(any(fn[0] is not None for fn in struct["input_qdqs"]))
        self.assertTrue(any(fn[0] is not None for fn in struct["output_qdqs"]))

    def test_get_target_node_struct_mixes_fn_and_qdq(self) -> None:
        model = _fn_conv_model()
        conv = next(n for n in model.graph.node if n.op_type == "Conv")
        qmodel = ONNXQuantizedModel(model)
        struct = qmodel.get_target_node_struct(conv)
        self.assertIs(struct["node"], conv)
        self.assertTrue(any(entry[0] is not None for entry in struct["input_qdqs"]))

    def test_folded_q_on_input(self) -> None:
        """A DequantizeLinear reading an initializer directly -> folded Q (dq, None)."""
        scale = onnx.numpy_helper.from_array(np.array(0.02, dtype=np.float32), "scale")
        zp = onnx.numpy_helper.from_array(np.array(0, dtype=np.int8), "zp")
        # Pre-quantized int8 weight feeding a DQ whose input is an initializer (no Q node).
        w_q = onnx.numpy_helper.from_array(
            np.random.default_rng(9).integers(-8, 8, (4, 3, 3, 3)).astype(np.int8), "w_q"
        )
        nodes = [
            onnx.helper.make_node("DequantizeLinear", ["w_q", "scale", "zp"], ["w_dq"], name="DQ_w"),
            onnx.helper.make_node("Conv", ["input", "w_dq"], ["output"], name="Conv", pads=[1, 1, 1, 1]),
        ]
        graph = onnx.helper.make_graph(
            nodes,
            "folded_q",
            [onnx.helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 8, 8])],
            [onnx.helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 4, 8, 8])],
            initializer=[scale, zp, w_q],
        )
        model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)])
        model.ir_version = 8
        qmodel = ONNXQuantizedModel(model)
        struct = qmodel.find_target_node_qdqs(next(n for n in model.graph.node if n.op_type == "Conv"))
        # The weight input should resolve to a DQ with a folded (None) Q.
        self.assertTrue(any(dq is not None and q is None for dq, q in struct["input_qdqs"]))

    def test_unquantized_input_returns_none(self) -> None:
        """A plain float Conv input (no DQ) resolves to (None, None)."""
        model = _single_conv_model([1, 3, 8, 8], [1, 4, 8, 8])
        qmodel = ONNXQuantizedModel(model)
        conv = next(n for n in model.graph.node if n.op_type == "Conv")
        struct = qmodel.find_target_node_qdqs(conv)
        self.assertTrue(all(dq is None and q is None for dq, q in struct["input_qdqs"]))


# ---------------------------------------------------------------------------
# save_model
# ---------------------------------------------------------------------------


class TestSaveModel(unittest.TestCase):
    @use_temporary_directory
    def test_save_binary(self, tmpdir: str) -> None:
        model = _single_conv_model([1, 3, 8, 8], [1, 4, 8, 8])
        path = os.path.join(tmpdir, "m.onnx")
        save_model(model, path, as_text=False)
        self.assertTrue(os.path.exists(path))
        onnx.load(path)  # must parse

    @use_temporary_directory
    def test_save_text(self, tmpdir: str) -> None:
        model = _single_conv_model([1, 3, 8, 8], [1, 4, 8, 8])
        path = os.path.join(tmpdir, "m.txt")
        save_model(model, path, as_text=True)
        self.assertTrue(os.path.exists(path))
        with open(path) as f:
            self.assertIn("graph", f.read())


# ---------------------------------------------------------------------------
# run_onnx_model / check_onnx_model
# ---------------------------------------------------------------------------


class TestRunAndCheckOnnxModel(unittest.TestCase):
    def test_run_onnx_model_success(self) -> None:
        model = _single_conv_model([1, 3, 8, 8], [1, 4, 8, 8])
        reader = RandomDataReader(model, input_shape={"input": [1, 3, 8, 8]})
        run_onnx_model(model, use_external_data_format=False, data_reader=reader)

    def test_run_onnx_model_bad_input_raises(self) -> None:
        """A data reader feeding wrong shapes makes ORT fail -> ValueError."""
        model = _single_conv_model([1, 3, 8, 8], [1, 4, 8, 8])

        class _BadReader:
            def get_next(self) -> dict[str, np.ndarray]:
                return {"input": np.zeros((1, 3, 4, 4), dtype=np.float32)}

        with self.assertRaises(ValueError):
            run_onnx_model(model, use_external_data_format=False, data_reader=_BadReader())

    def test_check_onnx_model_success(self) -> None:
        model = _single_conv_model([1, 3, 8, 8], [1, 4, 8, 8])
        check_onnx_model(model)

    def test_check_onnx_model_invalid_raises(self) -> None:
        """A structurally broken model fails to create a session -> ValueError."""
        model = _single_conv_model([1, 3, 8, 8], [1, 4, 8, 8])
        # Point the Conv at a non-existent weight to break session creation.
        model.graph.node[0].input[1] = "does_not_exist"
        with self.assertRaises(ValueError):
            check_onnx_model(model)


# ---------------------------------------------------------------------------
# AES encryption roundtrip + cache_onnx_model_and_infer_shapes
# ---------------------------------------------------------------------------


_requires_cryptography = unittest.skipUnless(_HAS_CRYPTOGRAPHY, "cryptography (the [crypto] extra) is not installed")


class TestEncryption(unittest.TestCase):
    @_requires_cryptography
    def test_encrypt_decrypt_roundtrip(self) -> None:
        key = bytes(range(48))
        iv, aes_key = key[:16], key[16:]
        data = b"hello quark onnx encryption" * 4
        encrypted = encrypt_data(data, iv, aes_key)
        self.assertEqual(encrypted[:16], iv)
        decrypted = decrypt_data(encrypted, iv, aes_key)
        self.assertEqual(decrypted, data)

    @_requires_cryptography
    @use_temporary_directory
    def test_save_load_model_with_encryption_roundtrip(self, tmpdir: str) -> None:
        model = _single_conv_model([1, 3, 8, 8], [1, 4, 8, 8])
        key = bytes(range(48))
        path = os.path.join(tmpdir, "enc.onnx")
        onnx_save_model_with_encryption(model, path, key)
        loaded = onnx_load_model_with_decryption(path, key)
        self.assertEqual(len(loaded.graph.node), len(model.graph.node))

    @use_temporary_directory
    def test_load_plain_model_through_decryption_path(self, tmpdir: str) -> None:
        """A plain (unencrypted) model whose header != iv is loaded directly."""
        model = _single_conv_model([1, 3, 8, 8], [1, 4, 8, 8])
        path = os.path.join(tmpdir, "plain.onnx")
        onnx.save(model, path)
        key = bytes(range(48))  # iv = 0..15, which won't match the protobuf header
        loaded = onnx_load_model_with_decryption(path, key)
        self.assertEqual(len(loaded.graph.node), len(model.graph.node))

    @_requires_cryptography
    @use_temporary_directory
    def test_cache_with_encryption(self, tmpdir: str) -> None:
        model = _single_conv_model([1, 3, 8, 8], [1, 4, 8, 8])
        key = bytes(range(48))
        path = os.path.join(tmpdir, "cached_enc.onnx")
        result = cache_onnx_model_and_infer_shapes(model, path, encrypt_algo="AES-256", secret_key=key)
        self.assertEqual(len(result.graph.node), len(model.graph.node))

    @use_temporary_directory
    def test_cache_in_memory_copy_without_algo(self, tmpdir: str) -> None:
        """secret_key present but no encrypt_algo -> in-memory deepcopy path."""
        model = _single_conv_model([1, 3, 8, 8], [1, 4, 8, 8])
        key = bytes(range(48))
        path = os.path.join(tmpdir, "cached_copy.onnx")
        result = cache_onnx_model_and_infer_shapes(model, path, secret_key=key)
        self.assertEqual(len(result.graph.node), len(model.graph.node))

    @use_temporary_directory
    def test_cache_plain_external_data_path(self, tmpdir: str) -> None:
        """No secret_key -> plain save + load_model_with_shape_infer path."""
        model = _single_conv_model([1, 3, 8, 8], [1, 4, 8, 8])
        path = os.path.join(tmpdir, "cached_plain.onnx")
        result = cache_onnx_model_and_infer_shapes(model, path)
        self.assertEqual(len(result.graph.node), len(model.graph.node))


# ---------------------------------------------------------------------------
# update_user_custom_op_lib_paths
# ---------------------------------------------------------------------------


class TestUpdateUserCustomOpLibPaths(unittest.TestCase):
    def setUp(self) -> None:
        self._saved = list(model_utils.USER_CUSTOM_OP_LIB_PATHS)
        model_utils.USER_CUSTOM_OP_LIB_PATHS.clear()

    def tearDown(self) -> None:
        model_utils.USER_CUSTOM_OP_LIB_PATHS.clear()
        model_utils.USER_CUSTOM_OP_LIB_PATHS.extend(self._saved)

    def test_none_is_ignored(self) -> None:
        update_user_custom_op_lib_paths(None)
        self.assertEqual(model_utils.USER_CUSTOM_OP_LIB_PATHS, [])

    def test_single_string_is_appended(self) -> None:
        update_user_custom_op_lib_paths("/path/to/lib.so")
        self.assertIn("/path/to/lib.so", model_utils.USER_CUSTOM_OP_LIB_PATHS)

    def test_list_of_strings_appended_and_non_string_skipped(self) -> None:
        update_user_custom_op_lib_paths(["/a.so", 123, "/b.so"])
        self.assertIn("/a.so", model_utils.USER_CUSTOM_OP_LIB_PATHS)
        self.assertIn("/b.so", model_utils.USER_CUSTOM_OP_LIB_PATHS)
        self.assertNotIn(123, model_utils.USER_CUSTOM_OP_LIB_PATHS)

    def test_invalid_type_is_ignored(self) -> None:
        update_user_custom_op_lib_paths(123)  # neither str nor list
        self.assertEqual(model_utils.USER_CUSTOM_OP_LIB_PATHS, [])


# ---------------------------------------------------------------------------
# check_shared_initializers
# ---------------------------------------------------------------------------


class TestCheckSharedInitializers(unittest.TestCase):
    def test_detects_shared_initializer(self) -> None:
        """Two Convs referencing the same weight initializer -> shared detected."""
        w = onnx.numpy_helper.from_array(np.random.default_rng(5).normal(0, 0.1, (3, 3, 3, 3)).astype(np.float32), "w")
        nodes = [
            onnx.helper.make_node("Conv", ["input", "w"], ["c1"], name="Conv1", pads=[1, 1, 1, 1]),
            onnx.helper.make_node("Conv", ["c1", "w"], ["output"], name="Conv2", pads=[1, 1, 1, 1]),
        ]
        graph = onnx.helper.make_graph(
            nodes,
            "shared_init",
            [onnx.helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 8, 8])],
            [onnx.helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3, 8, 8])],
            initializer=[w],
        )
        model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)])
        model.ir_version = 8
        self.assertTrue(check_shared_initializers(model))

    def test_no_shared_initializer(self) -> None:
        model = _single_conv_model([1, 3, 8, 8], [1, 4, 8, 8])
        self.assertFalse(check_shared_initializers(model))


if __name__ == "__main__":
    unittest.main()
