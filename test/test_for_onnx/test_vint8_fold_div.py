#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import unittest

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

from quark.onnx.preprocess.preproc import apply_pre_optimization_after_algo
from quark.onnx.quantization.config.custom_config import VINT8_CONFIG, VINT8_QCONFIG


def _matmul_div_model() -> onnx.ModelProto:
    """Pattern A: (MatMul + Add) projection -> Div(4) -> MatMul consumer."""
    rng = np.random.RandomState(1)
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 4])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 5])
    inits = [
        numpy_helper.from_array(rng.randn(4, 3).astype(np.float32), "W1"),
        numpy_helper.from_array(rng.randn(3).astype(np.float32), "B1"),
        numpy_helper.from_array(rng.randn(3, 5).astype(np.float32), "W2"),
        numpy_helper.from_array(np.array(4.0, dtype=np.float32), "div_const"),
    ]
    nodes = [
        helper.make_node("MatMul", ["X", "W1"], ["mm1"], name="proj_matmul"),
        helper.make_node("Add", ["mm1", "B1"], ["proj"], name="proj_add"),
        helper.make_node("Div", ["proj", "div_const"], ["scaled"], name="proj_div"),
        helper.make_node("MatMul", ["scaled", "W2"], ["Y"], name="out_matmul"),
    ]
    graph = helper.make_graph(nodes, "MatMulAddGraph", [x], [y], initializer=inits)
    model = helper.make_model(graph, ir_version=10, opset_imports=[helper.make_operatorsetid("", 18)])
    onnx.checker.check_model(model)
    return model


def _has_div(model: onnx.ModelProto) -> bool:
    return any(node.op_type == "Div" for node in model.graph.node)


class TestVint8FoldDiv(unittest.TestCase):
    def test_vint8_presets_enable_div_folding(self) -> None:
        # QConfig may keep the extra_options argument nested under that same key until mapping flattens it.
        vint8_options = VINT8_QCONFIG.extra_options.get("extra_options", VINT8_QCONFIG.extra_options)
        self.assertTrue(vint8_options["FoldDivIntoMatMul"])
        self.assertTrue(VINT8_CONFIG.extra_options["FoldDivIntoMatMul"])

    def test_fold_div_option_removes_div_and_keeps_values(self) -> None:
        model = _matmul_div_model()
        feed = {"X": np.random.RandomState(2).randn(2, 4).astype(np.float32)}
        before = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, feed)

        folded = apply_pre_optimization_after_algo(
            model,
            extra_options={"FoldDivIntoMatMul": True},
        )

        self.assertFalse(_has_div(folded))
        after = ort.InferenceSession(folded.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, feed)
        np.testing.assert_allclose(after[0], before[0], rtol=1e-5, atol=1e-5)

    def test_fold_div_stays_off_unless_requested(self) -> None:
        kept = apply_pre_optimization_after_algo(_matmul_div_model(), extra_options={})
        self.assertTrue(_has_div(kept))
