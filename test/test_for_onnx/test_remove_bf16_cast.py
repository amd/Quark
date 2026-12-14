#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from quark.onnx.tools.remove_bf16_cast import remove_bf16_cast
from quark.shapeshifter.passes.onnx_remove_bfloat16_cast import ONNXRemoveBfloat16CastPass

DQ_OUTPUT = "act_QuantizeLinear_additional_ExtendedDequantizeLinear_output"


def make_dual_qdq_bf16_cast_model() -> onnx.ModelProto:
    """in -> Mul -> Q -> DQ -> Cast(bf16) -> Cast(fp32) -> Conv -> Cast(bf16) -> Cast(fp32) -> out

    The int8 to bf16 boundary as written with EnableDualQuantNodePairs and BF16QDQToCast: the
    DQ output name is not a substring of the second Cast's output name. The Conv weight has
    its own Cast pair and the graph output a third one.
    """
    rng = np.random.default_rng(0)
    initializers = [
        numpy_helper.from_array(np.array(0.5, dtype=np.float32), "half"),
        numpy_helper.from_array(np.array(0.25, dtype=np.float32), "scale"),
        numpy_helper.from_array(np.array(0, dtype=np.int8), "zero_point"),
        numpy_helper.from_array(rng.normal(size=(4, 3, 3, 3)).astype(np.float32), "w"),
    ]
    nodes = [
        helper.make_node("Mul", ["in", "half"], ["act"], name="/act/Mul"),
        helper.make_node("QuantizeLinear", ["act", "scale", "zero_point"], ["act_q"], name="/act/Q"),
        helper.make_node("DequantizeLinear", ["act_q", "scale", "zero_point"], [DQ_OUTPUT], name="/act/DQ"),
        helper.make_node("Cast", [DQ_OUTPUT], ["act_bf16"], name="/act/Cast_bf16", to=TensorProto.BFLOAT16),
        helper.make_node(
            "Cast", ["act_bf16"], ["act_DequantizeLinear_Output"], name="/act/Cast_fp32", to=TensorProto.FLOAT
        ),
        helper.make_node("Cast", ["w"], ["w_bf16"], name="/w/Cast_bf16", to=TensorProto.BFLOAT16),
        helper.make_node("Cast", ["w_bf16"], ["w_fp32"], name="/w/Cast_fp32", to=TensorProto.FLOAT),
        helper.make_node(
            "Conv", ["act_DequantizeLinear_Output", "w_fp32"], ["conv"], name="/head/Conv", pads=[1, 1, 1, 1]
        ),
        helper.make_node("Cast", ["conv"], ["conv_bf16"], name="/out/Cast_bf16", to=TensorProto.BFLOAT16),
        helper.make_node("Cast", ["conv_bf16"], ["out"], name="/out/Cast_fp32", to=TensorProto.FLOAT),
    ]
    graph = helper.make_graph(
        nodes,
        "dual_qdq_bf16_cast",
        [helper.make_tensor_value_info("in", TensorProto.FLOAT, [1, 3, 8, 8])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 4, 8, 8])],
        initializers,
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)


class TestRemoveBf16CastDualQDQ(unittest.TestCase):
    def check_converted(self, model: onnx.ModelProto) -> None:
        onnx.checker.check_model(model)
        self.assertEqual(sum(node.op_type == "Cast" for node in model.graph.node), 0)
        conv = next(node for node in model.graph.node if node.op_type == "Conv")
        self.assertEqual(conv.input[0], DQ_OUTPUT)

    def test_tool_reconnects_consumer_behind_dual_qdq(self) -> None:
        self.check_converted(remove_bf16_cast(make_dual_qdq_bf16_cast_model()))

    def test_shapeshifter_pass_reconnects_consumer_behind_dual_qdq(self) -> None:
        bf16_pass = ONNXRemoveBfloat16CastPass({"remove_bfloat16_cast": True})
        self.check_converted(bf16_pass.run(make_dual_qdq_bf16_cast_model()))


if __name__ == "__main__":
    unittest.main()
