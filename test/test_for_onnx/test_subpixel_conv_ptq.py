#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""PTQ of models rewritten by the onnx_convert_upsample_conv_to_subpixel_conv community pass."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
from numpy.typing import NDArray
from onnx import ModelProto, TensorProto, helper, numpy_helper
from onnxruntime.quantization import CalibrationDataReader

from quark.onnx import ModelQuantizer
from quark.onnx.quantization.config import Config, get_default_config
from quark.shapeshifter import shapeshifter
from quark.shapeshifter.run_config import RunConfig

PASS = "onnx_convert_upsample_conv_to_subpixel_conv"


def build_model(bn: bool) -> ModelProto:
    """Resize(nearest x2) -> Conv 3x3 [-> BatchNormalization] -> Relu -> Conv 1x1, NCHW float32."""
    rng = np.random.default_rng(0)
    cin, cout = 8, 6
    inits = [
        numpy_helper.from_array(np.array([1, 1, 2, 2], dtype=np.float32), "scales"),
        numpy_helper.from_array(rng.standard_normal((cout, cin, 3, 3)).astype(np.float32), "w"),
        numpy_helper.from_array(rng.standard_normal(cout).astype(np.float32), "b"),
        numpy_helper.from_array(rng.standard_normal((4, cout, 1, 1)).astype(np.float32), "w2"),
    ]
    nodes = [
        helper.make_node(
            "Resize",
            ["x", "", "scales"],
            ["up"],
            name="resize",
            mode="nearest",
            coordinate_transformation_mode="asymmetric",
            nearest_mode="floor",
        ),
        helper.make_node("Conv", ["up", "w", "b"], ["conv_out"], name="conv", kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
    ]
    out_name = "conv_out"
    if bn:
        for name, low, high in (
            ("bn_scale", 0.5, 1.5),
            ("bn_shift", -0.3, 0.3),
            ("bn_mean", -0.5, 0.5),
            ("bn_var", 0.5, 2),
        ):
            inits.append(numpy_helper.from_array(rng.uniform(low, high, cout).astype(np.float32), name))
        bn_inputs = ["conv_out", "bn_scale", "bn_shift", "bn_mean", "bn_var"]
        nodes.append(helper.make_node("BatchNormalization", bn_inputs, ["bn_out"], name="bn", epsilon=1e-3))
        out_name = "bn_out"
    nodes += [
        helper.make_node("Relu", [out_name], ["act_out"], name="act"),
        helper.make_node("Conv", ["act_out", "w2"], ["y"], name="pw", kernel_shape=[1, 1]),
    ]
    graph = helper.make_graph(
        nodes,
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, cin, 7, 9])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 14, 18])],
        inits,
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)


class Reader(CalibrationDataReader):  # type: ignore[misc]
    def __init__(self) -> None:
        rng = np.random.default_rng(1)
        self.data = iter([{"x": rng.standard_normal([1, 8, 7, 9]).astype(np.float32)} for _ in range(4)])

    def get_next(self) -> dict[str, NDArray[np.float32]] | None:
        return next(self.data, None)


class TestSubpixelConvPTQ(unittest.TestCase):
    def test_ptq_keeps_conv_relu_pattern(self) -> None:
        tmpdir = self.enterContext(tempfile.TemporaryDirectory())

        def quantize(model: ModelProto, name: str) -> ModelProto:
            path = Path(tmpdir, name).as_posix()
            onnx.save(model, f"{path}.onnx")
            quantizer = ModelQuantizer(Config(global_quant_config=get_default_config("XINT8")))
            quantizer.quantize_model(f"{path}.onnx", f"{path}_q.onnx", Reader())
            return onnx.load(f"{path}_q.onnx")

        run_config = RunConfig(passes={PASS: {"convert_upsample_conv_to_subpixel_conv": True}})
        for bn in (False, True):
            with self.subTest(bn=bn):
                rewritten = shapeshifter(run_config, build_model(bn))
                assert isinstance(rewritten, ModelProto)
                self.assertIn("DepthToSpace", [n.op_type for n in rewritten.graph.node])
                new = quantize(rewritten, f"subpixel_{bn}")
                conv = next(
                    n for n in new.graph.node if n.op_type == "Conv" and n.output[0].startswith("conv_subpixel")
                )
                consumers = [n.op_type for n in new.graph.node if conv.output[0] in n.input]
                # The Relu reads the Conv directly, so the Conv output is not quantized before the Relu.
                self.assertEqual(consumers, ["Relu"])


if __name__ == "__main__":
    unittest.main()
