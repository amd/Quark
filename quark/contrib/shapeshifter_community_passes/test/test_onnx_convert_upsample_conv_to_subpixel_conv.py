#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from __future__ import annotations

import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import onnx
import onnxruntime as ort
import yaml
from numpy.typing import NDArray
from onnx import ModelProto, TensorProto, helper, numpy_helper

from quark.common.utils.testing_utils import use_temporary_directory
from quark.contrib.shapeshifter_community_passes import onnx_convert_upsample_conv_to_subpixel_conv as subpixel_pass
from quark.shapeshifter import shapeshifter
from quark.shapeshifter.run_config import RunConfig

PASS = "onnx_convert_upsample_conv_to_subpixel_conv"


def build_model(
    h: int = 7,
    w: int = 9,
    cin: int = 8,
    cout: int = 6,
    bias: bool = True,
    scales: tuple[float, ...] = (1.0, 1.0, 2.0, 2.0),
    use_sizes: bool = False,
    ctm: str = "asymmetric",
    nearest_mode: str = "floor",
    resize_mode: str = "nearest",
    pads: tuple[int, int, int, int] = (1, 1, 1, 1),
    strides: tuple[int, int] = (1, 1),
    kernel: int = 3,
    pointwise: bool = True,
    opset: int = 17,
    act: str | None = None,
    act_attrs: dict[str, Any] | None = None,
    bn: bool = False,
) -> ModelProto:
    """Resize -> Conv(kxk) [-> BatchNormalization] [-> activation] [-> Conv 1x1], NCHW float32."""
    rng = np.random.default_rng(0)
    inits = [numpy_helper.from_array(rng.standard_normal((cout, cin, kernel, kernel)).astype(np.float32), "w")]
    conv_inputs = ["up", "w"]
    if bias:
        inits.append(numpy_helper.from_array(rng.standard_normal(cout).astype(np.float32), "b"))
        conv_inputs.append("b")
    if use_sizes:
        inits.append(numpy_helper.from_array(np.array([1, cin, 2 * h, 2 * w], dtype=np.int64), "sizes"))
        resize_inputs = ["x", "", "", "sizes"]
    else:
        inits.append(numpy_helper.from_array(np.array(scales, dtype=np.float32), "scales"))
        resize_inputs = ["x", "", "scales"]
    if opset < 13:  # roi is a required input before opset 13
        inits.append(numpy_helper.from_array(np.zeros(0, dtype=np.float32), "roi"))
        resize_inputs[1] = "roi"
    oh = (2 * h + pads[0] + pads[2] - kernel) // strides[0] + 1
    ow = (2 * w + pads[1] + pads[3] - kernel) // strides[1] + 1
    nodes = [
        helper.make_node(
            "Resize",
            resize_inputs,
            ["up"],
            name="resize",
            mode=resize_mode,
            coordinate_transformation_mode=ctm,
            nearest_mode=nearest_mode,
        ),
        helper.make_node(
            "Conv",
            conv_inputs,
            ["conv_out"],
            name="conv",
            kernel_shape=[kernel, kernel],
            pads=list(pads),
            strides=list(strides),
        ),
    ]
    out_name, out_ch = "conv_out", cout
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
    if act is not None:
        act_inputs = [out_name]
        if act == "Clip":
            inits += [numpy_helper.from_array(np.array(v, dtype=np.float32), k) for k, v in (("lo", -0.5), ("hi", 1.5))]
            act_inputs += ["lo", "hi"]
        elif act == "PRelu":
            inits.append(numpy_helper.from_array(rng.uniform(0, 0.5, (cout, 1, 1)).astype(np.float32), "slope"))
            act_inputs.append("slope")
        nodes.append(helper.make_node(act, act_inputs, ["act_out"], name="act", **(act_attrs or {})))
        out_name = "act_out"
    if pointwise:
        inits.append(numpy_helper.from_array(rng.standard_normal((4, cout, 1, 1)).astype(np.float32), "w2"))
        nodes.append(helper.make_node("Conv", [out_name, "w2"], ["y"], name="pw", kernel_shape=[1, 1]))
        out_name, out_ch = "y", 4
    graph = helper.make_graph(
        nodes,
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, cin, h, w])],
        [helper.make_tensor_value_info(out_name, TensorProto.FLOAT, [1, out_ch, oh, ow])],
        inits,
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)], ir_version=8)


def build_qdq_model(activation_qdq: bool = True) -> ModelProto:
    """Resize [-> Q -> DQ] -> Conv(DQ(int8 weight), DQ(int32 bias)), as produced by QDQ quantization."""
    rng = np.random.default_rng(0)
    cin, cout = 8, 6
    inits = [
        numpy_helper.from_array(rng.integers(-31, 32, (cout, cin, 3, 3)).astype(np.int8), "w_q"),
        numpy_helper.from_array(np.array(2.0**-8, dtype=np.float32), "w_scale"),
        numpy_helper.from_array(np.array(0, dtype=np.int8), "w_zp"),
        numpy_helper.from_array(rng.integers(-500, 500, cout).astype(np.int32), "b_q"),
        numpy_helper.from_array(np.array(2.0**-12, dtype=np.float32), "b_scale"),
        numpy_helper.from_array(np.array(0, dtype=np.int32), "b_zp"),
        numpy_helper.from_array(np.array(2.0**-4, dtype=np.float32), "a_scale"),
        numpy_helper.from_array(np.array(0, dtype=np.int8), "a_zp"),
        numpy_helper.from_array(np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32), "scales"),
    ]
    nodes = [
        helper.make_node("Resize", ["x", "", "scales"], ["up"], name="resize", mode="nearest"),
        helper.make_node("DequantizeLinear", ["w_q", "w_scale", "w_zp"], ["w_dq"], name="w_dq"),
        helper.make_node("DequantizeLinear", ["b_q", "b_scale", "b_zp"], ["b_dq"], name="b_dq"),
    ]
    conv_input = "up"
    if activation_qdq:
        nodes += [
            helper.make_node("QuantizeLinear", ["up", "a_scale", "a_zp"], ["up_q"], name="up_q"),
            helper.make_node("DequantizeLinear", ["up_q", "a_scale", "a_zp"], ["up_dq"], name="up_dq"),
        ]
        conv_input = "up_dq"
    nodes.append(
        helper.make_node("Conv", [conv_input, "w_dq", "b_dq"], ["y"], name="conv", kernel_shape=[3, 3], pads=[1] * 4)
    )
    graph = helper.make_graph(
        nodes,
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, cin, 6, 5])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, cout, 12, 10])],
        inits,
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)


def build_two_stage_model() -> ModelProto:
    """Two chained Resize x2 + Conv 3x3 blocks without node names, scales given by Constant nodes."""
    rng = np.random.default_rng(0)
    nodes: list[onnx.NodeProto] = []
    inits: list[onnx.TensorProto] = []
    name = "x"
    for k, (cin, cout) in enumerate(((4, 5), (5, 3))):
        nodes += [
            helper.make_node(
                "Constant",
                [],
                [f"scales{k}"],
                value=numpy_helper.from_array(np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32)),
            ),
            helper.make_node("Resize", [name, "", f"scales{k}"], [f"up{k}"], mode="nearest"),
            helper.make_node("Conv", [f"up{k}", f"w{k}"], [f"c{k}"], kernel_shape=[3, 3], pads=[1] * 4),
        ]
        inits.append(numpy_helper.from_array(rng.standard_normal((cout, cin, 3, 3)).astype(np.float32), f"w{k}"))
        name = f"c{k}"
    graph = helper.make_graph(
        nodes,
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 3, 5])],
        [helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 3, 12, 20])],
        inits,
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)


def run(model: ModelProto, x: NDArray[np.float32]) -> NDArray[Any]:
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess = ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
    return sess.run(None, {model.graph.input[0].name: x})[0]


def apply_pass(model: ModelProto, config: dict[str, Any] | None = None) -> ModelProto:
    config = {"convert_upsample_conv_to_subpixel_conv": True} if config is None else config
    new = shapeshifter(RunConfig(passes={PASS: config}), ModelProto.FromString(model.SerializeToString()))
    assert isinstance(new, ModelProto)
    return new


def op_types(model: ModelProto) -> list[str]:
    return [n.op_type for n in model.graph.node]


class TestConvertUpsampleConvToSubpixelConv(unittest.TestCase):
    def check_converted(self, model: ModelProto) -> ModelProto:
        x = (
            np.random.default_rng(1)
            .standard_normal([d.dim_value for d in model.graph.input[0].type.tensor_type.shape.dim])
            .astype(np.float32)
        )
        ref = run(model, x)
        new = apply_pass(model)
        onnx.checker.check_model(new, full_check=True)
        self.assertNotIn("Resize", op_types(new))
        self.assertIn("DepthToSpace", op_types(new))
        d2s = next(n for n in new.graph.node if n.op_type == "DepthToSpace")
        self.assertEqual(
            helper.get_attribute_value(d2s.attribute[[a.name for a in d2s.attribute].index("mode")]), b"CRD"
        )
        conv = next(n for n in new.graph.node if n.op_type == "Conv" and n.input[0] == model.graph.input[0].name)
        weight = next(i for i in new.graph.initializer if i.name == conv.input[1])
        self.assertEqual(list(weight.dims[2:]), [2, 2])
        np.testing.assert_allclose(run(new, x), ref, rtol=1e-4, atol=1e-4)
        return new

    def test_asymmetric_floor(self) -> None:
        self.check_converted(build_model())

    def test_half_pixel_round_prefer_floor(self) -> None:
        self.check_converted(build_model(ctm="half_pixel", nearest_mode="round_prefer_floor"))

    def test_pytorch_half_pixel(self) -> None:
        self.check_converted(build_model(ctm="pytorch_half_pixel", nearest_mode="round_prefer_ceil"))

    def test_sizes_input(self) -> None:
        self.check_converted(build_model(use_sizes=True, h=5, w=4))

    def test_no_bias_no_pointwise(self) -> None:
        self.check_converted(build_model(bias=False, pointwise=False))

    def test_opset_11(self) -> None:
        self.check_converted(build_model(opset=11))

    def test_opset_18_axes(self) -> None:
        model = build_model(opset=18)
        resize = model.graph.node[0]
        resize.attribute.append(helper.make_attribute("axes", [2, 3]))
        scales = next(i for i in model.graph.initializer if i.name == "scales")
        scales.CopyFrom(numpy_helper.from_array(np.array([2.0, 2.0], dtype=np.float32), "scales"))
        self.check_converted(model)

    def test_opset_18_axes_reversed_sizes(self) -> None:
        model = build_model(opset=18, use_sizes=True, h=5, w=4)
        model.graph.node[0].attribute.append(helper.make_attribute("axes", [3, 2]))
        sizes = next(i for i in model.graph.initializer if i.name == "sizes")
        sizes.CopyFrom(numpy_helper.from_array(np.array([8, 10], dtype=np.int64), "sizes"))
        self.check_converted(model)

    def test_activation_stays_after_conv(self) -> None:
        acts: list[tuple[str, dict[str, Any]]] = [
            ("Relu", {}),
            ("LeakyRelu", {"alpha": 0.1}),
            ("Clip", {}),
            ("Sigmoid", {}),
            ("HardSwish", {}),
        ]
        for act, attrs in acts:
            for pointwise in (True, False):
                with self.subTest(act=act, pointwise=pointwise):
                    new = self.check_converted(build_model(act=act, act_attrs=attrs, pointwise=pointwise))
                    # Conv -> activation stay adjacent; DepthToSpace + Slice follow and write the activation output.
                    self.assertEqual(op_types(new)[:4], ["Conv", act, "DepthToSpace", "Slice"])
                    conv, moved, d2s, crop = new.graph.node[:4]
                    self.assertEqual(moved.input[0], conv.output[0])
                    self.assertEqual(d2s.input[0], moved.output[0])
                    self.assertEqual(crop.output[0], "act_out")
                    self.assertEqual(op_types(new).count(act), 1)
                    self.assertEqual(
                        list(moved.attribute), list(build_model(act=act, act_attrs=attrs).graph.node[2].attribute)
                    )

    def test_prelu_is_not_moved(self) -> None:
        new = self.check_converted(build_model(act="PRelu"))
        self.assertEqual(op_types(new)[:4], ["Conv", "DepthToSpace", "Slice", "PRelu"])

    def test_batch_norm_is_folded(self) -> None:
        for act in (None, "Relu"):
            for pointwise in (True, False):
                with self.subTest(act=act, pointwise=pointwise):
                    new = self.check_converted(build_model(act=act, pointwise=pointwise, bn=True))
                    # The BatchNormalization is folded into the new Conv and the activation stays right after it.
                    expected = ["Conv", *([act] if act else []), "DepthToSpace", "Slice"]
                    self.assertEqual(op_types(new)[: len(expected)], expected)
                    self.assertNotIn("BatchNormalization", op_types(new))
                    self.assertEqual(new.graph.node[len(expected) - 1].output[0], "act_out" if act else "bn_out")
                    inits = {i.name for i in new.graph.initializer}
                    self.assertFalse(inits & {"w", "b", "bn_scale", "bn_shift", "bn_mean", "bn_var"})

    def test_batch_norm_with_runtime_statistics_is_not_folded(self) -> None:
        model = build_model(act="Relu", bn=True)
        model.graph.input.append(helper.make_tensor_value_info("bn_mean", TensorProto.FLOAT, [6]))
        new = self.check_converted(model)
        self.assertEqual(op_types(new)[:5], ["Conv", "DepthToSpace", "Slice", "BatchNormalization", "Relu"])

    def test_skip_non_finite_merged_weights(self) -> None:
        def float16_model(bn: bool, **params: float) -> ModelProto:
            model = build_model(act="Relu", pointwise=False, bn=bn)
            for init in model.graph.initializer:
                if init.name != "scales":
                    value = numpy_helper.to_array(init)
                    value = np.full_like(value, params[init.name]) if init.name in params else value
                    init.CopyFrom(numpy_helper.from_array(value.astype(np.float16), init.name))
            for value_info in (*model.graph.input, *model.graph.output):
                value_info.type.tensor_type.elem_type = TensorProto.FLOAT16
            return model

        # Summing four taps of 20000 and folding gamma / sqrt(var + eps) ~ 3e4 both overflow float16; a negative or
        # NaN variance folds to NaN.
        for params in ({"w": 20000.0}, {"bn_var": 0.0, "bn_scale": 1000.0}, {"bn_var": -1.0}, {"bn_var": np.nan}):
            with self.subTest(**params):
                model = float16_model("w" not in params, **params)
                with self.assertLogs(subpixel_pass.logger.logger, "DEBUG") as logs:
                    self.assert_unchanged(model)
                self.assertIn("is not finite in float16", "\n".join(logs.output))
        x = np.random.default_rng(1).standard_normal([1, 8, 7, 9]).astype(np.float16)
        new = apply_pass(float16_model(True))
        self.assertNotIn("Resize", op_types(new))
        np.testing.assert_allclose(run(new, x), run(float16_model(True), x), rtol=2e-2, atol=2e-2)

    def test_activation_not_moved_when_conv_output_is_shared(self) -> None:
        model = build_model(act="Relu", pointwise=False)
        model.graph.output.append(helper.make_tensor_value_info("conv_out", TensorProto.FLOAT, None))
        new = apply_pass(model)
        self.assertEqual(op_types(new), ["Conv", "DepthToSpace", "Slice", "Relu"])
        x = np.random.default_rng(1).standard_normal([1, 8, 7, 9]).astype(np.float32)
        sess = {
            k: ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])
            for k, m in (("ref", model), ("new", new))
        }
        for ref, out in zip(sess["ref"].run(None, {"x": x}), sess["new"].run(None, {"x": x}), strict=True):
            np.testing.assert_allclose(out, ref, rtol=1e-4, atol=1e-4)

    def assert_unchanged(self, model: ModelProto, config: dict[str, Any] | None = None) -> None:
        new = apply_pass(model, config)
        self.assertEqual(op_types(new), op_types(model))

    def test_skip_linear_resize(self) -> None:
        self.assert_unchanged(build_model(resize_mode="linear"))

    def test_skip_scale_3(self) -> None:
        self.assert_unchanged(build_model(scales=(1.0, 1.0, 3.0, 3.0)))

    def test_skip_asymmetric_ceil(self) -> None:
        self.assert_unchanged(build_model(nearest_mode="ceil"))

    def test_align_corners(self) -> None:
        # With a known input length, align_corners nearest x2 also reads input index y // 2.
        self.check_converted(build_model(ctm="align_corners", nearest_mode="round_prefer_floor"))

    def test_skip_tf_half_pixel_for_nn_ceil(self) -> None:
        self.assert_unchanged(build_model(ctm="tf_half_pixel_for_nn", nearest_mode="ceil"))

    def test_skip_no_padding(self) -> None:
        self.assert_unchanged(build_model(pads=(0, 0, 0, 0)))

    def test_skip_stride_2(self) -> None:
        self.assert_unchanged(build_model(strides=(2, 2)))

    def test_skip_5x5(self) -> None:
        self.assert_unchanged(build_model(kernel=5, pads=(2, 2, 2, 2)))

    def test_skip_disabled(self) -> None:
        self.assert_unchanged(build_model(), {"convert_upsample_conv_to_subpixel_conv": False})

    def test_default_config_enabled(self) -> None:
        self.assertNotIn("Resize", op_types(apply_pass(build_model(), {})))

    def test_skip_opset_10(self) -> None:
        model = build_model()
        model.opset_import[0].version = 10
        self.assertEqual(op_types(apply_pass(model)), op_types(model))

    def test_skip_resize_with_two_consumers(self) -> None:
        model = build_model(pointwise=False)
        model.graph.node.append(helper.make_node("Relu", ["up"], ["up_relu"], name="relu"))
        model.graph.output.append(helper.make_tensor_value_info("up_relu", TensorProto.FLOAT, None))
        self.assert_unchanged(model)

    def test_skip_resize_graph_output(self) -> None:
        model = build_model(pointwise=False)
        model.graph.output.append(helper.make_tensor_value_info("up", TensorProto.FLOAT, None))
        self.assert_unchanged(model)

    def test_skip_group_2(self) -> None:
        model = build_model(pointwise=False)
        weight = next(i for i in model.graph.initializer if i.name == "w")
        weight.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(weight)[:, :4], "w"))
        model.graph.node[1].attribute.append(helper.make_attribute("group", 2))
        self.assert_unchanged(model)

    def test_skip_weight_graph_input(self) -> None:
        model = build_model(pointwise=False)
        weight = next(i for i in model.graph.initializer if i.name == "w")
        model.graph.initializer.remove(weight)
        model.graph.input.append(helper.make_tensor_value_info("w", TensorProto.FLOAT, list(weight.dims)))
        self.assert_unchanged(model)

    def test_skip_initializers_listed_as_graph_inputs(self) -> None:
        model = build_model(pointwise=False)
        for name in ("w", "b", "scales"):
            init = next(i for i in model.graph.initializer if i.name == name)
            model.graph.input.append(helper.make_tensor_value_info(name, init.data_type, list(init.dims)))
        self.assert_unchanged(model)
        x = np.random.default_rng(1).standard_normal([1, 8, 7, 9]).astype(np.float32)
        np.testing.assert_array_equal(run(apply_pass(model), x), run(model, x))

    def test_initializers_listed_as_graph_inputs_after_remove_input_init(self) -> None:
        model = build_model(pointwise=False)
        for init in model.graph.initializer:
            model.graph.input.append(helper.make_tensor_value_info(init.name, init.data_type, list(init.dims)))
        cleaned = shapeshifter(RunConfig(passes={"onnx_remove_input_init": {"remove_input_init": True}}), model)
        assert isinstance(cleaned, ModelProto)
        self.check_converted(cleaned)

    def test_existing_node_name_is_not_reused(self) -> None:
        model = build_model()
        model.graph.node[2].name = "conv_subpixel"
        new = self.check_converted(model)
        names = [n.name for n in new.graph.node]
        self.assertEqual(len(names), len(set(names)))

    def test_graph_input_name_is_not_reused(self) -> None:
        model = build_model()
        model.graph.input[0].name = "conv_subpixel_conv_out"
        model.graph.node[0].input[0] = "conv_subpixel_conv_out"
        new = self.check_converted(model)
        produced = [o for n in new.graph.node for o in n.output] + [i.name for i in new.graph.initializer]
        self.assertNotIn("conv_subpixel_conv_out", produced)

    def test_skip_resize_read_in_subgraph(self) -> None:
        model = build_model(pointwise=False)
        branches = {
            key: helper.make_graph(
                [helper.make_node("ReduceMax", [src], [f"{key}_out"], keepdims=0)],
                key,
                [],
                [helper.make_tensor_value_info(f"{key}_out", TensorProto.FLOAT, None)],
            )
            for key, src in (("then", "up"), ("else", "conv_out"))
        }
        model.graph.node.extend(
            [
                helper.make_node("Constant", [], ["cond"], value=numpy_helper.from_array(np.array(True))),
                helper.make_node(
                    "If", ["cond"], ["if_out"], name="if", then_branch=branches["then"], else_branch=branches["else"]
                ),
            ]
        )
        model.graph.output.append(helper.make_tensor_value_info("if_out", TensorProto.FLOAT, None))
        self.assert_unchanged(model)

    def test_two_stages_unnamed_constant_scales(self) -> None:
        new = self.check_converted(build_two_stage_model())
        self.assertEqual(op_types(new).count("DepthToSpace"), 2)
        self.assertNotIn("Constant", op_types(new))
        names = [n.name for n in new.graph.node]
        self.assertEqual(len(names), len(set(names)))

    def test_skip_qdq_model(self) -> None:
        # The pass works on float models only; run it before quantization.
        self.assert_unchanged(build_qdq_model())

    def test_skip_qdq_weight(self) -> None:
        self.assert_unchanged(build_qdq_model(activation_qdq=False))

    def test_logs(self) -> None:
        with self.assertLogs(subpixel_pass.logger.logger, "DEBUG") as logs:
            apply_pass(build_qdq_model())
            apply_pass(build_model(resize_mode="linear"))
            with mock.patch.object(onnx.shape_inference, "infer_shapes", side_effect=ValueError("too large")):
                apply_pass(build_model())
        messages = "\n".join(logs.output)
        self.assertIn(
            "WARNING:" + subpixel_pass.logger.logger.name + ":Skipped 1 Resize + Conv pairs in Q/DQ form", messages
        )
        self.assertIn("DEBUG:" + subpixel_pass.logger.logger.name + ":Skip Resize resize: mode=linear", messages)
        self.assertIn("1 of 1 Resize nodes do not match", messages)
        self.assertIn("Shape inference failed (too large)", messages)
        self.assertIn("Replaced Resize resize (nearest x2) + Conv conv (3x3)", messages)

    @use_temporary_directory
    def test_cli_yaml(self, tmpdir: str) -> None:
        try:
            from quark.experimental.cli.main import get_cli_parser
            from quark.experimental.cli.main import main as cli

            # The subcommands are imported when the parser is built, not with the module.
            get_cli_parser()
        except ImportError as e:  # the CLI needs optional dependencies, for example timm
            self.skipTest(f"quark CLI is not available: {e}")
        model = build_model()
        input_path = Path(tmpdir, "upsample_conv.onnx").as_posix()
        output_path = Path(tmpdir, "upsample_conv_subpixel.onnx").as_posix()
        yaml_path = Path(tmpdir, "convert_upsample_conv_to_subpixel_conv.yaml").as_posix()
        onnx.save(model, input_path)
        config = {
            "input_model_path": input_path,
            "passes": {PASS: {"convert_upsample_conv_to_subpixel_conv": True}},
            "output_model_path": output_path,
        }
        with open(yaml_path, "w", encoding="utf-8") as f:
            yaml.dump(config, f, sort_keys=False)
        cli(["shapeshifter", yaml_path])
        new = onnx.load(output_path)
        self.assertNotIn("Resize", op_types(new))
        x = np.random.default_rng(2).standard_normal([1, 8, 7, 9]).astype(np.float32)
        np.testing.assert_allclose(run(new, x), run(model, x), rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
