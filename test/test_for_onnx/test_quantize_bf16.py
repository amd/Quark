#
# Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
import copy
import struct
import unittest
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
import pytest
import torch
import torch.nn as nn
from onnx import TensorProto, helper
from onnx import onnx_pb as onnx_proto
from onnxruntime.quantization import CalibrationDataReader

from quark.common.utils.testing_utils import use_temporary_directory
from quark.onnx import Config, ModelQuantizer
from quark.onnx.operators.custom_ops import _COP_DOMAIN, get_library_path
from quark.onnx.quantization.config.custom_config import BF16_CONFIG
from quark.onnx.quantization.quant_utils import COP_DEQUANT_OP_NAME, COP_QUANT_OP_NAME, convert_to_bf16

# float32 exactly halfway between BF16(1.0)=0x3F800000 and BF16(1.0078125)=0x3F810000.
# Tie-breaking modes diverge here:
#   down / half_even  → 1.0        (truncate or round-to-even; BF16 LSB is 0)
#   up / nearest / half_up → 1.0078125
_BF16_TIE_VALUE = struct.unpack("f", struct.pack("I", 0x3F808000))[0]
_BF16_FLOOR = struct.unpack("f", struct.pack("I", 0x3F800000))[0]  # 1.0
_BF16_CEIL = struct.unpack("f", struct.pack("I", 0x3F810000))[0]  # 1.0078125

input_tensor = np.array(
    [
        [
            [
                [0.26921557, 0.79500909, 0.6102178, 0.04375664],
                [0.06221361, 0.98258356, 0.38635129, 0.06492238],
                [0.49631707, 0.35442799, 0.51719146, 0.52100111],
                [0.04145599, 0.88960236, 0.50627326, 0.57204613],
            ],
            [
                [0.99185097, 0.93582153, 0.13174529, 0.42896287],
                [0.14552133, 0.02538564, 0.0732355, 0.25725371],
                [0.09856916, 0.43015628, 0.55679755, 0.66560074],
                [0.9439425, 0.45701841, 0.86791293, 0.64728276],
            ],
            [
                [0.29159685, 0.79021383, 0.3117182, 0.11342342],
                [0.16660495, 0.46426165, 0.31348552, 0.143383],
                [0.96454802, 0.63258874, 0.30295267, 0.96720039],
                [0.29879457, 0.79916527, 0.02905061, 0.20115725],
            ],
        ]
    ]
).astype(np.float32)

output_golden = np.array([[-0.5097736]], dtype=np.float32)


class DataReader(CalibrationDataReader):
    def __init__(self, input_tensor):
        self.data = [input_tensor]
        self.input_name = "input"
        self.index = 0

    def get_next(self):
        if self.index < len(self.data):
            input_dict = {self.input_name: self.data[self.index]}
            self.index += 1
            return input_dict
        else:
            return None

    def rewind(self):
        self.index = 0


class DoubleConvModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, stride=1, padding=1)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=1, kernel_size=3, stride=1, padding=1)
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(1, 1)

        with torch.no_grad():
            self.conv2.weight *= 100.0

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.global_avg_pool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


def prepare_add_model(tmp_path):
    """Build a single-Add ONNX model with a large-valued initializer and save it to tmp_path.

    :param str tmp_path: Directory in which to save the float and output model files.

    :return: A tuple of ``(fp32_model_path, quantized_model_path)`` as POSIX strings.
    """
    initializer_value = np.full((1, 3, 4, 4), 3.39e38, dtype=np.float32)
    initializer_tensor = helper.make_tensor(
        name="initializer_tensor",
        data_type=TensorProto.FLOAT,
        dims=initializer_value.shape,
        vals=initializer_value.flatten().tolist(),
    )

    input_tensor = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 4, 4])

    output_tensor = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3, 4, 4])

    node = helper.make_node("Add", inputs=["input", "initializer_tensor"], outputs=["output"])

    graph = helper.make_graph(
        nodes=[node],
        name="example_graph",
        inputs=[input_tensor],
        outputs=[output_tensor],
        initializer=[initializer_tensor],
    )

    opset_version = 13
    model = helper.make_model(
        graph, producer_name="example_model", opset_imports=[helper.make_opsetid("", opset_version)], ir_version=10
    )

    onnx_model_path = Path(tmp_path, "add_model.onnx").as_posix()
    onnx_quantized_model_path = Path(tmp_path, "add_bf16_model.onnx").as_posix()
    onnx.save(model, onnx_model_path)
    print(f"Model has been saved to {onnx_model_path}")
    return onnx_model_path, onnx_quantized_model_path


def prepare_conv_model(tmp_path):
    """Export a DoubleConvModel to ONNX and save it to tmp_path.

    :param str tmp_path: Directory in which to save the float and output model files.

    :return: A tuple of ``(fp32_model_path, quantized_model_path)`` as POSIX strings.
    """
    torch.manual_seed(42)
    model = DoubleConvModel()

    dummy_input = torch.randn(1, 3, 4, 4)
    onnx_model_path = Path(tmp_path, "double_conv_model.onnx").as_posix()
    onnx_quantized_model_path = Path(tmp_path, "bf16.onnx").as_posix()
    torch.onnx.export(
        model,
        dummy_input,
        onnx_model_path,
        input_names=["input"],
        output_names=["output"],
        opset_version=17,
        dynamo=False,
    )

    print(f"Model has been saved to {onnx_model_path}")
    return onnx_model_path, onnx_quantized_model_path


def prepare_constant_model(tmp_path):
    """Build a single-Constant ONNX model and save it to tmp_path.

    :param str tmp_path: Directory in which to save the float and output model files.

    :return: A tuple of ``(fp32_model_path, bf16_model_path)`` as POSIX strings.
    """
    value = np.array([1, 2, 3], dtype=np.float32)
    const_tensor = onnx.numpy_helper.from_array(value, name="const_value")

    constant_node = helper.make_node("Constant", inputs=[], outputs=["const_output"], value=const_tensor)

    graph = helper.make_graph(
        nodes=[constant_node],
        name="ConstantGraph",
        inputs=[],
        outputs=[helper.make_tensor_value_info("const_output", onnx.TensorProto.FLOAT, [3])],
        initializer=[],
    )

    model = helper.make_model(graph, producer_name="constant-model", ir_version=10)
    fp32_model_path = Path(tmp_path, "constant_model.onnx").as_posix()
    bf16_model_path = Path(tmp_path, "bf16.onnx").as_posix()
    onnx.save(model, fp32_model_path)
    return fp32_model_path, bf16_model_path


def prepare_cast_model(tmp_path):
    """Build a Cast-then-Conv ONNX model and save it to tmp_path.

    :param str tmp_path: Directory in which to save the float and output model files.

    :return: A tuple of ``(fp32_model_path, bf16_model_path)`` as POSIX strings.
    """
    input_tensor = helper.make_tensor_value_info("input", TensorProto.INT32, [1, 3, 5, 5])
    output_tensor = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 1, 3, 3])

    cast_node = helper.make_node(
        op_type="Cast", inputs=["input"], outputs=["cast_output"], to=TensorProto.FLOAT, name="CastToFloat32"
    )

    weight_tensor = helper.make_tensor(
        name="conv_weight",
        data_type=TensorProto.FLOAT,
        dims=[1, 3, 3, 3],
        vals=np.random.randn(1, 3, 3, 3).astype(np.float32).flatten().tolist(),
    )

    conv_node = helper.make_node(
        op_type="Conv", inputs=["cast_output", "conv_weight"], outputs=["output"], name="ConvNode"
    )

    graph = helper.make_graph(
        nodes=[cast_node, conv_node],
        name="CastAndConvGraph",
        inputs=[input_tensor],
        outputs=[output_tensor],
        initializer=[weight_tensor],
    )

    model = helper.make_model(graph, producer_name="onnx-cast-and-conv-example", ir_version=10)
    fp32_model_path = Path(tmp_path, "cast_model.onnx").as_posix()
    bf16_model_path = Path(tmp_path, "bf16.onnx").as_posix()
    onnx.save(model, fp32_model_path)
    return fp32_model_path, bf16_model_path


def prepare_2output_model(tmp_path):
    """Build a two-Conv ONNX model with two graph outputs and save it to tmp_path.

    :param str tmp_path: Directory in which to save the float and output model files.

    :return: A tuple of ``(fp32_model_path, bf16_model_path)`` as POSIX strings.
    """
    input_tensor = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 5, 5])
    conv1_output_tensor = helper.make_tensor_value_info("conv1_output", TensorProto.FLOAT, [1, 4, 3, 3])
    final_output_tensor = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 2, 1, 1])

    conv1_weight = helper.make_tensor(
        name="conv1_weight",
        data_type=TensorProto.FLOAT,
        dims=[4, 3, 3, 3],
        vals=np.random.randn(4, 3, 3, 3).astype(np.float32).flatten().tolist(),
    )

    conv2_weight = helper.make_tensor(
        name="conv2_weight",
        data_type=TensorProto.FLOAT,
        dims=[2, 4, 3, 3],
        vals=np.random.randn(2, 4, 3, 3).astype(np.float32).flatten().tolist(),
    )

    conv1_node = helper.make_node(
        op_type="Conv", inputs=["input", "conv1_weight"], outputs=["conv1_output"], name="Conv1"
    )

    conv2_node = helper.make_node(
        op_type="Conv", inputs=["conv1_output", "conv2_weight"], outputs=["output"], name="Conv2"
    )

    graph = helper.make_graph(
        nodes=[conv1_node, conv2_node],
        name="TwoConvGraph",
        inputs=[input_tensor],
        outputs=[conv1_output_tensor, final_output_tensor],
        initializer=[conv1_weight, conv2_weight],
    )

    model = helper.make_model(graph, producer_name="onnx-two-conv-example", ir_version=10)
    fp32_model_path = Path(tmp_path, "2output_model.onnx").as_posix()
    bf16_model_path = Path(tmp_path, "bf16.onnx").as_posix()
    onnx.save(model, fp32_model_path)
    return fp32_model_path, bf16_model_path


def prepare_config():
    """Build a BF16 quantization config with EnableVaimlBF16 enabled.

    :return: A :class:`Config` instance configured for BF16 quantization.
    """
    config_copy = copy.deepcopy(BF16_CONFIG)
    config_copy.extra_options["EnableVaimlBF16"] = True
    quant_config = Config(global_quant_config=config_copy)
    return quant_config


def prepare_bf16_with_cast_config():
    """Build a BF16 quantization config with BF16QDQToCast enabled.

    :return: A :class:`Config` instance configured for BF16 quantization with Cast replacement.
    """
    config_copy = copy.deepcopy(BF16_CONFIG)
    config_copy.extra_options["BF16QDQToCast"] = True
    quant_config = Config(global_quant_config=config_copy)
    return quant_config


def prepare_data():
    """Create a :class:`DataReader` wrapping the module-level ``input_tensor``.

    :return: A :class:`DataReader` instance ready for calibration.
    """
    data_reader = DataReader(input_tensor)
    return data_reader


def prepare_quantizer(quant_config):
    """Instantiate a :class:`ModelQuantizer` from the given config.

    :param Config quant_config: Quantization configuration to use.

    :return: A :class:`ModelQuantizer` instance.
    """
    quantizer = ModelQuantizer(quant_config)
    return quantizer


def quantize_static(quantizer, input_model_path, output_model_path, data_reader):
    """Run static quantization on the model at input_model_path and save the result.

    :param ModelQuantizer quantizer: Configured quantizer instance.
    :param str input_model_path: Path to the float ONNX model to quantize.
    :param str output_model_path: Path where the quantized ONNX model will be written.
    :param CalibrationDataReader data_reader: Calibration data reader.

    :return: The path to the saved quantized model.
    """
    quantizer.quantize_model(input_model_path, output_model_path, data_reader)
    print("Quantized the ONNX model and saved it at:", output_model_path)
    return output_model_path


def infer_quantized_model(quantized_model_path):
    """Load a quantized ONNX model and run inference with the module-level input tensor.

    :param str quantized_model_path: Path to the quantized ONNX model file.

    :return: The raw ORT output list from a single forward pass.
    """
    sess = onnxruntime.InferenceSession(quantized_model_path)
    input_name = sess.get_inputs()[0].name
    output_name = sess.get_outputs()[0].name
    input_data = input_tensor
    output = sess.run([output_name], {input_name: input_data})
    print(f"Model output: {output}")
    return output


def tensor_quantize_bf16_with_cast(tmp_path):
    """Quantize an Add model to BF16 with Cast replacement and save the result.

    :param str tmp_path: Directory used for intermediate and output model files.
    """
    input_model_path, output_model_path = prepare_add_model(tmp_path)
    data_reader = prepare_data()
    quant_config = prepare_bf16_with_cast_config()
    quantizer = prepare_quantizer(quant_config)
    _ = quantize_static(quantizer, input_model_path, output_model_path, data_reader)


def tensor_quantize(tmp_path):
    """Quantize the conv model to BF16 and run inference, returning the output.

    :param str tmp_path: Directory used for intermediate and output model files.

    :return: The raw ORT output list from a single forward pass on the quantized model.
    """
    input_model_path, output_model_path = prepare_conv_model(tmp_path)
    data_reader = prepare_data()
    quant_config = prepare_config()
    quantizer = prepare_quantizer(quant_config)
    quantized_model_path = quantize_static(quantizer, input_model_path, output_model_path, data_reader)
    output = infer_quantized_model(quantized_model_path)
    return output


def test_conv_model_convert_fp32_to_bf16(tmp_path):
    """Assert that all initializers in the conv model are converted from FP32 to BF16.

    :param str tmp_path: Directory used for intermediate and output model files.
    """
    input_model_path, output_model_path = prepare_conv_model(tmp_path)
    fp32_model = onnx.load(input_model_path)
    qType = onnx_proto.TensorProto.BFLOAT16
    bf16_model = convert_to_bf16(fp32_model, qType)
    fp32_flag = 0
    bf16_flag = 0
    for init in bf16_model.graph.initializer:
        if init.data_type == 1:
            fp32_flag += 1
        elif init.data_type == 16:
            bf16_flag += 1
    assert fp32_flag == 0 and bf16_flag > 0, "Failed. The conv model can not convert from fp32 to bf16."


def test_constant_model_convert_fp32_to_bf16(tmp_path):
    """Assert that all initializers in the constant model are converted from FP32 to BF16.

    :param str tmp_path: Directory used for intermediate and output model files.
    """
    input_model_path, output_model_path = prepare_constant_model(tmp_path)
    fp32_model = onnx.load(input_model_path)
    qType = onnx_proto.TensorProto.BFLOAT16
    bf16_model = convert_to_bf16(fp32_model, qType)
    fp32_flag = 0
    for init in bf16_model.graph.initializer:
        if init.data_type == 1:
            fp32_flag += 1
    assert fp32_flag == 0, "Failed. The constant model can not convert from fp32 to bf16."


def test_cast_model_convert_fp32_to_bf16(tmp_path):
    """Assert that all initializers in the Cast-Conv model are converted from FP32 to BF16.

    :param str tmp_path: Directory used for intermediate and output model files.
    """
    input_model_path, output_model_path = prepare_cast_model(tmp_path)
    fp32_model = onnx.load(input_model_path)
    qType = onnx_proto.TensorProto.BFLOAT16
    bf16_model = convert_to_bf16(fp32_model, qType)
    fp32_flag = 0
    bf16_flag = 0
    for init in bf16_model.graph.initializer:
        if init.data_type == 1:
            fp32_flag += 1
        elif init.data_type == 16:
            bf16_flag += 1
    assert fp32_flag == 0 and bf16_flag > 0, "Failed. The cast model can not convert from fp32 to bf16."


def test_2output_model_convert_fp32_to_bf16(tmp_path):
    """Assert that all initializers in the two-output model are converted from FP32 to BF16.

    :param str tmp_path: Directory used for intermediate and output model files.
    """
    input_model_path, output_model_path = prepare_2output_model(tmp_path)
    fp32_model = onnx.load(input_model_path)
    qType = onnx_proto.TensorProto.BFLOAT16
    bf16_model = convert_to_bf16(fp32_model, qType)
    fp32_flag = 0
    bf16_flag = 0
    for init in bf16_model.graph.initializer:
        if init.data_type == 1:
            fp32_flag += 1
        elif init.data_type == 16:
            bf16_flag += 1
    assert fp32_flag == 0 and bf16_flag > 0, "Failed. The 2output model can not convert from fp32 to bf16."


class TestTensorQuantize(unittest.TestCase):
    @use_temporary_directory
    def test_quantize_bf16_with_cast(self, tmpdir: str):
        tensor_quantize_bf16_with_cast(tmpdir)

    @use_temporary_directory
    def test_quantize_remove_bf16_cast(self, tmpdir: str):
        output = tensor_quantize(tmpdir)
        comp_equal = np.allclose(output, output_golden, atol=1e-1)
        self.assertEqual(comp_equal, True)

    @use_temporary_directory
    def test_quantize_conv_model_convert_fp32_to_bf16(self, tmpdir: str):
        fp32_flag = test_conv_model_convert_fp32_to_bf16(tmpdir)
        self.assertEqual(fp32_flag, None)

    @use_temporary_directory
    def test_quantize_constant_model_convert_fp32_to_bf16(self, tmpdir: str):
        fp32_flag = test_constant_model_convert_fp32_to_bf16(tmpdir)
        self.assertEqual(fp32_flag, None)

    @use_temporary_directory
    def test_quantize_cast_model_convert_fp32_to_bf16(self, tmpdir: str):
        fp32_flag = test_cast_model_convert_fp32_to_bf16(tmpdir)
        self.assertEqual(fp32_flag, None)

    @use_temporary_directory
    def test_quantize_2output_model_convert_fp32_to_bf16(self, tmpdir: str):
        fp32_flag = test_2output_model_convert_fp32_to_bf16(tmpdir)
        self.assertEqual(fp32_flag, None)


def _set_round_mode_on_qdq_nodes(model: onnx.ModelProto, round_mode: str) -> onnx.ModelProto:
    """Return a copy of *model* with round_mode set on every ExtendedQ/DQ node.

    :param onnx.ModelProto model: The source model to patch.
    :param str round_mode: The round_mode attribute value to set (e.g. ``"half_even"``).

    :return: A deep copy of *model* with the round_mode attribute applied to all
        ExtendedQuantizeLinear and ExtendedDequantizeLinear nodes.
    """
    model = copy.deepcopy(model)
    for node in model.graph.node:
        if node.op_type in (COP_QUANT_OP_NAME, COP_DEQUANT_OP_NAME):
            # Remove existing round_mode attribute if present, then add the new one.
            attrs = [a for a in node.attribute if a.name != "round_mode"]
            del node.attribute[:]
            node.attribute.extend(attrs)
            node.attribute.append(onnx.helper.make_attribute("round_mode", round_mode))
    return model


def _ort_session(model_path: str) -> onnxruntime.InferenceSession:
    """Create an ORT InferenceSession with the Quark custom-op library registered.

    :param str model_path: Path to the ``.onnx`` model file to load.

    :return: An ``InferenceSession`` configured with the CPU execution provider and
        the Quark custom-op library, ready for inference.
    """
    so = onnxruntime.SessionOptions()
    so.register_custom_ops_library(get_library_path("CPU"))
    return onnxruntime.InferenceSession(model_path, so, providers=["CPUExecutionProvider"])


class TestBF16QDQRoundMode(unittest.TestCase):
    """Tests for the round_mode attribute on ExtendedQuantizeLinear / ExtendedDequantizeLinear."""

    def _quantize_conv_model(self, tmpdir: str) -> str:
        """Quantize the conv model to BF16 and return the path to the quantized ONNX file.

        :param str tmpdir: Temporary directory for intermediate and output model files.

        :return: Path to the saved quantized ONNX model file.
        """
        input_model_path, output_model_path = prepare_conv_model(tmpdir)
        data_reader = prepare_data()
        quantizer = prepare_quantizer(prepare_config())
        quantize_static(quantizer, input_model_path, output_model_path, data_reader)
        return output_model_path

    @use_temporary_directory
    def test_quantized_model_has_bf16_cast_nodes(self, tmpdir: str) -> None:
        """ModelQuantizer BF16 output (EnableVaimlBF16=True) uses Cast nodes, not custom QDQ."""
        model_path = self._quantize_conv_model(tmpdir)
        model = onnx.load(model_path)
        op_types = {n.op_type for n in model.graph.node}
        self.assertIn("Cast", op_types)

    @use_temporary_directory
    def test_round_mode_attribute_accepted_by_runtime(self, tmpdir: str) -> None:
        """All five round_mode values are accepted by ORT without error on a BF16 quantized model."""
        model_path = self._quantize_conv_model(tmpdir)
        base_model = onnx.load(model_path)

        for mode in ("down", "up", "nearest", "half_up", "half_even"):
            with self.subTest(round_mode=mode):
                patched = _set_round_mode_on_qdq_nodes(base_model, mode)
                patched_path = str(Path(tmpdir, f"bf16_{mode}.onnx"))
                onnx.save(patched, patched_path)
                sess = _ort_session(patched_path)
                out = sess.run(None, {"input": input_tensor})[0]
                self.assertEqual(out.dtype, np.float32)

    @use_temporary_directory
    def test_round_mode_half_even_matches_default(self, tmpdir: str) -> None:
        """Explicitly setting round_mode='half_even' produces the same output as no round_mode (default)."""
        model_path = self._quantize_conv_model(tmpdir)
        base_model = onnx.load(model_path)

        sess_default = _ort_session(model_path)
        out_default = sess_default.run(None, {"input": input_tensor})[0]

        patched = _set_round_mode_on_qdq_nodes(base_model, "half_even")
        patched_path = str(Path(tmpdir, "bf16_half_even.onnx"))
        onnx.save(patched, patched_path)
        sess_half_even = _ort_session(patched_path)
        out_half_even = sess_half_even.run(None, {"input": input_tensor})[0]

        np.testing.assert_array_equal(
            out_default, out_half_even, err_msg="round_mode='half_even' should match the default (no attribute)"
        )

    @use_temporary_directory
    def test_bf16_round_mode_numerical_tie_breaking(self, tmpdir: str) -> None:
        """Tie-breaking: on a value exactly halfway between two BF16 values, down/half_even
        round to the floor and up/nearest/half_up round to the ceil."""
        # Build a minimal BF16 QDQ model: scale=1, zp=0, input is the tie value.
        # With scale=1 and zp=0 the QDQ round-trip reduces to pure BF16 rounding.
        scale = np.array([1.0], dtype=np.float32)
        zp = np.zeros((1,), dtype=np.float32)
        x = np.array([[[_BF16_TIE_VALUE]]], dtype=np.float32)

        quant_params = [
            helper.make_node(
                "Constant", [], ["y_scale"], value=helper.make_tensor("y_scale", TensorProto.FLOAT, scale.shape, scale)
            ),
            helper.make_node(
                "Constant",
                [],
                ["y_zero_point"],
                value=helper.make_tensor("y_zero_point", TensorProto.BFLOAT16, zp.shape, zp),
            ),
            helper.make_node(
                "Constant", [], ["x_scale"], value=helper.make_tensor("x_scale", TensorProto.FLOAT, scale.shape, scale)
            ),
            helper.make_node(
                "Constant",
                [],
                ["x_zero_point"],
                value=helper.make_tensor("x_zero_point", TensorProto.BFLOAT16, zp.shape, zp),
            ),
        ]

        rounds_down = ("down", "half_even")
        rounds_up = ("up", "nearest", "half_up")

        for mode in rounds_down + rounds_up:
            with self.subTest(round_mode=mode):
                graph = helper.make_graph(
                    nodes=[
                        helper.make_node(
                            COP_QUANT_OP_NAME,
                            ["x", "y_scale", "y_zero_point"],
                            ["q_out"],
                            domain=_COP_DOMAIN,
                            round_mode=mode,
                        ),
                        helper.make_node(
                            COP_DEQUANT_OP_NAME,
                            ["q_out", "x_scale", "x_zero_point"],
                            ["y"],
                            domain=_COP_DOMAIN,
                            round_mode=mode,
                        ),
                    ]
                    + quant_params,
                    name="tie-test",
                    inputs=[helper.make_tensor_value_info("x", TensorProto.FLOAT, None)],
                    outputs=[helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
                )
                model = helper.make_model(
                    graph, producer_name="quark.onnx", ir_version=8, opset_imports=[helper.make_operatorsetid("", 11)]
                )
                model_path = str(Path(tmpdir, f"tie_{mode}.onnx"))
                onnx.save(model, model_path)

                sess = _ort_session(model_path)
                out = sess.run(None, {"x": x})[0]
                val = float(out.flat[0])

                if mode in rounds_down:
                    self.assertAlmostEqual(
                        val, _BF16_FLOOR, places=6, msg=f"round_mode='{mode}' should round down on tie"
                    )
                else:
                    self.assertAlmostEqual(val, _BF16_CEIL, places=6, msg=f"round_mode='{mode}' should round up on tie")


# float32 bit patterns around the BF16 grid above 1.0, by the residual dropped to reach BF16 (its low
# 16 bits) and the parity of the BF16 mantissa it would keep.
_BF16_ROUNDING_INPUTS = {
    "exact": 0x3F800000,
    "below_half_even": 0x3F804000,
    "above_half_even": 0x3F80C000,
    "tie_even": 0x3F808000,
    "tie_odd": 0x3F818000,
}
# The BF16 (high 16 bits) each mode gives the positive value.
_BF16_ROUNDED_POSITIVE = {
    "up": [0x3F80, 0x3F81, 0x3F81, 0x3F81, 0x3F82],
    "down": [0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F81],
    "nearest": [0x3F80, 0x3F80, 0x3F81, 0x3F81, 0x3F82],
    "half_up": [0x3F80, 0x3F80, 0x3F81, 0x3F81, 0x3F82],
    "half_even": [0x3F80, 0x3F80, 0x3F81, 0x3F80, 0x3F82],
}


def _bf16_qdq(x: np.ndarray, round_mode: str) -> np.ndarray:
    """ExtendedQuantizeLinear to BF16 then back, with a scale of 1, on the CPU custom-op library."""
    attributes = {"round_mode": round_mode}
    graph = helper.make_graph(
        [
            helper.make_node(COP_QUANT_OP_NAME, ["x", "s", "z"], ["q"], domain=_COP_DOMAIN, **attributes),
            helper.make_node(COP_DEQUANT_OP_NAME, ["q", "s", "z"], ["y"], domain=_COP_DOMAIN, **attributes),
        ],
        "bf16_qdq",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [len(x)])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [len(x)])],
        [
            helper.make_tensor("s", TensorProto.FLOAT, [], [1.0]),
            helper.make_tensor("z", TensorProto.BFLOAT16, [], [0.0]),
        ],
    )
    opsets = [helper.make_opsetid("", 21), helper.make_opsetid(_COP_DOMAIN, 1)]
    model = helper.make_model(graph, opset_imports=opsets, ir_version=10)
    options = onnxruntime.SessionOptions()
    options.register_custom_ops_library(get_library_path("CPU"))
    session = onnxruntime.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
    return session.run(None, {"x": x})[0]


@pytest.mark.parametrize("round_mode", list(_BF16_ROUNDED_POSITIVE))
def test_bf16_round_mode_values(round_mode: str) -> None:
    """Every round_mode on positive and negative values: float32 is sign-magnitude, so a negative
    value rounds to the negated BF16 of its magnitude, except for the ties of "nearest", which go
    toward +inf and so toward zero (QUARK-1701)."""
    positive = np.array(list(_BF16_ROUNDING_INPUTS.values()), dtype=np.uint32).view(np.float32)
    expected_positive = np.array(_BF16_ROUNDED_POSITIVE[round_mode], dtype=np.uint32) << 16
    expected_negative = expected_positive.copy()
    if round_mode == "nearest":
        ties = [i for i, name in enumerate(_BF16_ROUNDING_INPUTS) if name.startswith("tie")]
        expected_negative[ties] = np.array(_BF16_ROUNDED_POSITIVE["down"], dtype=np.uint32)[ties] << 16

    names = list(_BF16_ROUNDING_INPUTS)
    for sign, x, expected in (("+", positive, expected_positive), ("-", -positive, expected_negative)):
        got = np.abs(_bf16_qdq(x, round_mode)).view(np.uint32)
        for name, got_bits, want_bits in zip(names, got, expected, strict=True):
            assert got_bits == want_bits, f"{sign}{name}: got {got_bits:#010x}, expected {want_bits:#010x}"


if __name__ == "__main__":
    unittest.main()
