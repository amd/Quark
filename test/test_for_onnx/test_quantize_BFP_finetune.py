#
# Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
import copy
import unittest

import numpy as np
import onnxruntime
from onnx_testing_utils import prepare_model, run_onnx_op_variants
from onnxruntime.quantization import CalibrationDataReader

from quark.common.utils.testing_utils import (
    assert_outputs_equivalent,
    require_torch_cuda,
    use_temporary_directory,
)
from quark.onnx import Config, ModelQuantizer, get_library_path
from quark.onnx.quantization.config.custom_config import BFP16_CONFIG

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

output_tensor = np.array(
    [
        [
            [
                [0.2421875, 0.1484375, 0.015625, -0.05078125],
                [0.1328125, -0.03515625, 0.125, 0.03125],
                [0.109375, 0.25390625, 0.40625, 0.1015625],
                [0.13671875, 0.12109375, 0.21875, 0.2734375],
            ]
        ]
    ]
).astype(np.float32)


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


def prepare_config(op_device="CPU", in_device="CPU"):
    config_copy = copy.deepcopy(BFP16_CONFIG)
    config_copy.include_fast_ft = True

    def device_config(device):
        if device == "CPU":
            true_device = "cpu"
        elif device == "CUDA":
            true_device = "cuda:0"
        else:
            true_device = "cpu"
        return true_device

    optim_device = device_config(op_device)
    infer_device = device_config(in_device)
    config_copy.extra_options = {
        "FastFinetune": {
            "LearningRate": 0.1,
            "OptimAlgorithm": "adaquant",
            "OptimDevice": optim_device,
            "InferDevice": infer_device,
            "DedicateDQNode": True,
        }
    }
    quant_config = Config(global_quant_config=config_copy)
    return quant_config


def prepare_config_with_convert_to_bfloat(convert_to_bfloat_before_bfp: int, convert_to_bfloat_with_rounding_mode: int):
    """Build a BFP16 config with the given convert_to_bfloat attributes.

    :param int convert_to_bfloat_before_bfp: Value of the attribute (1 = cast then BFP, 2 = cast only).
    :param int convert_to_bfloat_with_rounding_mode: Rounding mode for the BF16 cast step.

    :return: A :class:`Config` instance configured accordingly with FastFinetune on CPU.
    """
    config_copy = copy.deepcopy(BFP16_CONFIG)
    config_copy.include_fast_ft = True
    config_copy.extra_options["BFPAttributes"] = {
        **config_copy.extra_options.get("BFPAttributes", {}),
        "convert_to_bfloat_before_bfp": convert_to_bfloat_before_bfp,
        "convert_to_bfloat_with_rounding_mode": convert_to_bfloat_with_rounding_mode,
    }
    config_copy.extra_options["FastFinetune"] = {
        "LearningRate": 0.1,
        "OptimAlgorithm": "adaquant",
        "OptimDevice": "cpu",
        "InferDevice": "cpu",
        "DedicateDQNode": True,
    }
    return Config(global_quant_config=config_copy)


def prepare_data():
    data_reader = DataReader(input_tensor)
    return data_reader


def prepare_quantizer(quant_config):
    quantizer = ModelQuantizer(quant_config)
    return quantizer


def quantize_static(quantizer, input_model_path, output_model_path, data_reader):
    quantizer.quantize_model(input_model_path, output_model_path, data_reader)
    print("Quantized the ONNX model and saved it at:", output_model_path)
    return output_model_path


def infer_quantized_model(quantized_model_path, device="CPU"):
    if device != "CPU":
        if "ROCMExecutionProvider" in onnxruntime.get_available_providers():
            device = "ROCM"
            providers = ["ROCMExecutionProvider"]
        elif "CUDAExecutionProvider" in onnxruntime.get_available_providers():
            device = "CUDA"
            providers = ["CUDAExecutionProvider"]
        else:
            device = "CPU"
            providers = ["CPUExecutionProvider"]
    else:
        device = "CPU"
        providers = ["CPUExecutionProvider"]

    so = onnxruntime.SessionOptions()
    so.register_custom_ops_library(get_library_path(device))
    sess = onnxruntime.InferenceSession(quantized_model_path, so, providers=providers)
    input_name = sess.get_inputs()[0].name
    output_name = sess.get_outputs()[0].name
    input_data = input_tensor
    output = sess.run([output_name], {input_name: input_data})
    print(f"Model output: {output}")
    return output


def tensor_quantize(output_dir: str, torch_device="CPU", ort_device="CPU"):
    input_model_path, output_model_path = prepare_model(output_dir)
    data_reader = prepare_data()
    quant_config = prepare_config(torch_device, ort_device)
    quantizer = prepare_quantizer(quant_config)
    quantized_model_path = quantize_static(quantizer, input_model_path, output_model_path, data_reader)
    output = infer_quantized_model(quantized_model_path, ort_device)
    return output


def tensor_quantize_with_convert_to_bfloat(
    output_dir: str, convert_to_bfloat_before_bfp: int, convert_to_bfloat_with_rounding_mode: int
):
    """Quantize the conv model with the given convert_to_bfloat attributes and run CPU inference.

    :param str output_dir: Directory for intermediate and output model files.
    :param int convert_to_bfloat_before_bfp: Value of the attribute (1 = cast then BFP, 2 = cast only).
    :param int convert_to_bfloat_with_rounding_mode: Rounding mode for the BF16 cast step.

    :return: The raw ORT output list from a single forward pass on the quantized model.
    """
    input_model_path, output_model_path = prepare_model(output_dir)
    data_reader = prepare_data()
    quant_config = prepare_config_with_convert_to_bfloat(
        convert_to_bfloat_before_bfp=convert_to_bfloat_before_bfp,
        convert_to_bfloat_with_rounding_mode=convert_to_bfloat_with_rounding_mode,
    )
    quantizer = prepare_quantizer(quant_config)
    quantized_model_path = quantize_static(quantizer, input_model_path, output_model_path, data_reader)
    return infer_quantized_model(quantized_model_path)


class TestTensorQuantize(unittest.TestCase):
    # ``run_onnx_op_variants`` runs the pipeline under each loaded ops surface
    # and asserts bit-exact stable-vs-legacy equivalence when both are present.
    @use_temporary_directory
    def test_quantize_BFP_cpu_cpu_fastfinetune(self, tmpdir: str):
        out = run_onnx_op_variants(lambda: tensor_quantize(tmpdir, "CPU", "CPU"))
        assert_outputs_equivalent(out[0], output_tensor, atol=1e-1)

    @use_temporary_directory
    @require_torch_cuda
    def test_quantize_BFP_cuda_cpu_fastfinetune(self, tmpdir: str):
        out = run_onnx_op_variants(lambda: tensor_quantize(tmpdir, "CUDA", "CPU"))
        assert_outputs_equivalent(out[0], output_tensor, atol=1e-1)

    @use_temporary_directory
    @require_torch_cuda
    def test_quantize_BFP_cpu_cuda_fastfinetune(self, tmpdir: str):
        out = run_onnx_op_variants(lambda: tensor_quantize(tmpdir, "CPU", "CUDA"))
        assert_outputs_equivalent(out[0], output_tensor, atol=1e-1)

    @use_temporary_directory
    @require_torch_cuda
    def test_quantize_BFP_cuda_cuda_fastfinetune(self, tmpdir: str):
        out = run_onnx_op_variants(lambda: tensor_quantize(tmpdir, "CUDA", "CUDA"))
        assert_outputs_equivalent(out[0], output_tensor, atol=1e-1)

    @use_temporary_directory
    def test_quantize_BFP_convert_to_bfloat_before_bfp_1a(self, tmpdir: str):
        """convert_to_bfloat_before_bfp=1 casts inputs to BF16 precision before BFP quantization.

        The output must be float32, have the same shape as the standard BFP16 output,
        and be numerically close to it (within a loose tolerance that accounts for the
        extra BF16 rounding applied before BFP block quantization).
        """
        out = run_onnx_op_variants(
            lambda: tensor_quantize_with_convert_to_bfloat(
                tmpdir, convert_to_bfloat_before_bfp=1, convert_to_bfloat_with_rounding_mode=0
            )
        )
        self.assertEqual(out[0].dtype, np.float32)
        self.assertEqual(out[0].shape, output_tensor.shape)
        assert_outputs_equivalent(out[0], output_tensor, atol=5e-1)

    @use_temporary_directory
    def test_quantize_BFP_convert_to_bfloat_before_bfp_1b(self, tmpdir: str):
        """convert_to_bfloat_before_bfp=1 casts inputs to BF16 precision before BFP quantization.

        The output must be float32, have the same shape as the standard BFP16 output,
        and be numerically close to it (within a loose tolerance that accounts for the
        extra BF16 rounding applied before BFP block quantization).
        """
        out = run_onnx_op_variants(
            lambda: tensor_quantize_with_convert_to_bfloat(
                tmpdir, convert_to_bfloat_before_bfp=1, convert_to_bfloat_with_rounding_mode=1
            )
        )
        self.assertEqual(out[0].dtype, np.float32)
        self.assertEqual(out[0].shape, output_tensor.shape)
        assert_outputs_equivalent(out[0], output_tensor, atol=5e-1)

    @use_temporary_directory
    def test_quantize_BFP_convert_to_bfloat_before_bfp_2a(self, tmpdir: str):
        """convert_to_bfloat_before_bfp=2 skips BFP quantization and performs a BF16 cast only.

        The output must be float32, have the same shape as the input, and be
        numerically close to the standard BFP16 output (within a loose tolerance
        that accounts for the absence of BFP block-level quantization).
        """
        out = run_onnx_op_variants(
            lambda: tensor_quantize_with_convert_to_bfloat(
                tmpdir, convert_to_bfloat_before_bfp=2, convert_to_bfloat_with_rounding_mode=2
            )
        )
        self.assertEqual(out[0].dtype, np.float32)
        self.assertEqual(out[0].shape, output_tensor.shape)
        assert_outputs_equivalent(out[0], output_tensor, atol=5e-1)

    @use_temporary_directory
    def test_quantize_BFP_convert_to_bfloat_before_bfp_2b(self, tmpdir: str):
        """convert_to_bfloat_before_bfp=2 skips BFP quantization and performs a BF16 cast only.

        The output must be float32, have the same shape as the input, and be
        numerically close to the standard BFP16 output (within a loose tolerance
        that accounts for the absence of BFP block-level quantization).
        """
        out = run_onnx_op_variants(
            lambda: tensor_quantize_with_convert_to_bfloat(
                tmpdir, convert_to_bfloat_before_bfp=2, convert_to_bfloat_with_rounding_mode=3
            )
        )
        self.assertEqual(out[0].dtype, np.float32)
        self.assertEqual(out[0].shape, output_tensor.shape)
        assert_outputs_equivalent(out[0], output_tensor, atol=5e-1)


if __name__ == "__main__":
    unittest.main()
